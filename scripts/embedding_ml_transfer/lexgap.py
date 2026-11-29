"""
A1-lexgap: the lexical-overlap gap G between Fake-French and real French inside one
evaluation (evaluate.py .npz, run with --language-sets --french-s), on FLORES+ devtest:

    uv run python scripts/embedding_ml_transfer/lexgap.py \\
        --core evals/phase1/a1-lexgap/<run>.npz [--floor evals/phase1/a1-lexgap/<floor>.npz] \\
        --output <json>

For each real-French reference r (fr: the standard tokenization over its own 115k-token
V_L; fr_s: French-S, the same token sequence as Fake-French with the shift undone, over a
V_L of the same size) and each term t (overall BPB, within, select):

    G_t(r) = BPB_t(fake) - BPB_t(r)

Both conditions are the same 1,012 sentences with the same denominator (the original
French UTF-8 bytes), so G is a per-sentence difference and its 95% CI a paired bootstrap
(sentences resampled). With --floor, closure_t(r) = 1 - G_t(r, core) / G_t(r, floor),
with core and Floor resampled with the same sentence picks in every draw.
"""

import argparse
import json
import math
from pathlib import Path

import numpy

LN2 = math.log(2)
REFERENCES = ("fr", "fr_s")
TERMS = {"overall": "bpb/flores/{}", "within": "split/flores/{}/within", "select": "split/flores/{}/select"}


def per_sentence(arrays: dict[str, numpy.ndarray], reference: str, term: str) -> tuple[numpy.ndarray, numpy.ndarray]:
    """(nll(fake) - nll(reference) per sentence in nats, the sentence bytes)"""
    fake_key, reference_key = TERMS[term].format("fake"), TERMS[term].format(reference)
    utf8 = arrays[f"{fake_key}/bytes"]
    assert numpy.array_equal(utf8, arrays[f"{reference_key}/bytes"]), "different sentences"
    return arrays[f"{fake_key}/nll"] - arrays[f"{reference_key}/nll"], utf8


def interval(samples: numpy.ndarray) -> list[float]:
    return [float(x) for x in numpy.percentile(samples, [2.5, 97.5])]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--floor", type=Path)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    core = dict(numpy.load(arguments.core))
    floor = dict(numpy.load(arguments.floor)) if arguments.floor is not None else None
    sentences = core["bpb/flores/fake/bytes"].size
    rng = numpy.random.default_rng(arguments.seed)
    # One set of sentence picks for every quantity, so core and Floor are resampled together
    picks = rng.integers(0, sentences, size=(arguments.draws, sentences))
    report: dict = {
        "core": str(arguments.core),
        "floor": str(arguments.floor) if floor is not None else None,
        "draws": arguments.draws,
        "seed": arguments.seed,
        "sentences": int(sentences),
        "metrics": {},
    }

    for reference in REFERENCES:
        if f"split/flores/{reference}/within/nll" not in core:
            print(f"{reference}: not in {arguments.core}, skipped", flush=True)
            continue
        for term in TERMS:
            diff, utf8 = per_sentence(core, reference, term)
            value = diff.sum() / (LN2 * utf8.sum())
            samples = diff[picks].sum(1) / (LN2 * utf8[picks].sum(1))
            key = f"G/{term}/{reference}"
            report["metrics"][key] = {"value": float(value), "ci95": interval(samples)}
            if floor is None or term == "select":
                continue
            floor_diff, floor_utf8 = per_sentence(floor, reference, term)
            assert numpy.array_equal(utf8, floor_utf8), "core and Floor differ in sentences"
            floor_value = floor_diff.sum() / (LN2 * utf8.sum())
            floor_samples = floor_diff[picks].sum(1) / (LN2 * utf8[picks].sum(1))
            report["metrics"][f"G_floor/{term}/{reference}"] = {
                "value": float(floor_value), "ci95": interval(floor_samples)
            }
            report["metrics"][f"closure/{term}/{reference}"] = {
                "value": float(1 - value / floor_value),
                "ci95": interval(1 - samples / floor_samples),
            }

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n")
    for key, m in report["metrics"].items():
        low, high = m["ci95"]
        print(f"{key}: {m['value']:+.4f} [{low:+.4f}, {high:+.4f}]", flush=True)


if __name__ == "__main__":
    main()
