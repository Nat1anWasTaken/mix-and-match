"""
A2-spill: where does a body put the probability that leaves Fake-French? For each
checkpoint, at every target position of FLORES+ devtest Fake-French (the same items and
[EOS, text] windows as evaluate.py's bpb/flores/fake), the softmax mass on each
language's exclusive token set:

    uv run python scripts/embedding_ml_transfer/spill.py \\
        --checkpoint a1=<step dir> --checkpoint a2=<step dir> ... \\
        --counts-dir language-sets/multi-train --fake-french p0-1/fake-french \\
        --language-sets language-sets --flores eval-data/flores \\
        --pairs a1:a2 a1-seed2:a2 --output evals/phase1/wrapup/a2-spill

A token is exclusive to L when at least --share (0.8) of its Multi-Train occurrences come
from L's cursor (counts-dir/<L>.npz, token_counts.py --cursor). leak_L is the mean over
all target positions of P(exclusive_L); es+de is the union of the two sets, so its leak
is the sum. Also reported: P(V_fake) (the in-language mass, 1 - exp(-select) per
position) and the rest. Positions are pooled per sentence, so the 95% CI resamples
sentences; a pair a:b reports a - b with the same sentence draws (paired bootstrap).
Runs on one GPU, one checkpoint after another.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy
import torch
from transformers import LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate as ev  # noqa: E402

LANGS = ["en", "es", "de", "ru"]


def exclusive_sets(counts_dir: Path, share: float, vocab: int) -> dict[str, numpy.ndarray]:
    counts = {l: numpy.load(counts_dir / f"{l}.npz")["counts"][:vocab].astype(numpy.float64) for l in LANGS}
    total = sum(counts.values())
    sets = {}
    for l in LANGS:
        with numpy.errstate(invalid="ignore", divide="ignore"):
            frac = numpy.where(total > 0, counts[l] / total, 0.0)
        ids = numpy.arange(vocab)
        sets[l] = (frac >= share) & (total > 0) & (ids < ev.FIRST_SPECIAL)
    sets["es+de"] = sets["es"] | sets["de"]
    return sets


@torch.no_grad()
def masses(model, items, owner, n_units, indicator, batch_tokens, device):
    """[n_units, k] summed mass per sentence, and [n_units] target positions"""
    sums = numpy.zeros((n_units, indicator.shape[1]), dtype=numpy.float64)
    positions = numpy.zeros(n_units, dtype=numpy.float64)
    order = sorted(range(len(items)), key=lambda i: -items[i].tokens.size)
    p = 0
    while p < len(order):
        width = items[order[p]].tokens.size
        batch = order[p : p + max(1, batch_tokens // width)]
        p += len(batch)
        ids = torch.full((len(batch), width), ev.EOS, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, i in enumerate(batch):
            ids[r, : items[i].tokens.size] = torch.from_numpy(items[i].tokens)
            mask[r, : items[i].tokens.size] = 1
        ids, mask = ids.to(device), mask.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        weight = model.lm_head.weight
        for r, i in enumerate(batch):
            item = items[i]
            states = hidden[r, item.start - 1 : item.end - 1]
            probs = torch.softmax((states @ weight.T.to(states.dtype)).float(), dim=-1)
            sums[owner[i]] += (probs @ indicator).sum(0).double().cpu().numpy()
            positions[owner[i]] += item.end - item.start
    return sums, positions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", action="append", required=True, help="name=<step dir>")
    parser.add_argument("--counts-dir", type=Path, required=True)
    parser.add_argument("--fake-french", type=Path, required=True)
    parser.add_argument("--language-sets", type=Path, required=True)
    parser.add_argument("--flores", type=Path, required=True)
    parser.add_argument("--pairs", nargs="*", default=[], help="a:b, reports a - b")
    parser.add_argument("--share", type=float, default=0.8)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-tokens", type=int, default=65536)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    device = torch.device("cuda")
    fake = ev.FakeFrench(arguments.fake_french / "fake_french.npz")
    encoder = ev.Encoder(arguments.tokenizer, fake)
    texts = ev.read_jsonl(arguments.flores / "devtest-fra_Latn.jsonl")
    groups = [ev.windows(encoder.encode(t, "fake"), arguments.max_length) for t in texts]
    items, owner = ev.flatten(groups)

    report: dict = {"share": arguments.share, "checkpoints": {}, "leak": {}, "pairs": {}}
    per_unit: dict[str, tuple[numpy.ndarray, numpy.ndarray]] = {}
    names: list[str] = []
    for spec in arguments.checkpoint:
        name, path = spec.split("=", 1)
        model = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation="sdpa").to(device)
        model.eval()
        vocab = model.config.vocab_size
        sets = exclusive_sets(arguments.counts_dir, arguments.share, vocab)
        vfake = numpy.zeros(vocab, dtype=bool)
        keep = numpy.load(arguments.language_sets / "fake.npz")["keep"]
        vfake[keep[keep < vocab]] = True
        sets["V_fake"] = vfake
        names = list(sets)
        report["set_sizes"] = {k: int(v.sum()) for k, v in sets.items()}
        overlap = {k: int((v & vfake).sum()) for k, v in sets.items() if k != "V_fake"}
        report["overlap_with_V_fake"] = overlap
        indicator = torch.from_numpy(numpy.stack([sets[k] for k in names], 1).astype(numpy.float32)).to(device)
        sums, positions = masses(model, items, owner, len(groups), indicator, arguments.batch_tokens, device)
        per_unit[name] = (sums, positions)
        report["checkpoints"][name] = path
        del model
        torch.cuda.empty_cache()
        print(f"{name}: " + ", ".join(f"{k} {sums[:, j].sum() / positions.sum():.4f}" for j, k in enumerate(names)), flush=True)

    rng = numpy.random.default_rng(arguments.seed)
    n = len(groups)
    picks = rng.integers(0, n, size=(arguments.bootstrap, n))
    for name, (sums, positions) in per_unit.items():
        report["leak"][name] = {}
        for j, k in enumerate(names):
            draws = sums[picks, j].sum(1) / positions[picks].sum(1)
            lo, hi = numpy.percentile(draws, [2.5, 97.5])
            report["leak"][name][k] = {"value": float(sums[:, j].sum() / positions.sum()), "ci95": [float(lo), float(hi)]}
    for pair in arguments.pairs:
        a, b = pair.split(":")
        (sa, pa), (sb, pb) = per_unit[a], per_unit[b]
        assert numpy.array_equal(pa, pb)
        report["pairs"][f"{a}-{b}"] = {}
        for j, k in enumerate(names):
            value = sa[:, j].sum() / pa.sum() - sb[:, j].sum() / pb.sum()
            draws = sa[picks, j].sum(1) / pa[picks].sum(1) - sb[picks, j].sum(1) / pb[picks].sum(1)
            lo, hi = numpy.percentile(draws, [2.5, 97.5])
            report["pairs"][f"{a}-{b}"][k] = {"a_minus_b": float(value), "ci95": [float(lo), float(hi)]}
        # the criterion's second half: (A1 - A2) leak_{es+de} minus (A1 - A2) leak_en
        jd, je = names.index("es+de"), names.index("en")
        diff = lambda s, p, idx: s[idx, jd].sum(-1) / p[idx].sum(-1) - s[idx, je].sum(-1) / p[idx].sum(-1)
        value = diff(sa, pa, slice(None)) - diff(sb, pb, slice(None))
        draws = diff(sa, pa, picks) - diff(sb, pb, picks)
        lo, hi = numpy.percentile(draws, [2.5, 97.5])
        report["pairs"][f"{a}-{b}"]["(es+de)-en"] = {"a_minus_b": float(value), "ci95": [float(lo), float(hi)]}

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{arguments.output}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["pairs"], indent=2))


if __name__ == "__main__":
    main()
