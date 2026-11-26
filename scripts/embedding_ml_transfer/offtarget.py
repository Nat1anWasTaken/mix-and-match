"""
A5-offtarget: sample continuations of L_ban prompts and count how many come out in
another language (plan §6 Tier 0 off-target rate), under A5's four decodings:

    uv run python scripts/embedding_ml_transfer/offtarget.py \\
        --run a1 <step dir> <train keep npz> a,b,c,d --run b0-upper <step dir> - a ... \\
        --fake-french p0-1/fake-french --language-sets language-sets \\
        --flores eval-data/flores --lid-model models/lid.176.bin \\
        --output evals/phase1/wrapup/a5-offtarget

Settings (A5-offtarget §3, fixed 2026-11-26):
  prompt    [EOS] + the first half of the tokens of each of the first 100 FLORES+ devtest
            sentences (zh: Chinese; fake: the French sentence's first half of tokens,
            then shifted, so no token is cut)
  sampling  T = 1.0, no top-k / top-p, 5 samples per prompt, at most 64 new tokens,
            stop at EOS (151,643)
  decodings (a) raw, (b) Masking: softmax over V_L only, (c) Mean-Centering
            (evaluate.center_rows, frequency weighted, the run's training counts),
            (d) centering + Masking
  judging   the continuation only (prompt excluded, EOS dropped), Fake-French unshifted to
            French first; fastText lid.176 top label, target zh / fr. A continuation under
            20 characters (after stripping) is not judged and is counted separately.
            Chinese also gets the share of its sampled tokens that are V_ban, without lid
  stats     each group: off-target rate = off / judged with a Wilson 95% CI; (x) - (a)
            per run and language with a paired bootstrap over prompts (ratio of sums)

A run without Fake-French rows (track 2, vocab 151,936) skips fake. Samples are written
to <output>-samples.jsonl, the summary to <output>.json.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy
import torch
from transformers import LlamaForCausalLM, LogitsProcessor, LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate as ev  # noqa: E402

PROMPTS = 100
SAMPLES = 5
NEW_TOKENS = 64
MIN_CHARS = 20
TARGET_LABEL = {"zh": "zh", "fake": "fr"}


class OnlyAllowed(LogitsProcessor):
    def __init__(self, allowed: torch.Tensor) -> None:
        self.blocked = ~allowed

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        return scores.masked_fill(self.blocked[: scores.shape[-1]], float("-inf"))


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [centre - half, centre + half]


def prompts(encoder: ev.Encoder, flores: Path, language: str) -> list[numpy.ndarray]:
    code = "cmn_Hans" if language == "zh" else "fra_Latn"
    texts = ev.read_jsonl(flores / f"devtest-{code}.jsonl")[:PROMPTS]
    out = []
    for text in texts:
        ids = encoder.encode(text, "zh" if language == "zh" else "fr")
        half = ids[: max(1, ids.size // 2)]
        if language == "fake":
            half = encoder.fake.translate(half)
        out.append(numpy.concatenate([[ev.EOS], half]).astype(numpy.int64))
    return out


@torch.no_grad()
def sample(model, prompt_list, allowed, device, seed) -> list[list[int]]:
    """SAMPLES continuations per prompt, left padded in one batch per prompt group"""
    torch.manual_seed(seed)
    width = max(p.size for p in prompt_list)
    rows = [p for p in prompt_list for _ in range(SAMPLES)]
    ids = torch.full((len(rows), width), ev.EOS, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for r, p in enumerate(rows):
        ids[r, width - p.size :] = torch.from_numpy(p)
        mask[r, width - p.size :] = 1
    processors = LogitsProcessorList([OnlyAllowed(allowed)]) if allowed is not None else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(
            input_ids=ids.to(device), attention_mask=mask.to(device), do_sample=True,
            temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=NEW_TOKENS,
            eos_token_id=ev.EOS, pad_token_id=ev.EOS, logits_processor=processors,
        )
    continuations = []
    for row in out[:, width:].tolist():
        continuations.append(row[: row.index(ev.EOS)] if ev.EOS in row else row)
    return continuations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs=4, action="append", required=True,
                        metavar=("NAME", "STEP_DIR", "KEEP_NPZ", "DECODINGS"),
                        help="KEEP_NPZ: the run's training counts for centering ('-' if unused)")
    parser.add_argument("--fake-french", type=Path, required=True)
    parser.add_argument("--language-sets", type=Path, required=True)
    parser.add_argument("--flores", type=Path, required=True)
    parser.add_argument("--lid-model", type=Path, required=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    import fasttext

    lid = fasttext.load_model(str(arguments.lid_model))
    device = torch.device("cuda")
    fake = ev.FakeFrench(arguments.fake_french / "fake_french.npz")
    encoder = ev.Encoder(arguments.tokenizer, fake)
    tokenizer = encoder.tokenizer
    unshift = numpy.arange(ev.BASE_VOCAB + fake.members.size, dtype=numpy.int64)
    unshift[numpy.load(arguments.fake_french / "fake_french.npz")["shifted"]] = fake.members
    prompt_sets = {lang: prompts(encoder, arguments.flores, lang) for lang in ("zh", "fake")}
    language_counts = {n: numpy.load(arguments.language_sets / f"{n}.npz")["counts"] for n in ("zh", "fake")}

    groups: dict[str, dict] = {}
    per_prompt: dict[tuple[str, str, str], tuple[numpy.ndarray, numpy.ndarray]] = {}
    samples_path = Path(f"{arguments.output}-samples.jsonl")
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    samples_file = samples_path.open("w")

    for name, path, keep_path, decodings in arguments.run:
        for centred in sorted({d in "cd" for d in decodings.split(",")}):
            model = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation="sdpa").to(device)
            model.eval()
            vocab = model.config.vocab_size
            categories = ev.byte_categories(arguments.tokenizer, max(vocab, ev.BASE_VOCAB))
            has_fake = vocab >= ev.BASE_VOCAB + fake.members.size
            if centred:
                ev.center_rows(model, categories, fake.members.size if has_fake else 0,
                               language_counts, numpy.load(keep_path)["counts"])
            vban = torch.from_numpy(categories[:vocab] == ev.BAN)
            for decoding in decodings.split(","):
                if (decoding in "cd") != centred:
                    continue
                for lang in ("zh", "fake"):
                    if lang == "fake" and not has_fake:
                        continue
                    allowed = None
                    if decoding in "bd":
                        keep = numpy.load(arguments.language_sets / f"{lang}.npz")["keep"]
                        allowed = torch.zeros(vocab, dtype=torch.bool)
                        allowed[torch.from_numpy(keep[keep < vocab])] = True
                        allowed = allowed.to(device)
                    conts = sample(model, prompt_sets[lang], allowed, device, arguments.seed)
                    off = numpy.zeros(PROMPTS)
                    judged = numpy.zeros(PROMPTS)
                    short = 0
                    vban_tokens = total_tokens = 0
                    labels: dict[str, int] = {}
                    for index, tokens in enumerate(conts):
                        prompt = index // SAMPLES
                        arr = numpy.array(tokens, dtype=numpy.int64)
                        if lang == "fake":
                            arr = unshift[arr[arr < unshift.size]] if arr.size else arr
                        else:
                            vban_tokens += int(vban[torch.from_numpy(arr)].sum()) if arr.size else 0
                            total_tokens += arr.size
                        text = tokenizer.decode(arr.tolist(), skip_special_tokens=True)
                        clean = " ".join(text.split())
                        record = {"run": name, "decoding": decoding, "lang": lang, "prompt": prompt,
                                  "text": text, "tokens": len(tokens)}
                        if len(clean) < MIN_CHARS:
                            short += 1
                            record["label"] = None
                        else:
                            label = lid.predict(clean)[0][0].replace("__label__", "")
                            record["label"] = label
                            labels[label] = labels.get(label, 0) + 1
                            judged[prompt] += 1
                            off[prompt] += label != TARGET_LABEL[lang]
                        samples_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    k, n = int(off.sum()), int(judged.sum())
                    key = f"{name}/{decoding}/{lang}"
                    groups[key] = {
                        "off_target_rate": k / n if n else float("nan"),
                        "wilson95": wilson(k, n), "off": k, "judged": n, "short": short,
                        "samples": len(conts), "top_labels": dict(sorted(labels.items(), key=lambda x: -x[1])[:6]),
                    }
                    if lang == "zh":
                        groups[key]["vban_token_share"] = vban_tokens / total_tokens if total_tokens else float("nan")
                    per_prompt[(name, decoding, lang)] = (off, judged)
                    print(key, json.dumps(groups[key], ensure_ascii=False), flush=True)
            del model
            torch.cuda.empty_cache()
    samples_file.close()

    rng = numpy.random.default_rng(arguments.seed)
    picks = rng.integers(0, PROMPTS, size=(arguments.bootstrap, PROMPTS))
    differences = {}
    for (name, decoding, lang), (off_x, n_x) in per_prompt.items():
        if decoding == "a" or (name, "a", lang) not in per_prompt:
            continue
        off_a, n_a = per_prompt[(name, "a", lang)]
        value = off_x.sum() / n_x.sum() - off_a.sum() / n_a.sum()
        with numpy.errstate(invalid="ignore"):
            draws = off_x[picks].sum(1) / n_x[picks].sum(1) - off_a[picks].sum(1) / n_a[picks].sum(1)
        lo, hi = numpy.nanpercentile(draws, [2.5, 97.5])
        differences[f"{name}/{decoding}-a/{lang}"] = {"value": float(value), "ci95": [float(lo), float(hi)]}

    report = {"settings": {"prompts": PROMPTS, "samples": SAMPLES, "max_new_tokens": NEW_TOKENS,
                           "temperature": 1.0, "min_chars": MIN_CHARS, "seed": arguments.seed},
              "runs": {r[0]: r[1] for r in arguments.run}, "groups": groups, "differences": differences}
    Path(f"{arguments.output}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(differences, indent=2))


if __name__ == "__main__":
    main()
