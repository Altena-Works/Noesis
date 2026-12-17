"""
Expanded 8-Benchmark Evaluation Suite (Same-Protocol Length-Normalized NLL, CUDA / CPU):
  1. ARC-Easy (N=500)        - Science QA
  2. ARC-Challenge (N=500)   - Hard Science Reasoning
  3. HellaSwag (N=500)       - Commonsense Completion
  4. PIQA (N=500)            - Physical Commonsense
  5. WinoGrande (N=500)      - Coreference / Pronoun Resolution
  6. BoolQ (N=500)           - Reading Comprehension (Yes/No)
  7. MMLU-STEM (N=500)       - CS / Math / Physics / Engineering
  8. Terminal-CLI (N=200)    - Curated Bash / Linux CLI Tasks (epinnock/intercode-nl2bash-curated, 4-way NLL)

Supports both:
  - New Noesis v1 (`kasumi-1-137M`, Unit-Octonion S^7 Byte-Level, vocab=256)
  - HuggingFace Baselines (`Cerebras-256M`, `GPT-2-124M`, `Mamba-130M`, `SmolLM2-135M`, `LFM3-1.7B`)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from typing import Callable, List, Tuple

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from noesis import encode_utf8_bytes, load_noesis_v1_checkpoint  # noqa: E402


@torch.no_grad()
def score_byte_candidates(model, prefix_text: str, candidates: List[str], use_mli: bool = True) -> List[float]:
    p_ids = encode_utf8_bytes(prefix_text)
    scores = []
    for cand in candidates:
        c_ids = encode_utf8_bytes(cand)
        if not c_ids:
            scores.append(1e9)
            continue
        seq = p_ids + c_ids
        x = torch.tensor([seq], dtype=torch.long, device=DEVICE)
        logits = model(x, return_aux=False, use_mli=use_mli)["logits"][0].float()
        start = len(p_ids) - 1
        pred = logits[start : start + len(c_ids)]
        tgt = x[0, len(p_ids) : len(p_ids) + len(c_ids)]
        scores.append(F.cross_entropy(pred, tgt, reduction="mean").item())
    return scores

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32


@torch.no_grad()
def score_hf_candidates(model, tok, prefix_text: str, candidates: List[str], max_ctx: int | None = None) -> List[float]:
    p_ids = tok.encode(prefix_text, add_special_tokens=False)
    scores = []
    for cand in candidates:
        c_ids = tok.encode(cand, add_special_tokens=False)
        if not c_ids:
            scores.append(1e9)
            continue
        seq = p_ids + c_ids
        if max_ctx is not None and len(seq) > max_ctx:
            seq = seq[-max_ctx:]
            c_len = min(len(c_ids), len(seq) - 1)
            p_len = len(seq) - c_len
        else:
            p_len = len(p_ids)
            c_len = len(c_ids)
        x = torch.tensor([seq], dtype=torch.long, device=DEVICE)
        logits = model(x, use_cache=False).logits[0].float()
        pred = logits[p_len - 1 : p_len - 1 + c_len]
        tgt = x[0, p_len : p_len + c_len]
        scores.append(F.cross_entropy(pred, tgt, reduction="mean").item())
    return scores


def load_8_benchmarks(n_std: int = 500, n_cli: int = 200) -> dict[str, List[Tuple[str, List[str], int]]]:
    """Load all 8 benchmarks once into unified (prefix, candidates, gold_idx) format."""
    suites: dict[str, List[Tuple[str, List[str], int]]] = {}

    # 1. ARC-Easy
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{n_std}]")
    suites["arc_easy"] = [
        (f"Question: {ex['question']}\nAnswer: ", ex["choices"]["text"], ex["choices"]["label"].index(ex["answerKey"]))
        for ex in ds
    ]

    # 2. ARC-Challenge
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{n_std}]")
    suites["arc_challenge"] = [
        (f"Question: {ex['question']}\nAnswer: ", ex["choices"]["text"], ex["choices"]["label"].index(ex["answerKey"]))
        for ex in ds
    ]

    # 3. HellaSwag
    ds = load_dataset("Rowan/hellaswag", split=f"validation[:{n_std}]")
    suites["hellaswag"] = [(ex["ctx"] + " ", ex["endings"], int(ex["label"])) for ex in ds]

    # 4. PIQA
    try:
        ds = load_dataset("ybisk/piqa", split=f"validation[:{n_std}]", trust_remote_code=True)
    except Exception:
        ds = load_dataset("baber/piqa", split=f"validation[:{n_std}]")
    suites["piqa"] = [(f"Goal: {ex['goal']}\nSolution: ", [ex["sol1"], ex["sol2"]], int(ex["label"])) for ex in ds]

    # 5. WinoGrande
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split=f"validation[:{n_std}]")
    wg = []
    for ex in ds:
        s = ex["sentence"]
        if "_" in s:
            pre, post = s.split("_", 1)
            wg.append((pre, [ex["option1"] + post, ex["option2"] + post], int(ex["answer"]) - 1))
    suites["winogrande"] = wg

    # 6. BoolQ
    ds = load_dataset("google/boolq", split=f"validation[:{n_std}]")
    suites["boolq"] = [
        (f"Passage: {ex['passage'][:600]}\nQuestion: {ex['question']}\nAnswer: ", ["yes", "no"], 0 if ex["answer"] else 1)
        for ex in ds
    ]

    # 7. MMLU-STEM (CS / Math / Physics / Engineering)
    stem_subjs = ["college_computer_science", "high_school_computer_science", "college_mathematics", "college_physics", "electrical_engineering"]
    mmlu_items = []
    per_s = max(1, n_std // len(stem_subjs))
    for subj in stem_subjs:
        ds = load_dataset("cais/mmlu", subj, split=f"test[:{per_s}]")
        for ex in ds:
            mmlu_items.append((f"Question: {ex['question']}\nAnswer: ", ex["choices"], int(ex["answer"])))
    suites["mmlu_stem"] = mmlu_items[:n_std]

    # 8. Terminal-CLI (InterCode-NL2Bash Curated — deterministic 4-way command selection)
    ds = load_dataset("epinnock/intercode-nl2bash-curated", split="train")
    all_rows = [(r["query"].strip(), r["gold"].strip()) for r in ds if r.get("query") and r.get("gold")]
    rng = random.Random(42)
    cli_items = []
    for i, (q, gold) in enumerate(all_rows[:n_cli]):
        # Pick 3 distinct distractor commands from other tasks
        pool = [g for j, (_, g) in enumerate(all_rows) if j != i and g != gold]
        distractors = rng.sample(pool, 3)
        cands = [gold] + distractors
        # Deterministic shuffle
        order = list(range(4))
        rng.shuffle(order)
        cands_shuf = [cands[k] for k in order]
        gold_idx = order.index(0)
        cli_items.append((f"Task: {q}\nBash command: ", cands_shuf, gold_idx))
    suites["terminal_cli"] = cli_items
    return suites


def eval_suite(score_fn: Callable[[str, List[str]], List[float]], suites: dict) -> dict:
    res = {}
    accs = []
    for name, items in suites.items():
        t0 = time.time()
        ok = 0
        for prefix, cands, gold_idx in items:
            sc = score_fn(prefix, cands)
            if sc[gold_idx] == min(sc):
                ok += 1
        acc = round(100.0 * ok / len(items), 1)
        res[name] = {"acc": acc, "n": len(items)}
        accs.append(acc)
        print(f"  [{name:14s} N={len(items):3d}] Acc = {acc:5.1f}% ({time.time()-t0:.1f}s)", flush=True)
    res["macro_avg_8"] = round(sum(accs) / len(accs), 1)
    print(f"  >>> MACRO AVG (8 benchmarks) = {res['macro_avg_8']:.1f}% <<<", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="kasumi-1-137M safetensors checkpoint")
    ap.add_argument("--tag", type=str, default="0.5B")
    ap.add_argument("--n-std", type=int, default=200, help="Samples per standard benchmark (use 500 for final 2B)")
    ap.add_argument("--n-cli", type=int, default=200, help="Samples for Terminal-CLI")
    ap.add_argument("--include-baselines", action="store_true")
    ap.add_argument("--out-json", type=str, default=str(ROOT / "benchmarks" / "eval_expanded_8bench.json"))
    args = ap.parse_args()

    print(f"=== Loading 8-Benchmark Expanded Suite (n_std={args.n_std}, n_cli={args.n_cli}) ===", flush=True)
    suites = load_8_benchmarks(args.n_std, args.n_cli)

    out_p = pathlib.Path(args.out_json)
    data = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {"models": {}}

    # Evaluate kasumi-1-137M (skip if already saved for this tag)
    k_key = f"kasumi-1-137M ({args.tag})"
    if k_key not in data["models"]:
        print(f"\n=== Evaluating {k_key} (Noesis v1 Byte) on {DEVICE} ===", flush=True)
        k_mod = load_noesis_v1_checkpoint(pathlib.Path(args.ckpt), device=DEVICE, dtype=DTYPE)
        data["models"][k_key] = eval_suite(lambda p, c: score_byte_candidates(k_mod, p, c, use_mli=True), suites)
        out_p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        del k_mod
        torch.cuda.empty_cache()

    if args.include_baselines:
        baselines = [
            ("Cerebras-256M", "cerebras-archive/Cerebras-GPT-256M", 2048),
            ("GPT-2-124M", "openai-community/gpt2", 1024),
            ("Mamba-130M", "state-spaces/mamba-130m-hf", None),
            ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", 8192),
        ]
        for bname, mid, mctx in baselines:
            if bname in data["models"]:
                print(f"  [Skip cached baseline] {bname}", flush=True)
                continue
            print(f"\n=== Evaluating Baseline: {bname} ({mid}) on {DEVICE} ===", flush=True)
            tok = AutoTokenizer.from_pretrained(mid)
            mod = AutoModelForCausalLM.from_pretrained(mid, dtype=DTYPE).to(DEVICE).eval()
            data["models"][bname] = eval_suite(lambda p, c, _m=mod, _t=tok, _c=mctx: score_hf_candidates(_m, _t, p, c, _c), suites)
            out_p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            del mod
            torch.cuda.empty_cache()

    out_p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved 8-benchmark suite results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
