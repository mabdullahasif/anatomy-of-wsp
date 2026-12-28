from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import load_dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
P3_DIR = OUT_DIR / "phase3_cross_domain"
sys.path.insert(0, str(ROOT))

from src.math_eval import (
    _get_stop_token_ids,
    detect_repetition_loop,
    extract_boxed_answer,
    grade_math_answer,
)
from src.model_utils import apply_patch_diff, free_cuda, load_model_and_tokenizer


def _wilson_se(k: int, n: int) -> Dict[str, Any]:
    p = k / max(n, 1)
    se = 100.0 * math.sqrt(p * (1.0 - p) / max(n, 1))
    return {"correct": k, "n": n, "acc_pct": round(100.0 * p, 2), "se_pct": round(se, 2)}


def _extract_choice(text: str, choices: List[str]) -> Optional[str]:
    after = text.split("</think>")[-1] if "</think>" in text else text
    m = re.findall(r"(?:answer(?:\s+is)?[:\s\*]*|boxed\{)\s*\(?([A-E])\)?\}?", after, flags=re.IGNORECASE)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"\b([A-E])\b", after[-80:])
    if m2:
        for ch in reversed(m2):
            if ch in choices:
                return ch
    return None


def _load_bench(name: str, limit: int) -> Tuple[List[Dict[str, Any]], str]:
    items: List[Dict[str, Any]] = []
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for i, r in enumerate(ds):
            if i >= limit:
                break
            ans = r["answer"].rsplit("####", 1)[-1].strip().replace(",", "")
            items.append({"id": f"gsm8k_{i}", "prompt": r["question"].strip() + "\nSolve step by step and put your final numerical answer in \\boxed{}.", "gold": ans, "kind": "math"})
        return items, "openai/gsm8k:test"
    elif name == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        for i, r in enumerate(ds):
            if i >= limit:
                break
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            items.append({"id": f"arc_{i}", "prompt": f"{r['question'].strip()}\n{opts}\nOutput the final answer letter (e.g., A, B, C, or D).", "gold": r["answerKey"].strip().upper(), "choices": [l.upper() for l in labels], "kind": "mcq"})
        return items, "allenai/ai2_arc:ARC-Challenge:test"
    elif name == "mmlu":
        ds = load_dataset("cais/mmlu", "all", split="test")
        letters = ["A", "B", "C", "D"]
        step = max(1, len(ds) // limit)
        for idx in range(0, len(ds), step):
            if len(items) >= limit:
                break
            r = ds[idx]
            opts = "\n".join(f"{letters[j]}. {t}" for j, t in enumerate(r["choices"]))
            items.append({"id": f"mmlu_{idx}", "prompt": f"{r['question'].strip()}\n{opts}\nOutput the final answer letter (A, B, C, or D).", "gold": letters[int(r["answer"])], "choices": letters, "kind": "mcq"})
        return items, "cais/mmlu:all:test"
    elif name == "gpqa":
        try:
            ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
            src = "Idavidrein/gpqa:gpqa_diamond"
        except Exception:
            ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
            src = "TIGER-Lab/MMLU-Pro:test (GPQA gated fallback)"
        return [], f"SKIPPED_OR_GATED ({src})"
    else:
        return [], f"UNKNOWN_OR_MANUAL ({name})"


@torch.inference_mode()
def eval_bench_resumable(
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    out_jsonl: Path,
    max_new_tokens: int = 1024,
    batch_size: int = 16,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    tag: str = "bench",
) -> Dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[str(r["id"])] = r
    pending = [it for it in items if str(it["id"]) not in done]

    if pending:
        model.eval()
        tokenizer.padding_side = "left"
        stop_ids = _get_stop_token_ids(tokenizer)
        eos_arg = stop_ids[0] if len(stop_ids) == 1 else stop_ids

        def fmt(p: str) -> str:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )

        prompts = [fmt(it["prompt"]) for it in pending]
        order = sorted(range(len(pending)), key=lambda i: len(prompts[i]))
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": eos_arg,
            "use_cache": True,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        with out_jsonl.open("a", encoding="utf-8") as f:
            for start in tqdm(range(0, len(order), batch_size), desc=f"P3[{tag}]", unit="batch"):
                b = order[start : start + batch_size]
                enc = tokenizer([prompts[i] for i in b], return_tensors="pt", padding=True)
                in_ids = enc["input_ids"].to(model.device)
                msk = enc["attention_mask"].to(model.device)
                plen = in_ids.shape[1]
                out = model.generate(input_ids=in_ids, attention_mask=msk, **gen_kwargs)
                gen = out[:, plen:]
                for j, oi in enumerate(b):
                    it = pending[oi]
                    seq = gen[j].tolist()
                    trimmed, hit_stop = [], False
                    for tid in seq:
                        if tid in stop_ids:
                            hit_stop = True
                            break
                        trimmed.append(tid)
                    hit_lim = (not hit_stop) and (len(seq) >= max_new_tokens)
                    txt = tokenizer.decode(trimmed, skip_special_tokens=False)
                    if it["kind"] == "math":
                        after = txt.split("</think>")[-1] if "</think>" in txt else txt
                        pred = extract_boxed_answer(after) or (extract_boxed_answer(txt) if after is not txt else None)
                        ok = grade_math_answer(pred, it["gold"])
                    else:
                        pred = _extract_choice(txt, it["choices"])
                        ok = (pred == it["gold"])
                    li = detect_repetition_loop(txt)
                    rec = {
                        "id": it["id"], "gold": it["gold"], "pred": pred, "correct": bool(ok),
                        "hit_token_limit": bool(hit_lim), "is_loop": bool(li["is_loop"]), "gen_tokens": len(trimmed),
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    done[it["id"]] = rec

    rows = list(done.values())
    res = _wilson_se(sum(r["correct"] for r in rows), len(rows))
    res["timeout_rate_pct"] = round(100.0 * sum(r["hit_token_limit"] for r in rows) / max(len(rows), 1), 2)
    res["loop_rate_pct"] = round(100.0 * sum(r["is_loop"] for r in rows) / max(len(rows), 1), 2)
    res["mean_tokens"] = round(sum(r["gen_tokens"] for r in rows) / max(len(rows), 1), 1)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=["gsm8k", "arc_challenge", "mmlu"])
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--enable-thinking", action="store_true", default=False)
    args = parser.parse_args()

    P3_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "phase3_cross_domain.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    model_specs = [
        ("local_base", "Qwen/Qwen3.5-0.8B", None, 0.0),
        ("track_a_wsp", "Qwen/Qwen3.5-0.8B", OUT_DIR / "wsp_patch.safetensors", 0.0),
        ("tb_v1_terse", str(OUT_DIR / "track_b_merged"), None, 0.0),
        ("tb_v2_longcot", str(OUT_DIR / "track_b_longcot" / "merged"), None, 0.6),
    ]

    datasets = {}
    for b in args.benchmarks:
        items, src = _load_bench(b, args.limit)
        datasets[b] = (items, src)
        print(f"Benchmark {b}: {len(items)} items ({src})")

    for mname, mpath, patch, temp in model_specs:
        print(f"\n=== Model: {mname} ===")
        model, tokenizer, _ = load_model_and_tokenizer(mpath)
        if patch is not None:
            n_chg = apply_patch_diff(model, patch, scale=1.0)
            print(f"  Applied patch: {n_chg:,} weights")
        summary.setdefault(mname, {})
        for b in args.benchmarks:
            items, src = datasets[b]
            if not items:
                summary[mname][b] = {"status": src}
                continue
            res = eval_bench_resumable(
                model, tokenizer, items,
                out_jsonl=P3_DIR / f"{mname}_{b}_n{len(items)}.jsonl",
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                temperature=temp,
                enable_thinking=args.enable_thinking,
                tag=f"{mname}_{b}",
            )
            res["source"] = src
            res["enable_thinking"] = args.enable_thinking
            res["temperature"] = temp
            summary[mname][b] = res
            print(f"  [{b}] acc={res['acc_pct']}% (±{res['se_pct']}%) t/o={res['timeout_rate_pct']}% loop={res['loop_rate_pct']}%")
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        del model
        free_cuda()

    print(f"\nSaved Phase 3 summary: {summary_path}")


if __name__ == "__main__":
    main()
