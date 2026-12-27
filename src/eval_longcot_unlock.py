from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "track_b_longcot"
sys.path.insert(0, str(ROOT))

from src.eval_matched_subset import stratified_subset
from src.math_eval import (
    _get_stop_token_ids,
    detect_repetition_loop,
    extract_boxed_answer,
    format_math_prompt,
    grade_math_answer,
    load_math500,
)
from src.model_utils import apply_patch_diff, free_cuda, load_model_and_tokenizer


@torch.inference_mode()
def eval_custom(
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    out_jsonl: Path,
    max_new_tokens: int = 4096,
    batch_size: int = 16,
    temperature: float = 0.6,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    tag: str = "eval",
) -> Dict[str, Any]:
    model.eval()
    tokenizer.padding_side = "left"
    stop_ids = _get_stop_token_ids(tokenizer)
    eos_arg = stop_ids[0] if len(stop_ids) == 1 else stop_ids

    prompts = [format_math_prompt(tokenizer, it["problem"], enable_thinking=True) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]

    results: List[Dict[str, Any] | None] = [None] * len(items)
    t0 = time.perf_counter()
    total_toks = 0

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_arg,
        "use_cache": True,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    if repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty

    pbar = tqdm(batches, desc=f"Eval[{tag}] (max={max_new_tokens}, rp={repetition_penalty})", unit="batch")
    for b_idx in pbar:
        enc = tokenizer([prompts[i] for i in b_idx], return_tensors="pt", padding=True)
        in_ids = enc["input_ids"].to(model.device)
        msk = enc["attention_mask"].to(model.device)
        plen = in_ids.shape[1]
        out = model.generate(input_ids=in_ids, attention_mask=msk, **gen_kwargs)
        gen = out[:, plen:]

        for j, oi in enumerate(b_idx):
            seq = gen[j].tolist()
            trimmed, hit_stop = [], False
            for tid in seq:
                if tid in stop_ids:
                    hit_stop = True
                    break
                trimmed.append(tid)
            total_toks += len(trimmed)
            hit_lim = (not hit_stop) and (len(seq) >= max_new_tokens)
            text = tokenizer.decode(trimmed, skip_special_tokens=False)
            after = text.split("</think>")[-1] if "</think>" in text else text
            pred = extract_boxed_answer(after) or (extract_boxed_answer(text) if after is not text else None)
            item = items[oi]
            ok = grade_math_answer(pred, item["answer"])
            li = detect_repetition_loop(text)
            results[oi] = {
                "idx": oi, "id": item["id"], "level": item["level"], "subject": item["subject"],
                "gold": item["answer"], "pred": pred, "correct": bool(ok),
                "has_boxed": pred is not None, "gen_tokens": len(trimmed),
                "hit_token_limit": bool(hit_lim), "is_loop": bool(li["is_loop"]),
                "max_ngram_repeat": int(li["max_ngram_repeat"]),
                "has_think_close": bool(li["has_think_close"]),
                "response": text,
            }
        done = [r for r in results if r is not None]
        acc = 100.0 * sum(r["correct"] for r in done) / len(done)
        to = 100.0 * sum(r["hit_token_limit"] for r in done) / len(done)
        pbar.set_postfix(acc=f"{acc:.1f}%", to=f"{to:.1f}%", tps=f"{total_toks / max(time.perf_counter()-t0,1e-6):.0f}")

    final = [r for r in results if r is not None]
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final) + "\n", encoding="utf-8")
    n = len(final)
    by_level = {}
    for r in final:
        d = by_level.setdefault(str(r["level"]), {"n": 0, "correct": 0, "timeout": 0})
        d["n"] += 1; d["correct"] += int(r["correct"]); d["timeout"] += int(r["hit_token_limit"])
    for d in by_level.values():
        d["accuracy_pct"] = round(100.0 * d["correct"] / d["n"], 2)
    return {
        "tag": tag, "num_problems": n,
        "correct": sum(r["correct"] for r in final),
        "accuracy_pct": round(100.0 * sum(r["correct"] for r in final) / n, 2),
        "boxed_rate_pct": round(100.0 * sum(r["has_boxed"] for r in final) / n, 2),
        "timeout_rate_pct": round(100.0 * sum(r["hit_token_limit"] for r in final) / n, 2),
        "loop_rate_pct": round(100.0 * sum(r["is_loop"] for r in final) / n, 2),
        "think_close_rate_pct": round(100.0 * sum(r["has_think_close"] for r in final) / n, 2),
        "mean_gen_tokens": round(total_toks / n, 1),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "by_level": by_level,
    }


def main() -> None:
    m500 = load_math500(500)
    sub64 = stratified_subset(m500, n=64, seed=42)
    merged_dir = OUT_DIR / "merged"
    patch_path = ROOT / "outputs" / "wsp_patch.safetensors"

    model, tokenizer, _ = load_model_and_tokenizer(str(merged_dir))
    all_res = {}

    # 1. LongCoT + Track A WSP patch (scale=1.0, 0.0153% weights, NO rep_pen -> ~4.8 GB VRAM, fast!)
    apply_patch_diff(model, patch_path, scale=1.0)
    r1 = eval_custom(
        model, tokenizer, sub64,
        out_jsonl=OUT_DIR / "eval_s64_t06_wsp10_4096.jsonl",
        max_new_tokens=4096, batch_size=16, temperature=0.6, top_p=0.95, repetition_penalty=1.0,
        tag="longcot_wsp10",
    )
    all_res["longcot_wsp10_4096"] = r1
    print(f"\n>> [longcot + wsp=1.0 (4096)] acc={r1['accuracy_pct']}% t/o={r1['timeout_rate_pct']}% loop={r1['loop_rate_pct']}% </t>={r1['think_close_rate_pct']}% tok={r1['mean_gen_tokens']}")
    (OUT_DIR / "unlock_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    # 2. LongCoT + mild rep_pen=1.08 (bs=8 to stay under 5 GB VRAM!)
    apply_patch_diff(model, patch_path, scale=-1.0)  # back to 0.0
    free_cuda()
    r2 = eval_custom(
        model, tokenizer, sub64,
        out_jsonl=OUT_DIR / "eval_s64_t06_rp108_4096.jsonl",
        max_new_tokens=4096, batch_size=8, temperature=0.6, top_p=0.95, repetition_penalty=1.08,
        tag="longcot_rp108",
    )
    all_res["longcot_rp108_4096"] = r2
    print(f"\n>> [longcot + rp=1.08 (4096)] acc={r2['accuracy_pct']}% t/o={r2['timeout_rate_pct']}% loop={r2['loop_rate_pct']}% </t>={r2['think_close_rate_pct']}% tok={r2['mean_gen_tokens']}")
    (OUT_DIR / "unlock_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    # 3. LongCoT + Track A WSP patch (scale=0.6) + mild rep_pen=1.05 (bs=8!)
    apply_patch_diff(model, patch_path, scale=0.6)
    free_cuda()
    r3 = eval_custom(
        model, tokenizer, sub64,
        out_jsonl=OUT_DIR / "eval_s64_t06_wsp06_rp105_4096.jsonl",
        max_new_tokens=4096, batch_size=8, temperature=0.6, top_p=0.95, repetition_penalty=1.05,
        tag="longcot_wsp06_rp105",
    )
    all_res["longcot_wsp06_rp105_4096"] = r3
    print(f"\n>> [longcot + wsp=0.6 + rp=1.05 (4096)] acc={r3['accuracy_pct']}% t/o={r3['timeout_rate_pct']}% loop={r3['loop_rate_pct']}% </t>={r3['think_close_rate_pct']}% tok={r3['mean_gen_tokens']}")
    (OUT_DIR / "unlock_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    # 4. Run WINNER at max_new_tokens=8192 (full long-thinking budget!)
    best_key = max(all_res.keys(), key=lambda k: (all_res[k]["accuracy_pct"], -all_res[k]["timeout_rate_pct"]))
    print(f"\n=== RUNNING 8192-TOK EVAL ON WINNER: {best_key} ({all_res[best_key]['accuracy_pct']}%) ===")
    # Reset patch to match winner
    apply_patch_diff(model, patch_path, scale=-0.6)  # back to 0.0
    if "wsp10" in best_key:
        apply_patch_diff(model, patch_path, scale=1.0)
        rp = 1.0
    elif "wsp06" in best_key:
        apply_patch_diff(model, patch_path, scale=0.6)
        rp = 1.05
    else:
        rp = 1.08

    free_cuda()
    r8 = eval_custom(
        model, tokenizer, sub64,
        out_jsonl=OUT_DIR / "eval_s64_best_8192.jsonl",
        max_new_tokens=8192, batch_size=8, temperature=0.6, top_p=0.95, repetition_penalty=rp,
        tag=f"{best_key}_8192",
    )
    all_res[f"{best_key}_8192"] = r8
    print(f"\n>> [WINNER @ 8192 tok] acc={r8['accuracy_pct']}% t/o={r8['timeout_rate_pct']}% loop={r8['loop_rate_pct']}% </t>={r8['think_close_rate_pct']}% tok={r8['mean_gen_tokens']}")
    (OUT_DIR / "unlock_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
