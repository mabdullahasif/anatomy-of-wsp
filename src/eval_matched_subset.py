from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

from src.math_eval import evaluate_math_dataset, load_math500
from src.model_utils import apply_patch_diff, free_cuda, load_model_and_tokenizer


def stratified_subset(items, n: int = 64, seed: int = 42):
    by_lvl = defaultdict(list)
    for it in items:
        by_lvl[int(it.get("level", 0) or 0)].append(it)
    rng = random.Random(seed)
    picked = []
    total = len(items)
    for lvl in sorted(by_lvl.keys()):
        bucket = list(by_lvl[lvl])
        rng.shuffle(bucket)
        k = max(1, round(n * len(bucket) / total))
        picked.extend(bucket[:k])
    rng.shuffle(picked)
    return picked[:n]


def main() -> None:
    all_500 = load_math500(500)
    sub = stratified_subset(all_500, n=64, seed=42)
    # Also compute exact Track B score on the exact same 64 IDs for 100% apples-to-apples comparison!
    tb_rows = {
        r["id"]: r
        for r in (json.loads(l) for l in (OUT_DIR / "eval_track_b.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    sub_ids = {it["id"] for it in sub}
    tb_sub = [tb_rows[i] for i in sub_ids if i in tb_rows]
    tb_sub_summary = {
        "num_problems": len(tb_sub),
        "correct": sum(r["correct"] for r in tb_sub),
        "accuracy_pct": round(100.0 * sum(r["correct"] for r in tb_sub) / max(len(tb_sub), 1), 2),
        "boxed_rate_pct": round(100.0 * sum(r["has_boxed"] for r in tb_sub) / max(len(tb_sub), 1), 2),
        "timeout_rate_pct": round(100.0 * sum(r["hit_token_limit"] for r in tb_sub) / max(len(tb_sub), 1), 2),
        "loop_rate_pct": round(100.0 * sum(r["is_loop"] for r in tb_sub) / max(len(tb_sub), 1), 2),
        "think_close_rate_pct": round(100.0 * sum(r["has_think_close"] for r in tb_sub) / max(len(tb_sub), 1), 2),
        "mean_gen_tokens": round(sum(r["gen_tokens"] for r in tb_sub) / max(len(tb_sub), 1), 1),
        "max_new_tokens": 4096,
    }
    (OUT_DIR / "eval_track_b_strat64_summary.json").write_text(json.dumps(tb_sub_summary, indent=2), encoding="utf-8")
    print(f"[Track B on matched strat64] acc={tb_sub_summary['accuracy_pct']}% t/o={tb_sub_summary['timeout_rate_pct']}% loop={tb_sub_summary['loop_rate_pct']}% </t>={tb_sub_summary['think_close_rate_pct']}%")

    model, tokenizer, _ = load_model_and_tokenizer()

    # 1. Baseline unpatched on matched strat64 (max_new_tokens=2048)
    base_res = evaluate_math_dataset(
        model,
        tokenizer,
        sub,
        out_jsonl=OUT_DIR / "eval_baseline_strat64.jsonl",
        max_new_tokens=2048,
        batch_size=16,
        enable_thinking=True,
        do_sample=False,
        tag="baseline_s64",
        save_full_text=True,
    )
    (OUT_DIR / "eval_baseline_summary.json").write_text(json.dumps(base_res, indent=2), encoding="utf-8")
    print(f"[Baseline strat64 (2048)] acc={base_res['accuracy_pct']}% t/o={base_res['timeout_rate_pct']}% loop={base_res['loop_rate_pct']}% </t>={base_res['think_close_rate_pct']}%")

    free_cuda()

    # 2. Track A WSP winner (0.0153% weights, 0 gradients) on matched strat64 (max_new_tokens=2048)
    n_chg = apply_patch_diff(model, OUT_DIR / "wsp_patch.safetensors", scale=1.0)
    print(f"Applied Track A patch: {n_chg:,} weights changed.")
    ta_res = evaluate_math_dataset(
        model,
        tokenizer,
        sub,
        out_jsonl=OUT_DIR / "eval_track_a_strat64.jsonl",
        max_new_tokens=2048,
        batch_size=16,
        enable_thinking=True,
        do_sample=False,
        tag="track_a_s64",
        save_full_text=True,
    )
    (OUT_DIR / "eval_track_a_summary.json").write_text(json.dumps(ta_res, indent=2), encoding="utf-8")
    print(f"[Track A strat64 (2048)] acc={ta_res['accuracy_pct']}% t/o={ta_res['timeout_rate_pct']}% loop={ta_res['loop_rate_pct']}% </t>={ta_res['think_close_rate_pct']}%")


if __name__ == "__main__":
    main()
