from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from scipy.stats import binomtest, chi2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
P2_DIR = OUT_DIR / "phase2_math500_full"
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
from src.model_utils import load_model_and_tokenizer


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def mcnemar_test(rows_a: Dict[str, bool], rows_b: Dict[str, bool], label: str) -> Dict[str, Any]:
    common = sorted(set(rows_a.keys()) & set(rows_b.keys()))
    n00 = n01 = n10 = n11 = 0
    for cid in common:
        a, b = bool(rows_a[cid]), bool(rows_b[cid])
        if a and b:
            n11 += 1
        elif a and not b:
            n10 += 1
        elif not a and b:
            n01 += 1
        else:
            n00 += 1
    disc = n01 + n10
    if disc == 0:
        p_exact = 1.0
        chi2_cc = 0.0
        p_chi2 = 1.0
    else:
        p_exact = float(binomtest(min(n01, n10), disc, 0.5).pvalue)
        chi2_cc = float(((abs(n01 - n10) - 1.0) ** 2) / disc) if abs(n01 - n10) >= 1 else 0.0
        p_chi2 = float(1.0 - chi2.cdf(chi2_cc, df=1))
    return {
        "comparison": label,
        "n_paired": len(common),
        "n11_both_ok": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00_both_wrong": n00,
        "acc_a_pct": round(100.0 * (n11 + n10) / max(len(common), 1), 2),
        "acc_b_pct": round(100.0 * (n11 + n01) / max(len(common), 1), 2),
        "delta_b_minus_a_pp": round(100.0 * (n01 - n10) / max(len(common), 1), 2),
        "chi2_cc": round(chi2_cc, 4),
        "p_chi2_cc": round(p_chi2, 6),
        "p_exact": round(p_exact, 6),
    }


def load_correct_map(jsonl_path: Path) -> Dict[str, bool]:
    out = {}
    if not jsonl_path.exists():
        return out
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["id"])] = bool(r["correct"])
    return out


def summarize_jsonl(jsonl_path: Path, tag: str) -> Dict[str, Any]:
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    fin = [r for r in rows if not r["hit_token_limit"]]
    k_fin = sum(r["correct"] for r in fin)
    se = 100.0 * math.sqrt((k / max(n, 1)) * (1.0 - k / max(n, 1)) / max(n, 1))
    lo, hi = wilson_ci(k, n)
    by_level = {}
    for lv in (1, 2, 3, 4, 5):
        sub = [r for r in rows if int(r.get("level", 0) or 0) == lv]
        if not sub:
            continue
        sf = [r for r in sub if not r["hit_token_limit"]]
        by_level[str(lv)] = {
            "n": len(sub),
            "correct": sum(r["correct"] for r in sub),
            "accuracy_pct": round(100.0 * sum(r["correct"] for r in sub) / len(sub), 2),
            "timeout_rate_pct": round(100.0 * sum(r["hit_token_limit"] for r in sub) / len(sub), 2),
            "finished_correct": sum(r["correct"] for r in sf),
            "finished_n": len(sf),
        }
    return {
        "tag": tag,
        "n": n,
        "correct": k,
        "accuracy_pct": round(100.0 * k / max(n, 1), 2),
        "binomial_se_pct": round(se, 2),
        "wilson_95_ci": [lo, hi],
        "finished_correct": k_fin,
        "finished_n": len(fin),
        "finished_acc_pct": round(100.0 * k_fin / max(len(fin), 1), 2),
        "timeout_rate_pct": round(100.0 * sum(r["hit_token_limit"] for r in rows) / max(n, 1), 2),
        "loop_rate_pct": round(100.0 * sum(r["is_loop"] for r in rows) / max(n, 1), 2),
        "think_close_rate_pct": round(100.0 * sum(r["has_think_close"] for r in rows) / max(n, 1), 2),
        "boxed_rate_pct": round(100.0 * sum(r["has_boxed"] for r in rows) / max(n, 1), 2),
        "mean_gen_tokens": round(sum(r["gen_tokens"] for r in rows) / max(n, 1), 1),
        "by_level": by_level,
        "jsonl": str(jsonl_path),
    }


def compute_maj_at_k(jsonl_paths: List[Path], items: List[Dict[str, Any]]) -> Dict[str, Any]:
    gold_map = {str(it["id"]): it["answer"] for it in items}
    preds: Dict[str, List[Optional[str]]] = {}
    for p in jsonl_paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            preds.setdefault(str(r["id"]), []).append(r.get("pred"))
    full_ids = [cid for cid, ps in preds.items() if len(ps) == len(jsonl_paths)]
    ok = 0
    for cid in full_ids:
        non_null = [x.strip() for x in preds[cid] if x]
        if not non_null:
            continue
        winner = Counter(non_null).most_common(1)[0][0]
        if grade_math_answer(winner, gold_map[cid]):
            ok += 1
    lo, hi = wilson_ci(ok, len(full_ids))
    return {
        "k": len(jsonl_paths),
        "n": len(full_ids),
        "correct": ok,
        "maj_acc_pct": round(100.0 * ok / max(len(full_ids), 1), 2),
        "wilson_95_ci": [lo, hi],
    }


@torch.inference_mode()
def run_resumable_eval(
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    out_jsonl: Path,
    max_new_tokens: int,
    batch_size: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    seed: int,
    tag: str,
) -> Dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(str(json.loads(line)["id"]))

    pending = [it for it in items if str(it["id"]) not in done_ids]
    print(f"[{tag}] total={len(items)}, already_done={len(done_ids)}, remaining={len(pending)}")

    if pending:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model.eval()
        tokenizer.padding_side = "left"
        stop_ids = _get_stop_token_ids(tokenizer)
        eos_arg = stop_ids[0] if len(stop_ids) == 1 else stop_ids
        prompts = [format_math_prompt(tokenizer, it["problem"], enable_thinking=True) for it in pending]
        order = sorted(range(len(pending)), key=lambda i: len(prompts[i]))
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

        t0 = time.perf_counter()
        toks = 0
        with out_jsonl.open("a", encoding="utf-8") as f:
            pbar = tqdm(range(0, len(order), batch_size), desc=f"Eval[{tag}]", unit="batch")
            for start in pbar:
                b_idx = order[start : start + batch_size]
                enc = tokenizer([prompts[i] for i in b_idx], return_tensors="pt", padding=True)
                in_ids = enc["input_ids"].to(model.device)
                msk = enc["attention_mask"].to(model.device)
                plen = in_ids.shape[1]
                out = model.generate(input_ids=in_ids, attention_mask=msk, **gen_kwargs)
                gen = out[:, plen:]
                for j, oi in enumerate(b_idx):
                    item = pending[oi]
                    seq = gen[j].tolist()
                    trimmed, hit_stop = [], False
                    for tid in seq:
                        if tid in stop_ids:
                            hit_stop = True
                            break
                        trimmed.append(tid)
                    toks += len(trimmed)
                    hit_lim = (not hit_stop) and (len(seq) >= max_new_tokens)
                    text = tokenizer.decode(trimmed, skip_special_tokens=False)
                    after = text.split("</think>")[-1] if "</think>" in text else text
                    pred = extract_boxed_answer(after) or (extract_boxed_answer(text) if after is not text else None)
                    ok = grade_math_answer(pred, item["answer"])
                    li = detect_repetition_loop(text)
                    rec = {
                        "id": str(item["id"]),
                        "level": int(item.get("level", 0) or 0),
                        "subject": item.get("subject", "unknown"),
                        "gold": item["answer"],
                        "pred": pred,
                        "correct": bool(ok),
                        "has_boxed": pred is not None,
                        "gen_tokens": len(trimmed),
                        "hit_token_limit": bool(hit_lim),
                        "is_loop": bool(li["is_loop"]),
                        "max_ngram_repeat": int(li["max_ngram_repeat"]),
                        "has_think_close": bool(li["has_think_close"]),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                dt = max(time.perf_counter() - t0, 1e-6)
                pbar.set_postfix(tps=f"{toks / dt:.0f}")

    return summarize_jsonl(out_jsonl, tag)


def compute_existing_strat64_mcnemar() -> List[Dict[str, Any]]:
    lc = OUT_DIR / "track_b_longcot"
    m_base = load_correct_map(OUT_DIR / "eval_baseline_strat64.jsonl")
    m_ta = load_correct_map(OUT_DIR / "eval_track_a_strat64.jsonl")
    m_tb1_all = load_correct_map(OUT_DIR / "eval_track_b.jsonl")
    sub_ids = set(m_base.keys())
    m_tb1_s64 = {k: v for k, v in m_tb1_all.items() if k in sub_ids}
    m_r1_t06 = load_correct_map(lc / "eval_strat64_t06_4096.jsonl")
    m_r1_rp4 = load_correct_map(lc / "eval_s64_t06_rp108_4096.jsonl")
    m_r1_rp8 = load_correct_map(lc / "eval_s64_best_8192.jsonl")
    m_r1_wsp10 = load_correct_map(lc / "eval_s64_t06_wsp10_4096.jsonl")
    m_r1_wsp06 = load_correct_map(lc / "eval_s64_t06_wsp06_rp105_4096.jsonl")

    return [
        mcnemar_test(m_base, m_ta, "strat64: Local Base vs Track A WSP"),
        mcnemar_test(m_base, m_tb1_s64, "strat64: Local Base vs TB-v1 Terse"),
        mcnemar_test(m_base, m_r1_rp4, "strat64: Local Base vs TB-v2 + rp=1.08 (4k)"),
        mcnemar_test(m_ta, m_r1_rp4, "strat64: Track A WSP vs TB-v2 + rp=1.08 (4k)"),
        mcnemar_test(m_tb1_s64, m_r1_rp4, "strat64: TB-v1 Terse vs TB-v2 + rp=1.08 (4k)"),
        mcnemar_test(m_tb1_s64, m_r1_t06, "strat64: TB-v1 Terse vs TB-v2 (t=0.6, 4k)"),
        mcnemar_test(m_r1_t06, m_r1_rp4, "strat64: TB-v2 (t=0.6) vs TB-v2 + rp=1.08 (4k)"),
        mcnemar_test(m_r1_t06, m_r1_wsp10, "strat64: TB-v2 (t=0.6) vs TB-v2 + wsp=1.0 (4k)"),
        mcnemar_test(m_r1_t06, m_r1_wsp06, "strat64: TB-v2 (t=0.6) vs TB-v2 + wsp=0.6 + rp=1.05 (4k)"),
        mcnemar_test(m_r1_rp4, m_r1_rp8, "strat64: TB-v2 + rp=1.08 (4k) vs (8k)"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stats-only", "t06-full", "rp108-full"], default="stats-only")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    P2_DIR.mkdir(parents=True, exist_ok=True)
    items = load_math500(args.limit)

    stats: Dict[str, Any] = {
        "strat64_mcnemar_tests": compute_existing_strat64_mcnemar(),
        "full500_runs": {},
        "full500_mcnemar_tests": [],
    }

    # Summarize any completed existing TB-v2 full500 runs
    for f in sorted(P2_DIR.glob("*.jsonl")):
        stats["full500_runs"][f.stem] = summarize_jsonl(f, f.stem)

    if args.mode in ("t06-full", "rp108-full"):
        model, tokenizer, _ = load_model_and_tokenizer(str(OUT_DIR / "track_b_longcot" / "merged"))
        rp = 1.0 if args.mode == "t06-full" else 1.08
        bs = args.batch_size if rp == 1.0 else min(args.batch_size, 8)
        label = "tbv2_t06" if rp == 1.0 else "tbv2_rp108"
        run_paths = []
        for s in args.seeds:
            tag = f"{label}_n{args.limit}_s{s}"
            jp = P2_DIR / f"{tag}.jsonl"
            run_paths.append(jp)
            res = run_resumable_eval(
                model, tokenizer, items, jp,
                max_new_tokens=args.max_new_tokens, batch_size=bs,
                temperature=0.6, top_p=0.95, repetition_penalty=rp,
                seed=s, tag=tag,
            )
            stats["full500_runs"][tag] = res
            print(f"\n>> [{tag}] acc={res['accuracy_pct']}% (95% CI {res['wilson_95_ci']}) t/o={res['timeout_rate_pct']}% loop={res['loop_rate_pct']}% </t>={res['think_close_rate_pct']}%")
            (OUT_DIR / "phase2_math500_full_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

        if len(run_paths) >= 2:
            accs = [stats["full500_runs"][p.stem]["accuracy_pct"] for p in run_paths]
            stats[f"{label}_multiseed"] = {
                "pass_at_1_mean": round(float(np.mean(accs)), 2),
                "pass_at_1_sd": round(float(np.std(accs, ddof=1)), 2),
                "maj_at_k": compute_maj_at_k(run_paths, items),
            }

    # Add full N=500 McNemar tests wherever both logs exist
    m_tb1 = load_correct_map(OUT_DIR / "eval_track_b.jsonl")
    for name, info in stats["full500_runs"].items():
        if info["n"] == 500:
            m_run = load_correct_map(Path(info["jsonl"]))
            stats["full500_mcnemar_tests"].append(
                mcnemar_test(m_tb1, m_run, f"full500: TB-v1 Terse vs {name}")
            )
    if "tbv2_t06_n500_s42" in stats["full500_runs"] and "tbv2_rp108_n500_s42" in stats["full500_runs"]:
        stats["full500_mcnemar_tests"].append(
            mcnemar_test(
                load_correct_map(Path(stats["full500_runs"]["tbv2_t06_n500_s42"]["jsonl"])),
                load_correct_map(Path(stats["full500_runs"]["tbv2_rp108_n500_s42"]["jsonl"])),
                "full500: TB-v2 (t=0.6, s42) vs TB-v2 + rp=1.08 (s42)",
            )
        )

    out_path = OUT_DIR / "phase2_math500_full_stats.json"
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 stats: {out_path}")
    for t in stats["strat64_mcnemar_tests"]:
        print(f"  {t['comparison']:58s} | Δ={t['delta_b_minus_a_pp']:+6.2f} pp | n10={t['n10_a_only']:2d} n01={t['n01_b_only']:2d} | p_exact={t['p_exact']:.6f}")


if __name__ == "__main__":
    main()
