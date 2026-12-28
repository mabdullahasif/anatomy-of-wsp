from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

OUT = Path(r"E:\wsp-rtx5060\outputs")
ASSETS = OUT / "paper_assets"
P4 = OUT / "phase4_extensions"
LC = OUT / "track_b_longcot"
ASSETS.mkdir(parents=True, exist_ok=True)

C_GRAY = "#64748b"
C_BLUE = "#0284c7"
C_TEAL = "#0d9488"
C_GREEN = "#16a34a"
C_AMBER = "#d97706"
C_ORANGE = "#ea580c"
C_PURPLE = "#7c3aed"
C_RED = "#dc2626"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "#0f172a",
    "axes.labelcolor": "#0f172a",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
})


def _lj(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _correct_map(p: Path) -> Dict[str, bool]:
    out = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            out[str(r["id"])] = bool(r["correct"])
    return out


def _wilson(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return round(100.0 * max(0.0, cen - hw), 2), round(100.0 * min(1.0, cen + hw), 2)


def _mcnemar(a: Dict[str, bool], b: Dict[str, bool], label: str) -> Dict:
    ids = sorted(set(a) & set(b))
    n11 = n10 = n01 = n00 = 0
    for i in ids:
        va, vb = a[i], b[i]
        if va and vb: n11 += 1
        elif va and not vb: n10 += 1
        elif not va and vb: n01 += 1
        else: n00 += 1
    disc = n01 + n10
    p_ex = 1.0 if disc == 0 else float(binomtest(min(n01, n10), disc, 0.5).pvalue)
    chi2_cc = 0.0 if disc == 0 or abs(n01 - n10) < 1 else float(((abs(n01 - n10) - 1.0) ** 2) / disc)
    return {
        "label": label, "n": len(ids), "n10": n10, "n01": n01, "n11": n11, "n00": n00,
        "acc_a": round(100.0 * (n11 + n10) / len(ids), 2),
        "acc_b": round(100.0 * (n11 + n01) / len(ids), 2),
        "delta_pp": round(100.0 * (n01 - n10) / len(ids), 2),
        "chi2_cc": round(chi2_cc, 4),
        "p_exact": round(p_ex, 6),
    }


def make_fig10_full7(p3: Dict) -> Path:
    models = [
        ("local_base", "Local Base", "#94a3b8"),
        ("track_a_wsp", "Track A WSP (0.0153%)", C_GREEN),
        ("tb_v1_terse", "TB-v1 Terse SFT", C_ORANGE),
        ("tb_v2_longcot", "TB-v2 OpenR1 LoRA", C_PURPLE),
    ]
    benches = [
        ("gsm8k", "GSM8K\n(Arith.)"),
        ("arc_challenge", "ARC-C\n(Science)"),
        ("mmlu", "MMLU\n(Knowl.)"),
        ("mmlu_pro_stem", "MMLU-Pro\n(STEM*)"),
        ("humaneval", "HumanEval\n(Code)"),
        ("mbpp", "MBPP\n(Code)"),
        ("ifeval", "IFEval\n(Instr.)"),
    ]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.6, 8.2), sharex=True)
    x = np.arange(len(benches))
    w = 0.19

    for i, (mk, mname, col) in enumerate(models):
        accs = [p3[mk][bk]["acc_pct"] for bk, _ in benches]
        ses = [p3[mk][bk]["se_pct"] for bk, _ in benches]
        tos = [p3[mk][bk]["timeout_rate_pct"] for bk, _ in benches]
        b = ax1.bar(x + (i - 1.5) * w, accs, w, yerr=ses, capsize=2, label=mname, color=col, zorder=3)
        for bi, av, sv in zip(b, accs, ses):
            ax1.text(bi.get_x() + bi.get_width() / 2, av + sv + 1.2, f"{av:.0f}", ha="center", fontsize=6.4, fontweight="bold")
        bt = ax2.bar(x + (i - 1.5) * w, tos, w, label=mname, color=col, zorder=3)
        for bi, tv in zip(bt, tos):
            ax2.text(bi.get_x() + bi.get_width() / 2, tv + 1.5, f"{tv:.0f}", ha="center", fontsize=6.3, fontweight="bold")

    ax1.set_ylim(0, 84)
    ax1.set_ylabel("Accuracy / pass@1 (% ± 1 SE)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Cross-Domain Retention & Generalization (7 Benchmarks, N=100 each, enable_thinking=False)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.3)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in benches], fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Timeout Rate (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Cross-Domain Timeout Rate (512 max tokens) — TB-v1 MCQ-vs.-Generation Split", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Figure 10. Complete 7-Benchmark Cross-Domain Suite (28 Verified Runs; *MMLU-Pro STEM = open GPQA proxy)", fontsize=12.2, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out = ASSETS / "fig10_phase3_cross_domain.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig12_phase4(p42: Dict, p43: Dict, p41: Dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))

    # Panel A: Phase 4.2 iterative WSP rounds (val_probe loop% + strat64 outcome)
    labels_a = ["R0 Base\n(val)", "R1 k=42,a=10\n(val)", "R2 +a=6\n(val)", "R3 +a=2..6\n(val)", "R2 Final\n(MATH strat64)"]
    loops_a = [75.0, 18.75, 93.75, 0.0, p42["math500_strat64_2048_greedy"]["loop_rate_pct"]]
    closes_a = [0.0, 0.0, 6.25, 0.0, p42["math500_strat64_2048_greedy"]["think_close_rate_pct"]]
    xa = np.arange(len(labels_a))
    wa = 0.34
    b1 = ax1.bar(xa - wa/2, loops_a, wa, label="Loop %", color=C_RED, zorder=3)
    b2 = ax1.bar(xa + wa/2, closes_a, wa, label="</think> Close %", color=C_GREEN, zorder=3)
    for bi in b1:
        ax1.text(bi.get_x() + bi.get_width()/2, bi.get_height() + 2.0, f"{bi.get_height():.1f}", ha="center", fontsize=7.0, fontweight="bold")
    for bi in b2:
        ax1.text(bi.get_x() + bi.get_width()/2, bi.get_height() + 2.0, f"{bi.get_height():.1f}", ha="center", fontsize=7.0, fontweight="bold")
    ax1.annotate("Unconstrained\n||ΔW||_F = 25.59\n(14.6x single-shot!)",
                 xy=(2, 94.5), xytext=(2.85, 76), ha="center", fontsize=7.4, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#fecaca"))
    ax1.set_xticks(xa); ax1.set_xticklabels(labels_a, fontsize=7.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Phase 4.2 Iterative WSP: Norm Blow-Up Without Trust Region", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", zorder=0); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8)

    # Panel B: Three distinct routes to 40.62% on MATH-500 strat64 (4096 tok, t=0.6)
    g = p43["math500_strat64_t06_4096"]
    sw = {r["alpha"]: r for r in p41["strat64_sweep"]}
    cats_b = ["TB-v2\nUnpatched", "TB-v2 +\nrp=1.08", "TB-v2 +\npost_vwait a=4\n(no rp)", "TB-v2 +\nGRPO (16 st)\n(no rp, no WSP)"]
    acc_b = [39.06, 40.62, sw[4.0]["accuracy_pct"], g["accuracy_pct"]]
    to_b = [43.75, 35.94, sw[4.0]["timeout_rate_pct"], g["timeout_rate_pct"]]
    lp_b = [62.50, 43.75, sw[4.0]["loop_rate_pct"], g["loop_rate_pct"]]
    cl_b = [57.81, 65.62, sw[4.0]["think_close_rate_pct"], g["think_close_rate_pct"]]

    xb = np.arange(len(cats_b))
    wb = 0.20
    bars = [
        ax2.bar(xb - 1.5*wb, acc_b, wb, label="Acc %", color=C_BLUE, zorder=3),
        ax2.bar(xb - 0.5*wb, cl_b, wb, label="</think> %", color=C_GREEN, zorder=3),
        ax2.bar(xb + 0.5*wb, lp_b, wb, label="Loop %", color=C_AMBER, zorder=3),
        ax2.bar(xb + 1.5*wb, to_b, wb, label="Timeout %", color=C_RED, zorder=3),
    ]
    for grp in bars:
        for bi in grp:
            ax2.text(bi.get_x() + bi.get_width()/2, bi.get_height() + 1.2, f"{bi.get_height():.0f}", ha="center", fontsize=6.4, fontweight="bold")
    ax2.set_xticks(xb); ax2.set_xticklabels(cats_b, fontsize=7.6)
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("Rate (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Three Paths to 40.62% on strat64 (GRPO Peak: 2,658 MiB)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", zorder=0); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.5)

    fig.suptitle("Figure 12. Phase 4 Future Work Implemented: Iterative WSP Stability vs. Post-LoRA Alignment & GRPO", fontsize=12.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = ASSETS / "fig12_phase4_future_work.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    p2 = _lj(OUT / "phase2_math500_full_stats.json")
    p3 = _lj(OUT / "phase3_cross_domain.json")
    p41 = _lj(P4 / "phase4_1_post_lora_reextract.json")
    p42 = _lj(P4 / "phase4_2_iterative_wsp.json")
    p43 = _lj(P4 / "phase4_3_grpo_results.json")
    kb = _lj(P4 / "kernel_benchmark_windows_pytorch_fallback.json")

    # Compute exact paired McNemar tests for Phase 4.2 & Phase 4.3
    m_base = _correct_map(OUT / "eval_baseline_strat64.jsonl")
    m_ta = _correct_map(OUT / "eval_track_a_strat64.jsonl")
    m_tb1 = {k: v for k, v in _correct_map(OUT / "eval_track_b.jsonl").items() if k in m_base}
    m_t06 = _correct_map(LC / "eval_strat64_t06_4096.jsonl")
    m_rp4 = _correct_map(LC / "eval_s64_t06_rp108_4096.jsonl")
    m_a4 = _correct_map(P4 / "tbv2_post_vwait_a4.0_s64.jsonl")
    m_iter = _correct_map(P4 / "track_a_iterative_strat64_2048.jsonl")
    m_grpo = _correct_map(P4 / "tbv2_grpo_strat64_4096.jsonl")

    p42_p43_mcnemar = [
        _mcnemar(m_base, m_iter, "strat64: Local Base vs Track A Iterative WSP"),
        _mcnemar(m_ta, m_iter, "strat64: Track A Single-Shot vs Iterative WSP"),
        _mcnemar(m_base, m_grpo, "strat64: Local Base vs TB-v2 GRPO (16 st)"),
        _mcnemar(m_tb1, m_grpo, "strat64: TB-v1 Terse vs TB-v2 GRPO (16 st)"),
        _mcnemar(m_t06, m_grpo, "strat64: TB-v2 Unpatched vs TB-v2 GRPO (16 st)"),
        _mcnemar(m_rp4, m_grpo, "strat64: TB-v2 + rp=1.08 vs TB-v2 GRPO (16 st)"),
        _mcnemar(m_a4, m_grpo, "strat64: TB-v2 + post_vwait a=4 vs TB-v2 GRPO (16 st)"),
    ]
    p2["phase4_2_4_3_mcnemar_tests"] = p42_p43_mcnemar
    p2["wilson_95_cis_strat64"] = {
        "local_base": list(_wilson(sum(m_base.values()), len(m_base))),
        "track_a_single": list(_wilson(sum(m_ta.values()), len(m_ta))),
        "track_a_iterative": list(_wilson(sum(m_iter.values()), len(m_iter))),
        "tb_v1_terse": list(_wilson(sum(m_tb1.values()), len(m_tb1))),
        "tb_v2_t06": list(_wilson(sum(m_t06.values()), len(m_t06))),
        "tb_v2_rp108": list(_wilson(sum(m_rp4.values()), len(m_rp4))),
        "tb_v2_post_vwait_a4": list(_wilson(sum(m_a4.values()), len(m_a4))),
        "tb_v2_grpo": list(_wilson(sum(m_grpo.values()), len(m_grpo))),
    }
    (OUT / "phase2_math500_full_stats.json").write_text(json.dumps(p2, indent=2), encoding="utf-8")

    f10 = make_fig10_full7(p3)
    f12 = make_fig12_phase4(p42, p43, p41)
    print(f"FIGURES:\n  {f10} ({f10.stat().st_size/1024:.1f} KB)\n  {f12} ({f12.stat().st_size/1024:.1f} KB)")
    print("WILSON 95% CIs:", p2["wilson_95_cis_strat64"])
    print("PHASE 4.2 & 4.3 MCNEMAR:")
    for r in p42_p43_mcnemar:
        print(f"  {r['label']:54s} | Δ={r['delta_pp']:+6.2f} | n10={r['n10']:2d} n01={r['n01']:2d} | chi2={r['chi2_cc']:7.4f} | p={r['p_exact']:.6f}")


if __name__ == "__main__":
    main()
