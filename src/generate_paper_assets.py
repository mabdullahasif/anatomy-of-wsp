from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

OUT = Path(r"E:\wsp-rtx5060\outputs")
LC = OUT / "track_b_longcot"
ASSETS = OUT / "paper_assets"
FRAMES = ASSETS / "_frames"
ASSETS.mkdir(parents=True, exist_ok=True)
FRAMES.mkdir(parents=True, exist_ok=True)

# Clean colorblind-safe publication palette (white background for LaTeX/IEEE/NeurIPS)
C_GRAY = "#64748b"
C_DARK = "#1e293b"
C_BLUE = "#0284c7"
C_TEAL = "#0d9488"
C_GREEN = "#16a34a"
C_AMBER = "#d97706"
C_ORANGE = "#ea580c"
C_PURPLE = "#7c3aed"
C_PINK = "#db2777"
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
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _binomial_se_pct(p_pct: float, n: int) -> float:
    p = max(0.0, min(1.0, p_pct / 100.0))
    return 100.0 * math.sqrt(p * (1.0 - p) / max(n, 1))


def _fin_acc(p: Path) -> Tuple[int, int, float]:
    if not p.exists():
        return 0, 0, 0.0
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    fin = [r for r in rows if not r["hit_token_limit"]]
    ok = sum(r["correct"] for r in fin)
    return ok, len(fin), (100.0 * ok / max(len(fin), 1))


def load_all() -> Dict:
    return {
        "base": _lj(OUT / "eval_baseline_summary.json"),
        "ta": _lj(OUT / "eval_track_a_summary.json"),
        "tb1_s64": _lj(OUT / "eval_track_b_strat64_summary.json"),
        "tb1_500": _lj(OUT / "eval_track_b_summary.json"),
        "tb1_train": _lj(OUT / "track_b_train_summary.json"),
        "lc_train": _lj(LC / "train_summary.json"),
        "lc_g": _lj(LC / "eval_strat64_greedy_4096_summary.json"),
        "lc_t06": _lj(LC / "eval_strat64_t06_4096_summary.json"),
        "unlock": _lj(LC / "unlock_results.json"),
        "causal": _lj(OUT / "causal_loop_discovery.json"),
        "vwait": _lj(OUT / "vwait_sweep_results.json"),
        "alpha": _lj(OUT / "alpha_sweep_results.json"),
        "fin_t06": _fin_acc(LC / "eval_strat64_t06_4096.jsonl"),
        "fin_rp4": _fin_acc(LC / "eval_s64_t06_rp108_4096.jsonl"),
        "fin_rp8": _fin_acc(LC / "eval_s64_best_8192.jsonl"),
        "fin_wsp10": _fin_acc(LC / "eval_s64_t06_wsp10_4096.jsonl"),
        "fin_wsp06": _fin_acc(LC / "eval_s64_t06_wsp06_rp105_4096.jsonl"),
    }


def make_fig1(d: Dict) -> Path:
    unlock = d["unlock"]
    entries = [
        ("Blog Base\n(N=500, ref)", 7.9, 500, C_GRAY, "ref"),
        ("Blog WSP\n(0-grad, ref)", 48.1, 500, C_BLUE, "ref"),
        ("Local Base\n(2k, greedy)", d["base"]["accuracy_pct"], 64, "#94a3b8", "local"),
        ("Track A WSP\n(0.015%, 0-grad)", d["ta"]["accuracy_pct"], 64, C_GREEN, "local"),
        ("TB-v1 Terse\n(N=500, 4k)", d["tb1_500"]["accuracy_pct"], 500, C_AMBER, "local"),
        ("TB-v1 Terse\n(N=64, 4k)", d["tb1_s64"]["accuracy_pct"], 64, C_ORANGE, "local"),
        ("TB-v2 OpenR1\n(4k, greedy)", d["lc_g"]["accuracy_pct"], 64, "#818cf8", "local"),
        ("TB-v2 OpenR1\n(4k, t=0.6)", d["lc_t06"]["accuracy_pct"], 64, C_PURPLE, "local"),
        ("R1+WSP0.6\n+rp1.05 (4k)", unlock["longcot_wsp06_rp105_4096"]["accuracy_pct"], 64, C_TEAL, "local"),
        ("R1+rp1.08\n(4k, t=0.6)", unlock["longcot_rp108_4096"]["accuracy_pct"], 64, C_PINK, "local"),
        ("R1+rp1.08\n(8k, t=0.6)", unlock["longcot_rp108_4096_8192"]["accuracy_pct"], 64, C_RED, "local"),
    ]
    labels, vals, ns, cols, kinds = zip(*entries)
    errs = [_binomial_se_pct(v, n) for v, n in zip(vals, ns)]

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=cols, width=0.68, edgecolor="white", linewidth=0.8, zorder=3)
    ax.errorbar(x, vals, yerr=errs, fmt="none", ecolor="#0f172a", elinewidth=1.0, capsize=2.8, capthick=1.0, zorder=4)
    ax.axhline(48.1, color=C_BLUE, linestyle="--", linewidth=1.3, alpha=0.85, zorder=2, label="Blog 0-grad WSP reference (48.1%)")
    ax.axhline(7.9, color=C_GRAY, linestyle=":", linewidth=1.0, alpha=0.7, zorder=2, label="Blog baseline reference (7.9%)")

    for i, (b, v, e) in enumerate(zip(bars, vals, errs)):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("MATH-500 Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 62)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Figure 1. Qwen3.5-0.8B MATH-500 Accuracy Across Tracks (±1 Binomial SE)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.5)
    plt.tight_layout()
    out = ASSETS / "fig1_accuracy_and_blog_comparison.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2(d: Dict) -> Path:
    unlock = d["unlock"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel A: Timeout, Loop, </think>
    cats = ["Local Base\n(2k, greedy)", "Track A WSP\n(2k, greedy)", "TB-v1\n(N=500, 4k)", "TB-v2 R1\n(t=0.6, 4k)", "R1+rp1.08\n(t=0.6, 4k)", "R1+rp1.08\n(t=0.6, 8k)"]
    to = [
        d["base"]["timeout_rate_pct"], d["ta"]["timeout_rate_pct"], d["tb1_500"]["timeout_rate_pct"],
        d["lc_t06"]["timeout_rate_pct"], unlock["longcot_rp108_4096"]["timeout_rate_pct"], unlock["longcot_rp108_4096_8192"]["timeout_rate_pct"],
    ]
    lp = [
        d["base"]["loop_rate_pct"], d["ta"]["loop_rate_pct"], d["tb1_500"]["loop_rate_pct"],
        d["lc_t06"]["loop_rate_pct"], unlock["longcot_rp108_4096"]["loop_rate_pct"], unlock["longcot_rp108_4096_8192"]["loop_rate_pct"],
    ]
    cl = [
        d["base"]["think_close_rate_pct"], d["ta"]["think_close_rate_pct"], d["tb1_500"]["think_close_rate_pct"],
        d["lc_t06"]["think_close_rate_pct"], unlock["longcot_rp108_4096"]["think_close_rate_pct"], unlock["longcot_rp108_4096_8192"]["think_close_rate_pct"],
    ]
    x = np.arange(len(cats))
    w = 0.26
    b1 = ax1.bar(x - w, to, w, label="Timeout %", color=C_RED, zorder=3)
    b2 = ax1.bar(x, lp, w, label="Repetition Loop %", color=C_PURPLE, zorder=3)
    b3 = ax1.bar(x + w, cl, w, label="</think> Close %", color=C_GREEN, zorder=3)
    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.0f}", ha="center", fontsize=6.6, color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.6)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Timeout, Loop & </think> Closure Rates", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8)

    # Panel B: Overall vs Finished-Only Accuracy
    fcats = ["R1 t=0.6\n(4096)", "R1+WSP1.0\n(4096)", "R1+WSP0.6\n+rp1.05 (4k)", "R1+rp1.08\n(4096)", "R1+rp1.08\n(8192)"]
    ov = [
        d["lc_t06"]["accuracy_pct"],
        unlock["longcot_wsp10_4096"]["accuracy_pct"],
        unlock["longcot_wsp06_rp105_4096"]["accuracy_pct"],
        unlock["longcot_rp108_4096"]["accuracy_pct"],
        unlock["longcot_rp108_4096_8192"]["accuracy_pct"],
    ]
    fn = [d["fin_t06"][2], d["fin_wsp10"][2], d["fin_wsp06"][2], d["fin_rp4"][2], d["fin_rp8"][2]]
    fn_lbl = [
        f"{d['fin_t06'][0]}/{d['fin_t06'][1]}",
        f"{d['fin_wsp10'][0]}/{d['fin_wsp10'][1]}",
        f"{d['fin_wsp06'][0]}/{d['fin_wsp06'][1]}",
        f"{d['fin_rp4'][0]}/{d['fin_rp4'][1]}",
        f"{d['fin_rp8'][0]}/{d['fin_rp8'][1]}",
    ]
    x2 = np.arange(len(fcats))
    w2 = 0.35
    bo = ax2.bar(x2 - w2 / 2, ov, w2, label="Overall Acc (N=64)", color=C_BLUE, zorder=3)
    bf = ax2.bar(x2 + w2 / 2, fn, w2, label="Finished-Only Acc", color=C_TEAL, zorder=3)
    ax2.axhline(48.1, color=C_GRAY, linestyle="--", linewidth=1.1, label="Blog ref (48.1%)")
    for b, v in zip(bo, ov):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=7.2, fontweight="bold")
    for b, v, fl in zip(bf, fn, fn_lbl):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%\n({fl})", ha="center", fontsize=6.6, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(fcats, fontsize=7.8)
    ax2.set_ylim(0, 84)
    ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Overall vs. Finished-Only Accuracy (Over-Thinking Effect)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8)

    fig.suptitle("Figure 2. Behavioral Breakdown: Curing Repetition Loops vs. Reasoning Precision", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = ASSETS / "fig2_timeout_loop_closure.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3(d: Dict) -> Path:
    causal = d["causal"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: 24-layer causal loop separability
    l_idx = [r["layer"] for r in causal]
    res_d = [r["res_cohen_d"] for r in causal]
    cols = [C_GREEN if r["layer"] in (15, 19) else (C_BLUE if r["type"] == "full_attn" else "#94a3b8") for r in causal]
    ax1.bar(l_idx, res_d, color=cols, edgecolor="white", linewidth=0.6, zorder=3)
    ax1.set_xticks(l_idx)
    ax1.set_xticklabels([str(i) for i in l_idx], fontsize=7.5)
    ax1.set_xlabel("Decoder Layer Index (0–23)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Loop-vs-</think> Cohen's d (Residual)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Zero-Gradient Causal Loop Signal Across 24 Hybrid Layers", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 4.55)
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        handles=[
            Patch(facecolor="#94a3b8", label="Linear-Attn (18)"),
            Patch(facecolor=C_BLUE, label="Full-Attn (6)"),
            Patch(facecolor=C_GREEN, label="Patched L15/19 (0.0153%)"),
        ],
        loc="upper center", ncol=3, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.6,
    )

    # Panel B: Zero-grad v_wait_mlp alpha sweep loop suppression
    sweep_pts = [
        ("Base\n(α=0)", 89.6, 0.0, "#94a3b8"),
        ("L15/19\nα=6", 75.0, 6.25, C_GREEN),
        ("L15/19\nα=10", 93.75, 0.0, C_BLUE),
        ("L15/19\nα=14", 87.5, 0.0, C_BLUE),
        ("L15/19\nα=18", 75.0, 0.0, C_BLUE),
        ("L15/19\nα=24", 37.5, 0.0, C_TEAL),
        ("L15/19/23\nα=12 (k=42)", 6.2, 0.0, C_PURPLE),
    ]
    slbl, sloop, sacc, scols = zip(*sweep_pts)
    sx = np.arange(len(slbl))
    bs = ax2.bar(sx, sloop, color=scols, width=0.62, edgecolor="white", zorder=3)
    for b, lv, av in zip(bs, sloop, sacc):
        txt = f"{lv:.1f}%" + (f"\n({av:.1f}% acc)" if av > 0 else "")
        ax2.text(b.get_x() + b.get_width() / 2, lv + 1.8, txt, ha="center", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(slbl, fontsize=7.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Repetition Loop Rate (%) on Disjoint Val", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Zero-Gradient Loop Control via v_wait_mlp (≤0.0154% Weights)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Figure 3. Mechanistic Loop Forensics & Zero-Gradient Weight-Space Control", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = ASSETS / "fig3_layer_loop_forensics.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4(d: Dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # Panel A: Validation Loss Curves
    h1 = d["tb1_train"].get("history", [])
    h2 = d["lc_train"].get("history", [])
    if h1:
        ax1.plot([p["step"] for p in h1], [p["val_loss"] for p in h1], "-o", color=C_ORANGE, linewidth=2.2, markersize=5, label="TB-v1 Terse hendrycks_math (3,185 ex)")
    if h2:
        ax1.plot([p["step"] for p in h2], [p["val_loss"] for p in h2], "-s", color=C_PURPLE, linewidth=2.2, markersize=5, label="TB-v2 OpenR1 Long-CoT (1,800 ex)")
    ax1.set_xlabel("Optimizer Step", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Validation Cross-Entropy Loss", fontsize=10, fontweight="bold")
    ax1.set_title("(a) bf16 LoRA Validation Loss Convergence (r=32, α=64)", fontsize=11, fontweight="bold")
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.2)

    # Panel B: VRAM Engineering Breakthrough (Chunked CE)
    vcats = ["Standard CE\n(bs=1, L=2304)", "Chunked CE (256)\n(bs=1, L=2304)", "Chunked CE (512)\n(bs=2, L≤2304)", "TB-v1 Std CE\n(bs=1, L≤1536)", "Eval t=0.6\n(bs=16, L=4096)"]
    vvals = [7793, 2758, 3693, 7153, 3587]
    vcols = [C_RED, C_GREEN, C_TEAL, C_ORANGE, C_BLUE]
    vx = np.arange(len(vcats))
    vb = ax2.bar(vx, vvals, color=vcols, width=0.6, edgecolor="white", zorder=3)
    ax2.axhline(8151, color=C_RED, linestyle="--", linewidth=1.3, label="RTX 5060 Laptop VRAM Cap (8,151 MiB)")
    for b, v in zip(vb, vvals):
        if v >= 7700:
            ax2.text(b.get_x() + b.get_width() / 2, v + 520, f"{v:,} MiB\n(WDDM paging!)", ha="center", fontsize=7.1, fontweight="bold", color=C_RED)
        else:
            ax2.text(b.get_x() + b.get_width() / 2, v + 180, f"{v:,} MiB", ha="center", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(vx)
    ax2.set_xticklabels(vcats, fontsize=7.6)
    ax2.set_ylim(0, 10100)
    ax2.set_ylabel("Peak GPU Memory (MiB)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Exact Chunked lm_head CE Memory Reduction (248k Vocab)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8)

    fig.suptitle("Figure 4. Training Optimization & Consumer 8 GB GPU Systems Efficiency", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = ASSETS / "fig4_training_and_vram.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig5(d: Dict) -> Path:
    unlock = d["unlock"]
    levels = ["1", "2", "3", "4", "5"]
    series = [
        ("TB-v1 Terse (N=500)", d["tb1_500"], C_AMBER),
        ("TB-v2 R1 t=0.6 (4k)", d["lc_t06"], C_PURPLE),
        ("R1+WSP0.6+rp1.05 (4k)", unlock["longcot_wsp06_rp105_4096"], C_TEAL),
        ("R1+rp1.08 (4k)", unlock["longcot_rp108_4096"], C_PINK),
        ("R1+rp1.08 (8k)", unlock["longcot_rp108_4096_8192"], C_RED),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    x = np.arange(len(levels))
    w = 0.16
    for i, (name, sd, c) in enumerate(series):
        yv = [sd.get("by_level", {}).get(lv, {}).get("accuracy_pct", 0.0) for lv in levels]
        ax1.bar(x + (i - 2.0) * w, yv, w, label=name, color=c, edgecolor="white", linewidth=0.4, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Level {lv}" for lv in levels], fontsize=9)
    ax1.set_ylim(0, 95)
    ax1.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Accuracy by MATH Difficulty Level", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.6)

    # Panel B: Timeout rate by level
    for i, (name, sd, c) in enumerate(series):
        tv = []
        for lv in levels:
            cell = sd.get("by_level", {}).get(lv, {"n": 1, "timeout": 0})
            tv.append(100.0 * cell.get("timeout", 0) / max(cell.get("n", 1), 1))
        ax2.bar(x + (i - 2.0) * w, tv, w, label=name, color=c, edgecolor="white", linewidth=0.4, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Level {lv}" for lv in levels], fontsize=9)
    ax2.set_ylim(0, 90)
    ax2.set_ylabel("Token Timeout Rate (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Timeout Rate by Difficulty Level", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Figure 5. MATH-500 Performance & Timeout Profile Across Difficulty Levels 1–5", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = ASSETS / "fig5_difficulty_breakdown.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_gif1_progression(d: Dict) -> Path:
    unlock = d["unlock"]
    stages = [
        ("Local Base\n(2k, greedy)", d["base"]["accuracy_pct"], d["base"]["think_close_rate_pct"], "#94a3b8"),
        ("Track A WSP\n(0.015%, 0-grad)", d["ta"]["accuracy_pct"], d["ta"]["think_close_rate_pct"], C_GREEN),
        ("TB-v1 Terse\n(N=500, 4k)", d["tb1_500"]["accuracy_pct"], d["tb1_500"]["think_close_rate_pct"], C_AMBER),
        ("TB-v1 Terse\n(N=64, 4k)", d["tb1_s64"]["accuracy_pct"], d["tb1_s64"]["think_close_rate_pct"], C_ORANGE),
        ("OpenR1 R1\n(4k, greedy)", d["lc_g"]["accuracy_pct"], d["lc_g"]["think_close_rate_pct"], "#818cf8"),
        ("OpenR1 R1\n(4k, t=0.6)", d["lc_t06"]["accuracy_pct"], d["lc_t06"]["think_close_rate_pct"], C_PURPLE),
        ("R1+rp1.08\n(4k, t=0.6)", unlock["longcot_rp108_4096"]["accuracy_pct"], unlock["longcot_rp108_4096"]["think_close_rate_pct"], C_PINK),
        ("R1+rp1.08\n(8k, t=0.6)", unlock["longcot_rp108_4096_8192"]["accuracy_pct"], unlock["longcot_rp108_4096_8192"]["think_close_rate_pct"], C_RED),
    ]
    labels = [s[0] for s in stages]
    targets = [s[1] for s in stages]
    closes = [s[2] for s in stages]
    cols = [s[3] for s in stages]

    imgs = []
    frame_paths = []
    for k in range(len(stages)):
        for sub in np.linspace(0.25, 1.0, 4):
            fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=130)
            fig.patch.set_facecolor("#0f172a")
            ax.set_facecolor("#1e293b")
            ax.tick_params(colors="#e2e8f0", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#334155")
            cur_vals = [targets[i] if i < k else (targets[i] * sub if i == k else 0.0) for i in range(len(stages))]
            bars = ax.bar(range(len(stages)), cur_vals, color=cols, width=0.66, edgecolor="#0f172a")
            ax.axhline(48.1, color="#38bdf8", linestyle="--", linewidth=1.4, label="Blog 0-grad WSP (48.1%)")
            ax.axhline(7.9, color="#64748b", linestyle=":", linewidth=1.0, label="Blog Base (7.9%)")
            for i, (b, v) in enumerate(zip(bars, cur_vals)):
                if i <= k and v > 0.3:
                    ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", color="#f8fafc", fontsize=8.5, fontweight="bold")
            ax.set_xticks(range(len(stages)))
            ax.set_xticklabels(labels, fontsize=7.6)
            ax.set_ylim(0, 58)
            ax.set_ylabel("MATH-500 Accuracy (%)", color="#e2e8f0", fontsize=10, fontweight="bold")
            ax.set_title(
                f"Local RTX 5060 Progression — Step {k+1}/{len(stages)}: {labels[k].replace(chr(10),' ')}  |  </think> = {closes[k]:.1f}%",
                color="#f8fafc", fontsize=11, fontweight="bold", pad=12,
            )
            ax.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)
            plt.tight_layout()
            fp = FRAMES / f"g1_{len(imgs):03d}.png"
            fig.savefig(str(fp), facecolor=fig.get_facecolor())
            plt.close(fig)
            imgs.append(Image.open(fp).convert("P", palette=Image.ADAPTIVE))
            frame_paths.append(fp)

    # Pause on final frame
    for _ in range(10):
        imgs.append(imgs[-1])
    out = ASSETS / "gif1_experiment_progression.gif"
    imgs[0].save(str(out), save_all=True, append_images=imgs[1:], duration=170, loop=0, optimize=True)
    return out


def make_gif2_layers(d: Dict) -> Path:
    causal = d["causal"]
    n = len(causal)
    res_d = [r["res_cohen_d"] for r in causal]
    cols = ["#22c55e" if r["layer"] in (15, 19) else ("#38bdf8" if r["type"] == "full_attn" else "#64748b") for r in causal]

    imgs = []
    for k in range(n):
        fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=130)
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        cur = [res_d[i] if i <= k else 0.0 for i in range(n)]
        ax.bar(range(n), cur, color=cols, edgecolor="#0f172a", width=0.72)
        if k in (15, 19):
            ax.annotate(f"Patched L{k}\n(full_attn)", xy=(k, res_d[k]), xytext=(k, res_d[k] + 0.42),
                        ha="center", color="#4ade80", fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(n))
        ax.set_xticklabels([str(i) for i in range(n)], fontsize=7.5)
        ax.set_ylim(0, 4.25)
        ax.set_xlabel("Qwen3.5-0.8B Decoder Layer (Blue = Full-Attn, Green = Patched L15/19)", color="#e2e8f0", fontsize=9.5)
        ax.set_ylabel("Loop-vs-</think> Cohen's d", color="#e2e8f0", fontsize=10, fontweight="bold")
        r = causal[k]
        ax.set_title(
            f"Zero-Gradient Loop Signal Scan — Layer {k:02d} ({r['type']}) | d={r['res_cohen_d']:.2f} | AUROC={r['res_auroc']:.3f}",
            color="#f8fafc", fontsize=11, fontweight="bold", pad=10,
        )
        plt.tight_layout()
        fp = FRAMES / f"g2_{k:02d}.png"
        fig.savefig(str(fp), facecolor=fig.get_facecolor())
        plt.close(fig)
        imgs.append(Image.open(fp).convert("P", palette=Image.ADAPTIVE))

    for _ in range(10):
        imgs.append(imgs[-1])
    out = ASSETS / "gif2_loop_vs_closure_layers.gif"
    imgs[0].save(str(out), save_all=True, append_images=imgs[1:], duration=200, loop=0, optimize=True)
    return out


def make_gif3_alpha() -> Path:
    pts = [
        ("Unpatched Baseline (α = 0)", 89.6, 0.0, "#64748b", "0 weights edited"),
        ("L15/19 down_proj (α = 6)", 75.0, 6.25, "#22c55e", "130,524 weights (0.0153%)"),
        ("L15/19 down_proj (α = 10)", 93.75, 0.0, "#38bdf8", "131,072 weights (0.0154%)"),
        ("L15/19 down_proj (α = 14)", 87.5, 0.0, "#38bdf8", "131,072 weights (0.0154%)"),
        ("L15/19 down_proj (α = 18)", 75.0, 0.0, "#0ea5e9", "131,072 weights (0.0154%)"),
        ("L15/19 down_proj (α = 24)", 37.5, 0.0, "#14b8a6", "131,072 weights (0.0154%)"),
        ("L15/19/23 down_proj (α = 12, k=42)", 6.2, 0.0, "#a855f7", "129,024 weights (0.0151%)"),
    ]
    short_x = ["Base", "α=6", "α=10", "α=14", "α=18", "α=24", "3L α=12"]
    imgs = []
    for k in range(len(pts)):
        fig, ax = plt.subplots(figsize=(9.6, 4.7), dpi=130)
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        cur = [pts[i][1] if i <= k else 0.0 for i in range(len(pts))]
        cols = [pts[i][3] for i in range(len(pts))]
        bars = ax.bar(range(len(pts)), cur, color=cols, width=0.62, edgecolor="#0f172a")
        for i, (b, v) in enumerate(zip(bars, cur)):
            if i <= k:
                ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", color="#f8fafc", fontsize=8.8, fontweight="bold")
        ax.set_xticks(range(len(pts)))
        ax.set_xticklabels(short_x, fontsize=9)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Repetition Loop Rate (%) — Disjoint Val", color="#e2e8f0", fontsize=10, fontweight="bold")
        ax.set_title(
            f"Zero-Gradient Loop Suppression: {pts[k][0]}  [{pts[k][4]}]",
            color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10,
        )
        plt.tight_layout()
        fp = FRAMES / f"g3_{k:02d}.png"
        fig.savefig(str(fp), facecolor=fig.get_facecolor())
        plt.close(fig)
        imgs.append(Image.open(fp).convert("P", palette=Image.ADAPTIVE))

    for _ in range(10):
        imgs.append(imgs[-1])
    out = ASSETS / "gif3_wsp_alpha_control.gif"
    imgs[0].save(str(out), save_all=True, append_images=imgs[1:], duration=550, loop=0, optimize=True)
    return out


def main() -> None:
    d = load_all()
    outputs = [
        make_fig1(d),
        make_fig2(d),
        make_fig3(d),
        make_fig4(d),
        make_fig5(d),
        make_gif1_progression(d),
        make_gif2_layers(d),
        make_gif3_alpha(),
    ]
    for p in outputs:
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
