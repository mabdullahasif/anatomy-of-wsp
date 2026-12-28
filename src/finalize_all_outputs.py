from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, chi2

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
    return json.loads(p.read_text(encoding="utf-8"))


def _correct_map(p: Path) -> Dict[str, bool]:
    out = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            out[str(r["id"])] = bool(r["correct"])
    return out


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


def _wilson(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return round(100.0 * max(0.0, cen - hw), 2), round(100.0 * min(1.0, cen + hw), 2)


def make_fig9(p1: Dict) -> Path:
    rd = p1["aggregates"]["random_direction"]
    rc = p1["aggregates"]["random_column"]
    tw = p1["reference_true_wsp_probe16"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    cats = ["True v_wait_mlp\n(L15/19, α=6)", "Random Direction\n(3 seeds, cos=0.0)", "Random Columns\n(3 seeds, k=64)"]
    x = np.arange(len(cats))
    w = 0.25

    acc_m = [tw["accuracy_pct"], rd["accuracy_pct"]["mean"], rc["accuracy_pct"]["mean"]]
    cl_m = [tw["think_close_rate_pct"], rd["think_close_rate_pct"]["mean"], rc["think_close_rate_pct"]["mean"]]
    lp_m = [tw["loop_rate_pct"], rd["loop_rate_pct"]["mean"], rc["loop_rate_pct"]["mean"]]
    lp_sd = [0.0, rd["loop_rate_pct"]["sd"], rc["loop_rate_pct"]["sd"]]

    b1 = ax1.bar(x - w, lp_m, w, yerr=lp_sd, capsize=3, label="Loop %", color=C_PURPLE, zorder=3)
    b2 = ax1.bar(x, cl_m, w, label="</think> Close %", color=C_GREEN, zorder=3)
    b3 = ax1.bar(x + w, acc_m, w, label="Accuracy %", color=C_BLUE, zorder=3)
    for b, v, s in zip(b1, lp_m, lp_sd):
        ax1.text(b.get_x() + b.get_width() / 2, v + s + 2.2, f"{v:.1f}%", ha="center", fontsize=7.0, fontweight="bold")
    for b, v in zip(b2, cl_m):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=6.8)
    for b, v in zip(b3, acc_m):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=6.8)

    ax1.set_xticks(x); ax1.set_xticklabels(cats, fontsize=8.0)
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Closure & Loop Rates (Matched ||ΔW||_F = 1.7558)", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", zorder=0); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8)

    # Panel B: Repetition Severity (mean max n-gram repeat)
    rcats = ["Random Direction\n(ortho cos=0.0)", "Random Columns\n(true v_wait_mlp)"]
    rm = [rd["mean_max_ngram_repeat"]["mean"], rc["mean_max_ngram_repeat"]["mean"]]
    rs = [rd["mean_max_ngram_repeat"]["sd"], rc["mean_max_ngram_repeat"]["sd"]]
    rx = np.arange(len(rcats))
    rb = ax2.bar(rx, rm, yerr=rs, capsize=4, width=0.52, color=[C_RED, C_TEAL], zorder=3)
    for b, m, s in zip(rb, rm, rs):
        ax2.text(b.get_x() + b.get_width() / 2, m + s + 0.7, f"{m:.2f} ± {s:.2f}", ha="center", fontsize=8.8, fontweight="bold")
    ax2.annotate("−40.2% repetition\nseverity from direction alone", xy=(1, 15.6), xytext=(0.62, 23.2),
                 ha="center", fontsize=8.0, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0fdfa", edgecolor="#99f6e4"))
    ax2.set_xticks(rx); ax2.set_xticklabels(rcats, fontsize=8.8)
    ax2.set_ylim(0, 28.5)
    ax2.set_ylabel("Mean Max 10-gram Repeat Count", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Direction Specificity on Repetition Severity (3 Seeds)", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", zorder=0); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Figure 9. Phase 1 Negative Controls: Direction vs. Column Specificity (val_tune, N=16, 1536 tok)", fontsize=12.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = ASSETS / "fig9_phase1_specificity_controls.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig10(p3: Dict) -> Path:
    models = [("local_base", "Local Base", "#94a3b8"), ("track_a_wsp", "Track A WSP", C_GREEN), ("tb_v1_terse", "TB-v1 Terse", C_ORANGE), ("tb_v2_longcot", "TB-v2 OpenR1", C_PURPLE)]
    benches = [("gsm8k", "GSM8K\n(N=100)"), ("arc_challenge", "ARC-Challenge\n(N=100)"), ("mmlu", "MMLU\n(N=100)")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7))
    x = np.arange(len(benches)); w = 0.19

    for i, (mk, mname, col) in enumerate(models):
        accs = [p3[mk][bk]["acc_pct"] for bk, _ in benches]
        ses = [p3[mk][bk]["se_pct"] for bk, _ in benches]
        tos = [p3[mk][bk]["timeout_rate_pct"] for bk, _ in benches]
        b = ax1.bar(x + (i - 1.5) * w, accs, w, yerr=ses, capsize=2, label=mname, color=col, zorder=3)
        for bi, av in zip(b, accs):
            ax1.text(bi.get_x() + bi.get_width() / 2, av + 5.6, f"{av:.0f}", ha="center", fontsize=6.4, fontweight="bold")
        bt = ax2.bar(x + (i - 1.5) * w, tos, w, label=mname, color=col, zorder=3)
        for bi, tv in zip(bt, tos):
            ax2.text(bi.get_x() + bi.get_width() / 2, tv + 1.1, f"{tv:.0f}", ha="center", fontsize=6.4, fontweight="bold")

    ax1.set_xticks(x); ax1.set_xticklabels([l for _, l in benches], fontsize=9)
    ax1.set_ylim(0, 82); ax1.set_ylabel("Accuracy % (±1 SE)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Cross-Domain Retention Accuracy (enable_thinking=False)", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", zorder=0); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.6)

    ax2.set_xticks(x); ax2.set_xticklabels([l for _, l in benches], fontsize=9)
    ax2.set_ylim(0, 62); ax2.set_ylabel("Timeout Rate (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Cross-Domain Timeout Rate (512 max tokens)", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", zorder=0); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Figure 10. Phase 3 Cross-Domain Retention: Zero Forgetting in OpenR1 Long-CoT LoRA", fontsize=12.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = ASSETS / "fig10_phase3_cross_domain.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig11(p4: Dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: Cosine shift (basis rotation) after LoRA
    cs = p4["cosine_shift_base_vs_post"]
    ls = list(cs.keys())
    cvs = [cs[k] for k in ls]
    angles = [math.degrees(math.acos(max(-1.0, min(1.0, v)))) for v in cvs]
    bx = np.arange(len(ls))
    bars = ax1.bar(bx, cvs, color=[C_RED, C_ORANGE, C_AMBER, C_GREEN], width=0.58, zorder=3)
    for b, cv, ang in zip(bars, cvs, angles):
        ax1.text(b.get_x() + b.get_width() / 2, cv + 0.025, f"{cv:.3f}\n({ang:.1f}°)", ha="center", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(bx); ax1.set_xticklabels([f"Layer {k}" for k in ls], fontsize=9)
    ax1.set_ylim(0, 1.08); ax1.set_ylabel("Cosine(v_wait_base, v_wait_post_LoRA)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) Subspace Rotation After OpenR1 LoRA Fine-Tuning", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", zorder=0); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B: Stale vs Re-aligned v_wait^(post) on strat64 (4096, t=0.6, NO rep_pen)
    sw = {r["alpha"]: r for r in p4["strat64_sweep"]}
    rcats = ["Unpatched\nTB-v2", "Stale Pre-LoRA\nWSP (α=6)", "Re-aligned\nv_wait^(post) α=2", "Re-aligned\nv_wait^(post) α=4", "Re-aligned\nv_wait^(post) α=6"]
    acc = [39.06, 32.81, sw[2.0]["accuracy_pct"], sw[4.0]["accuracy_pct"], sw[6.0]["accuracy_pct"]]
    to = [43.75, 46.88, sw[2.0]["timeout_rate_pct"], sw[4.0]["timeout_rate_pct"], sw[6.0]["timeout_rate_pct"]]
    cl = [57.81, 56.25, sw[2.0]["think_close_rate_pct"], sw[4.0]["think_close_rate_pct"], sw[6.0]["think_close_rate_pct"]]
    x2 = np.arange(len(rcats)); w2 = 0.25
    ba = ax2.bar(x2 - w2, acc, w2, label="Accuracy %", color=C_BLUE, zorder=3)
    bt = ax2.bar(x2, to, w2, label="Timeout %", color=C_RED, zorder=3)
    bc = ax2.bar(x2 + w2, cl, w2, label="</think> Close %", color=C_GREEN, zorder=3)
    for grp in (ba, bt, bc):
        for bi in grp:
            h = bi.get_height()
            ax2.text(bi.get_x() + bi.get_width() / 2, h + 1.3, f"{h:.0f}", ha="center", fontsize=6.5, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels(rcats, fontsize=7.5)
    ax2.set_ylim(0, 89); ax2.set_ylabel("Rate (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Stale vs. Re-Aligned WSP on TB-v2 (NO rep_pen, 4k)", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", zorder=0); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=3, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.6)

    fig.suptitle("Figure 11. Phase 4.1: Resolving LoRA Basis Mismatch via Post-LoRA v_wait_mlp^(post) Re-Extraction", fontsize=12.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = ASSETS / "fig11_phase4_basis_realignment.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    p1 = _lj(OUT / "phase1_random_controls.json")
    p2 = _lj(OUT / "phase2_math500_full_stats.json")
    p3 = _lj(OUT / "phase3_cross_domain.json")
    p4 = _lj(P4 / "phase4_1_post_lora_reextract.json")

    # Add Phase 4.1 exact McNemar tests + Wilson 95% CIs
    m_base = _correct_map(OUT / "eval_baseline_strat64.jsonl")
    m_tb1_s64 = {k: v for k, v in _correct_map(OUT / "eval_track_b.jsonl").items() if k in m_base}
    m_t06 = _correct_map(LC / "eval_strat64_t06_4096.jsonl")
    m_stale = _correct_map(LC / "eval_s64_t06_wsp10_4096.jsonl")
    m_rp4 = _correct_map(LC / "eval_s64_t06_rp108_4096.jsonl")
    m_a4 = _correct_map(P4 / "tbv2_post_vwait_a4.0_s64.jsonl")
    m_a6 = _correct_map(P4 / "tbv2_post_vwait_a6.0_s64.jsonl")

    extra_mcnemar = [
        _mcnemar(m_base, m_a4, "strat64: Local Base vs TB-v2 + post_vwait α=4.0"),
        _mcnemar(m_tb1_s64, m_a4, "strat64: TB-v1 Terse vs TB-v2 + post_vwait α=4.0"),
        _mcnemar(m_stale, m_a4, "strat64: Stale WSP (α=6) vs Re-aligned post_vwait (α=4.0)"),
        _mcnemar(m_t06, m_a4, "strat64: TB-v2 unpatched vs + post_vwait (α=4.0)"),
        _mcnemar(m_rp4, m_a4, "strat64: TB-v2 + rp=1.08 vs + post_vwait (α=4.0, no rp)"),
        _mcnemar(m_stale, m_a6, "strat64: Stale WSP (α=6) vs Re-aligned post_vwait (α=6.0)"),
    ]
    p2["phase4_1_mcnemar_tests"] = extra_mcnemar
    (OUT / "phase2_math500_full_stats.json").write_text(json.dumps(p2, indent=2), encoding="utf-8")

    # Compute exact finished-only for post_vwait runs
    fin_p4 = {}
    for a in ("2.0", "4.0", "6.0"):
        rows = [json.loads(l) for l in (P4 / f"tbv2_post_vwait_a{a}_s64.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        fin = [r for r in rows if not r["hit_token_limit"]]
        ok = sum(r["correct"] for r in fin)
        k_all = sum(r["correct"] for r in rows)
        fin_p4[a] = {"fin_ok": ok, "fin_n": len(fin), "fin_pct": round(100.0 * ok / len(fin), 2), "wilson_95": _wilson(k_all, len(rows))}

    print("GENERATED FIGURES:")
    for p in (make_fig9(p1), make_fig10(p3), make_fig11(p4)):
        print(f"  {p} ({p.stat().st_size/1024:.1f} KB)")
    print("PHASE 4.1 FINISHED-ONLY & WILSON 95% CI:", fin_p4)
    print("EXTRA MCNEMAR:")
    for m in extra_mcnemar:
        print(f"  {m['label']:56s} | Δ={m['delta_pp']:+6.2f} | n10={m['n10']} n01={m['n01']} | p_exact={m['p_exact']:.6f}")


if __name__ == "__main__":
    main()
