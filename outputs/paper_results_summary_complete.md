# Complete Verified Results Summary — `Qwen/Qwen3.5-0.8B` (Phases 0–4.4)

*Zero fabricated, interpolated, or estimated metrics. Every number comes directly from JSON/JSONL logs in `E:\wsp-rtx5060\outputs\`.*

---

## 1. Table 8 — Complete Cross-Domain Retention & Generalization Suite (`N=100` each, `enable_thinking=False`, 512 max tok)
*(Source: `outputs/phase3_cross_domain.json`, 28 verified runs)*

| Benchmark | Domain | Local Base (`±SE`, t/o, loop) | Track A WSP `0.0153%` (`±SE`, t/o, loop) | TB-v1 Terse (`±SE`, t/o, loop) | TB-v2 Long-CoT (`±SE`, t/o, loop) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `GSM8K` | Grade-school arithmetic | `52.0%` (`±5.00`, `18%`, `2%`) | `48.0%` (`±5.00`, `27%`, `3%`) | `26.0%` (`±4.39`, `50%`, `39%`) | **`53.0%`** (`±4.99`, `2%`, `2%`) |
| `ARC-Challenge` | Science reasoning | `60.0%` (`±4.90`, `13%`, `0%`) | `60.0%` (`±4.90`, `14%`, `1%`) | **`64.0%`** (`±4.80`, `0%`, `0%`) | `61.0%` (`±4.88`, `1%`, `2%`) |
| `MMLU` | General knowledge | `47.0%` (`±4.99`, `24%`, `1%`) | `45.0%` (`±4.97`, `22%`, `1%`) | **`58.0%`** (`±4.94`, `0%`, `0%`) | `48.0%` (`±5.00`, `2%`, `1%`) |
| `GPQA` (gated) | Graduate STEM QA | `[GATED: no HF_TOKEN]` | `[GATED: no HF_TOKEN]` | `[GATED: no HF_TOKEN]` | `[GATED: no HF_TOKEN]` |
| `MMLU-Pro (STEM)` | College/grad STEM QA (10-way) | `18.0%` (`±3.84`, `79%`, `2%`) | `17.0%` (`±3.76`, `82%`, `2%`) | **`33.0%`** (`±4.70`, `1%`, `1%`) | `25.0%` (`±4.33`, `46%`, `5%`) |
| `HumanEval` | Python code synthesis | `40.0%` (`±4.90`, `6%`, `3%`) | **`46.0%`** (`±4.98`, `5%`, `4%`) | `32.0%` (`±4.66`, `8%`, `3%`) | `41.0%` (`±4.92`, `1%`, `0%`) |
| `MBPP` (sanitized) | Basic Python programming | `34.0%` (`±4.74`, `8%`, `6%`) | **`35.0%`** (`±4.77`, `4%`, `2%`) | `30.0%` (`±4.58`, `4%`, `2%`) | `28.0%` (`±4.49`, `2%`, `0%`) |
| `IFEval` | Instruction following | **`52.0%`** (`±5.00`, `34%`, `31%`) | `51.0%` (`±5.00`, `28%`, `26%`) | `38.0%` (`±4.85`, `37%`, `47%`) | `42.0%` (`±4.94`, `27%`, `24%`) |

Mean tokens (`Local Base / Track A / TB-v1 / TB-v2`):
- `GSM8K`: `377.1 / 395.4 / 315.1 / 277.2`
- `ARC-C`: `293.6 / 276.9 / 10.8 / 122.8`
- `MMLU`: `304.5 / 274.3 / 12.0 / 128.0`
- `MMLU-Pro STEM`: `478.3 / 481.0 / 22.2 / 380.3`
- `HumanEval`: `203.3 / 197.3 / 134.5 / 186.5`
- `MBPP`: `199.7 / 169.2 / 65.3 / 149.0`
- `IFEval`: `287.7 / 276.3 / 269.2 / 276.4`

---

## 2. Phase 4 Extensions (All Implemented & Executed)

### Phase 4.1 — Post-LoRA Basis Re-Alignment (`outputs/phase4_extensions/phase4_1_post_lora_reextract.json`)
- LoRA subspace rotation `cos(v_wait_base, v_wait_post_LoRA)`: `L15: 0.4836 (61.1°)` · `L19: 0.6355 (50.5°)` · `L22: 0.7022 (45.4°)` · `L23: 0.8922 (26.8°)`.
- `TB-v2 + post_vwait α=4.0` (`131,072` params = `0.0154%`, NO `rep_pen`): **`40.62%`** (`26/64`, CI `29.46–52.85%`), fin `26/47 (55.3%)`, **`26.56%` t/o**, `53.12%` loop, **`73.44%` `</think>`**, `2,476.2` mean tok.

### Phase 4.2 — 3-Round Closed-Loop Iterative Zero-Grad WSP (`outputs/phase4_extensions/phase4_2_iterative_wsp.json`)
- `R0 Base (val_probe)`: `0.0%` acc, `0.0%` `</think>`, `75.0%` loop, `rep=11.5`.
- `R1 Accepted (L15/19/23, k=42, α=10)`: `0.0%` acc, `0.0%` `</think>`, **`18.75%` loop**, **`rep=1.0`**.
  - Residual separability after R1: **`L15: d=7.668, AUROC=1.000`** · `L19: d=3.473, AUROC=0.990` · `L23: d=1.571, AUROC=0.888`.
- `R2 Accepted (α=6)`: `0.0%` acc, `6.25%` `</think>`, `93.75%` loop, `rep=636.19` — **unconstrained norm blow-up: `||ΔW||_F = 25.586` (`14.6×` single-shot `1.756`!)**.
- `R3 (α=2/4/6)`: `0.0%` loop / `rep=1.0`, `0.0%` `</think>` (stopped).
- Final `MATH-500 strat64` (`2048` greedy, `128,922` params = `0.01511%`): **`0.00%`** (`0/64`, CI `0.0–5.66%`), `100.0%` t/o, `95.31%` loop, `3.12%` `</think>`, `rep=707.11`.

### Phase 4.3 — Lightweight 8 GB GRPO (`outputs/phase4_extensions/phase4_3_grpo_results.json`)
- Config: `TB-v2 merged` + LoRA `r=16, α=32` (`9,338,880` trainable), `16` informative updates (`19` prompts, `G=4`, `max_rollout=1536`, `lr=2e-5`, `kl_beta=0.04`), reward `1.0*correct + 0.15*close - 0.50*timeout - 0.35*loop`.
- **Peak VRAM: `2,658.1 MiB`** · Train wall: `2,443.0 s` (`40.7 min`) · KL drift: `0.000–0.00156`.
- **`MATH-500 strat64` (`4096` tok, `t=0.6`, NO `rep_pen`, NO WSP):**
  - Overall: **`40.62%`** (`26/64`, Wilson 95% CI `29.46–52.85%`)
  - Finished-only: **`26/44` (`59.09%`)**
  - Timeout: **`31.25%`** (`−12.50 pp` vs unpatched `TB-v2`) · Loop: **`51.56%`** (`−10.94 pp`) · `</think>`: **`71.88%`** (`+14.07 pp`) · Mean tok: `2,553.7`
  - Levels: `L1: 66.67% (4/6, 0 t/o)` · `L2: 75.00% (9/12)` · **`L3: 69.23% (9/13, new high!)`** · `L4: 12.50% (2/16)` · `L5: 11.76% (2/17)`.

### Phase 4.4 — Windows Fallback Kernel Benchmark (`outputs/phase4_extensions/kernel_benchmark_windows_pytorch_fallback.json`)
- `load`: `12.62 s`, `1,627.0 MiB`
- `decode (bs=16, p=128, g=128)`: `43.276 s` (`2,048` tok), **`47.3 tok/s`**, peak `2,257.8 MiB`
- `train (LoRA r=32, bs=2, L=2304, chunk=512)`: **`9.416 s/step`**, **`489.4 tok/s`**, peak `3,468.6 MiB`
- Native Linux Triton comparison: script ready at `scripts/run_phase4_4_linux_triton_bench.py` (only `docker-desktop` present in WSL).

---

## 3. Updated Exact Paired McNemar's Tests (`strat64`, `outputs/phase2_math500_full_stats.json`)
- `Local Base vs Track A Iterative WSP`: `Δ=−3.12 pp`, `n10=2, n01=0`, `χ²_cc=0.500`, `p_exact=0.5000`
- `Track A Single-Shot vs Iterative WSP`: `Δ=−4.69 pp`, `n10=3, n01=0`, `χ²_cc=1.333`, `p_exact=0.2500`
- **`Local Base vs TB-v2 GRPO (16 st)`**: **`Δ=+37.50 pp`**, `n10=0, n01=24`, `χ²_cc=22.042`, **`p_exact<1e-6`**
- **`TB-v1 Terse vs TB-v2 GRPO (16 st)`**: **`Δ=+15.62 pp`**, `n10=4, n01=14`, `χ²_cc=4.500`, **`p_exact=0.0309`**
- `TB-v2 Unpatched vs TB-v2 GRPO (16 st)`: `Δ=+1.56 pp`, `n10=7, n01=8`, `χ²_cc=0.000`, `p_exact=1.0000`
- `TB-v2 + rp=1.08 vs TB-v2 GRPO (16 st)`: `Δ=0.00 pp`, `n10=7, n01=7`, `χ²_cc=0.000`, `p_exact=1.0000`
- `TB-v2 + post_vwait α=4 vs TB-v2 GRPO (16 st)`: `Δ=0.00 pp`, `n10=6, n01=6`, `χ²_cc=0.000`, `p_exact=1.0000`

---

## 4. Updated 300-DPI Figures (`outputs/paper_assets/`)
- `fig9_phase1_specificity_controls.png` (Phase 1 negative controls)
- `fig10_phase3_cross_domain.png` (**Updated: all 7 benchmarks, 28 runs!**)
- `fig11_phase4_basis_realignment.png` (Phase 4.1 basis rotation & re-aligned WSP)
- `fig12_phase4_future_work.png` (**New: Phase 4.2 norm blow-up + 3 routes to 40.62% incl. GRPO!**)
