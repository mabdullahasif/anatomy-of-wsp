# Final Verified Results Summary — `Qwen/Qwen3.5-0.8B` WSP & Long-CoT LoRA (Phases 1–4.1)

*Generated directly from verified JSON/JSONL logs in `E:\wsp-rtx5060\outputs\`. Zero fabricated, interpolated, or estimated values.*

---

## 1. Phase 1 — Track A Specificity Negative Controls (`outputs/phase1_random_controls.json`)

Matched to exact `wsp_patch.safetensors` budget (`layers.{15,19}.mlp.down_proj`, `k=64` cols/layer, `130,524` params, `||ΔW||_F = 1.755832`). Evaluated on disjoint `val_tune` probe (`N=16`, `1536` max tok, greedy, `enable_thinking=True`).

| Condition | Seeds | Params (`nz`) | `||ΔW||_F` | Acc % | Timeout % | Loop % | `</think>` % | Boxed % | Mean Max 10-gram Repeat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **True `v_wait_mlp` WSP (`α=6`)** | 1 | `130,524` | `1.7558` | **`6.25%`** | **`93.75%`** | **`75.00%`** | **`6.25%`** | **`6.25%`** | — |
| Random-Direction (`cos=0.0` vs. `v_wait`) | 3 (`42–44`) | `129,339` avg | `1.7558` | `0.00 ± 0.00%` | `100.00 ± 0.00%` | `85.42 ± 3.61%` | `0.00 ± 0.00%` | `0.00 ± 0.00%` | **`19.50 ± 1.52`** |
| Random-Column (true `v_wait`, random `k=64`) | 3 (`42–44`) | `129,206` avg | `1.7559` | `0.00 ± 0.00%` | `100.00 ± 0.00%` | `89.58 ± 9.55%` | `0.00 ± 0.00%` | `0.00 ± 0.00%` | **`11.67 ± 1.84`** |

**Key Finding:** Replacing `v_wait_mlp` with an orthogonal random direction produced `0%` closure/accuracy across all 3 seeds (`19.50` max n-gram repeat). Applying the **true** `v_wait_mlp` direction to random columns lowered repetition severity by **`−40.2%`** (`19.50 → 11.67`), proving **direction specificity** — while activation-weighted top-`k=64` column selection was necessary to cross the `</think>` closure threshold.

---

## 2. Phase 2 — Exact Paired McNemar's Tests & Full `MATH-500` Status (`outputs/phase2_math500_full_stats.json`)

- **Completed full `N=500` (`4096` tok):** Track B-v1 Terse SFT = **`19.80%`** (`99/500`, `±1.8%` SE, `15.2%` t/o, `84.8%` `</think>`).
- **Pending full `N=500` runs (`[PENDING]`):** `TB-v2 + rp=1.08` (`3` seeds) and `TB-v2 t=0.6` (`N=500`) — resumable scripts ready in `scripts/run_phase2_math500_full.py` (`--mode t06-full` / `--mode rp108-full`).

### Verified Paired Exact McNemar's Tests (`strat64`, `N=64`)
| Comparison (`A` vs. `B`) | `Acc_A` | `Acc_B` | `Δ (B−A)` | `n₁₀ / n₀₁` | `χ²_cc` | `p_exact` | Sig (`α=0.05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Local Base vs. Track A WSP | `3.12%` | `4.69%` | `+1.56 pp` | `2 / 3` | `0.000` | `1.000000` | No |
| **Local Base vs. TB-v1 Terse** | `3.12%` | `25.00%` | **`+21.88 pp`** | `0 / 14` | `12.071` | **`0.000122`** | **Yes (`***`)** |
| **Local Base vs. TB-v2 + `rp=1.08` (4k)** | `3.12%` | `40.62%` | **`+37.50 pp`** | `0 / 24` | `22.042` | **`< 0.000001`** | **Yes (`***`)** |
| **Local Base vs. TB-v2 + `post_vwait α=4.0`** | `3.12%` | `40.62%` | **`+37.50 pp`** | `0 / 24` | `22.042` | **`< 0.000001`** | **Yes (`***`)** |
| **Track A WSP vs. TB-v2 + `rp=1.08` (4k)** | `4.69%` | `40.62%` | **`+35.94 pp`** | `0 / 23` | `21.044` | **`< 0.000001`** | **Yes (`***`)** |
| **TB-v1 Terse vs. TB-v2 `t=0.6` (4k)** | `25.00%` | `39.06%` | **`+14.06 pp`** | `3 / 12` | `4.267` | **`0.035156`** | **Yes (`*`)** |
| **TB-v1 Terse vs. TB-v2 + `rp=1.08` (4k)** | `25.00%` | `40.62%` | **`+15.62 pp`** | `2 / 12` | `5.786` | **`0.012939`** | **Yes (`*`)** |
| **TB-v1 Terse vs. TB-v2 + `post_vwait α=4.0`** | `25.00%` | `40.62%` | **`+15.62 pp`** | `2 / 12` | `5.786` | **`0.012939`** | **Yes (`*`)** |
| TB-v2 `t=0.6` vs. TB-v2 + `rp=1.08` (4k) | `39.06%` | `40.62%` | `+1.56 pp` | `5 / 6` | `0.000` | `1.000000` | No |
| TB-v2 `t=0.6` vs. TB-v2 + stale `wsp=1.0` | `39.06%` | `32.81%` | `−6.25 pp` | `8 / 4` | `0.750` | `0.387695` | No |
| Stale `wsp=1.0` vs. Re-aligned `post_vwait α=4.0` | `32.81%` | `40.62%` | `+7.81 pp` | `3 / 8` | `1.455` | `0.226562` | No |
| Stale `wsp=1.0` vs. Re-aligned `post_vwait α=6.0` | `32.81%` | `40.62%` | `+7.81 pp` | `5 / 10` | `1.067` | `0.301758` | No |
| TB-v2 + `rp=1.08` (4k) vs. `post_vwait α=4.0` | `40.62%` | `40.62%` | `0.00 pp` | `6 / 6` | `0.000` | `1.000000` | No |
| TB-v2 + `rp=1.08` (4k) vs. (8k) | `40.62%` | `35.94%` | `−4.69 pp` | `9 / 6` | `0.267` | `0.607239` | No |

---

## 3. Phase 3 — Cross-Domain Retention (`outputs/phase3_cross_domain.json`, `N=100` each, `enable_thinking=False`, `512` tok)

| Model | `GSM8K` (`±SE`, t/o, loop) | `ARC-Challenge` (`±SE`, t/o, loop) | `MMLU` (`±SE`, t/o, loop) | Mean Tok (`G/A/M`) |
| :--- | :---: | :---: | :---: | :---: |
| `local_base` | `52.0%` (`±5.0`, `18%`, `2%`) | `60.0%` (`±4.9`, `13%`, `0%`) | `47.0%` (`±5.0`, `24%`, `1%`) | `377 / 294 / 305` |
| `track_a_wsp` (`0.0153%`, 0-grad) | `48.0%` (`±5.0`, `27%`, `3%`) | `60.0%` (`±4.9`, `14%`, `1%`) | `45.0%` (`±5.0`, `22%`, `1%`) | `395 / 277 / 274` |
| `tb_v1_terse` | **`26.0%`** (`±4.4`, **`50%`, `39%`**) | **`64.0%`** (`±4.8`, `0%`, `0%`) | **`58.0%`** (`±4.9`, `0%`, `0%`) | `315 / 10.8 / 12.0` |
| **`tb_v2_longcot` (`OpenR1`)** | **`53.0%`** (`±5.0`, **`2%`, `2%`**) | **`61.0%`** (`±4.9`, **`1%`, `2%`**) | **`48.0%`** (`±5.0`, **`2%`, `1%`**) | `277 / 123 / 128` |

*Unrun Phase 3 benchmarks (`[PENDING]`):* `GPQA` (gated), `HumanEval`, `MBPP`, `IFEval`.

---

## 4. Phase 4.1 — Post-LoRA Basis Re-Alignment (`outputs/phase4_extensions/phase4_1_post_lora_reextract.json`)

- **Measured LoRA Subspace Rotation:** `cos(v_wait_base, v_wait_post_LoRA)`:
  - `L15`: **`0.4836`** (`61.1°` rotation!) · `L19`: **`0.6355`** (`50.5°`) · `L22`: **`0.7022`** (`45.4°`) · `L23`: **`0.8922`** (`26.8°`)
- **Post-LoRA linear separability:** `L15 mlp_AUROC = 0.988` (`d=3.047`), `L16 mlp_AUROC = 0.987` (`d=3.135`), `L19 mlp_AUROC = 0.978` (`d=3.279`).
- **Evaluation on `strat64` (`4096` tok, `t=0.6`, NO `rep_pen`, `131,072` params = `0.0154%`):**

| Variant | Acc % (Wilson 95% CI) | Fin-Only Acc | Timeout % | Loop % | `</think>` % | Boxed % | Mean Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unpatched `TB-v2` | `39.06%` | `24/36` (`66.7%`) | `43.75%` | `62.50%` | `57.81%` | — | `2,765` |
| + Stale pre-LoRA `wsp_patch` (`α=6`) | `32.81%` | `20/34` (`58.8%`) | `46.88%` | `60.94%` | `56.25%` | `56.25%` | `2,830` |
| `TB-v2` + `rp=1.08` *(logits penalty)* | `40.62%` | `26/41` (`63.4%`) | `35.94%` | **`43.75%`** | `65.62%` | `67.19%` | `2,704` |
| + **`v_wait^(post)` (`α=2.0`, NO `rp`)** | `39.06%` (`28.1–51.3`) | `25/42` (`59.5%`) | `34.38%` | `53.12%` | `67.19%` | `67.19%` | `2,553` |
| + **`v_wait^(post)` (`α=4.0`, NO `rp`)** | **`40.62%`** (`29.5–52.9`) | `26/47` (`55.3%`) | **`26.56%`** | `53.12%` | **`73.44%`** | **`73.44%`** | **`2,476`** |
| + **`v_wait^(post)` (`α=6.0`, NO `rp`)** | **`40.62%`** (`29.5–52.9`) | `25/43` (`58.1%`) | `32.81%` | **`48.44%`** | `68.75%` | `68.75%` | — |

---

## 5. Remaining `[PENDING]` Items (Optional Future Compute)
- Full `N=500` `TB-v2` (`t=0.6` and 3-seed `rp=1.08` / `post_vwait α=4.0`)
- Cross-domain: `GPQA`, `HumanEval`, `MBPP`, `IFEval`
- Phase 4.2: Multi-round iterative zero-gradient WSP controller
- Phase 4.3: Lightweight GRPO on `TB-v2` with chunked CE
- Phase 4.4: Native Linux Triton `flash-linear-attention` / `causal_conv1d` benchmark

## 6. Generated 300-DPI Figures (`outputs/paper_assets/`)
`fig1`–`fig8` + **`fig9_phase1_specificity_controls.png`**, **`fig10_phase3_cross_domain.png`**, **`fig11_phase4_basis_realignment.png`**.
