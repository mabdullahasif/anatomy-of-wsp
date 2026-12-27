# Anatomy of Single-Shot Weight-Space Programming (`anatomy-of-wsp`)

**Full Title:** *Anatomy of Single-Shot Weight-Space Programming: Sparse Zero-Gradient Edits Break Reasoning Loops, While Long-CoT LoRA Recovers Precision*

Reproducible local investigation of **Weight-Space Programming (WSP)** and **`bf16` LoRA** on **`Qwen/Qwen3.5-0.8B`** (`MATH-500`) running 100% locally on an **NVIDIA GeForce RTX 5060 Laptop GPU** (`8,151 MiB` VRAM, Blackwell `sm_120`, CUDA `13.0`).

Foundational reference: Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab (2026), [*"Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights"*](https://rikiyat.github.io/blog/weight-space-programming/) (`7.9% → 48.1%`, `131,072` weights = `0.016%`, `layers.{15,19}.mlp.down_proj`, `0` gradients).

![Experiment Progression](outputs/paper_assets/gif1_experiment_progression.gif)

---

## Headline Results (`Qwen/Qwen3.5-0.8B`, `0-shot`, Zero Leakage)

| Method | Gradients | Weights Changed | `N` | Decode / Max Tok | Overall Acc | Finished-Only | Timeout % | Loop % | `</think>` % |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Blog Base *(ref)* | — | `0%` | `500` | Long-think | `7.9%` | — | — | — | — |
| **Blog WSP *(ref)*** | **No (0)** | `131,072` (`0.016%`) | `500` | Long-think | **`48.1%`** | — | — | — | — |
| Local Base | — | `0%` | `64` | Greedy / `2048` | `3.12%` | — | `100.0%` | `87.5%` | `0.0%` |
| Track A: WSP (`L15/19, α=6`) | **No (0)** | `130,524` (`0.0153%`) | `64` | Greedy / `2048` | `4.69%` | — | `100.0%` | `92.2%` | `0.0%` |
| Track B-v1 (Terse SFT LoRA) | Yes | `18.68M` (`2.14%`) | `500` | Greedy / `4096` | `19.80%` | — | `15.2%` | `15.8%` | `84.8%` |
| Track B-v1 (Terse SFT LoRA) | Yes | `18.68M` (`2.14%`) | `64` | Greedy / `4096` | `25.00%` | — | `17.2%` | `17.2%` | `82.8%` |
| Track B-v2 (`OpenR1` R1 LoRA) | Yes | `18.68M` (`2.14%`) | `64` | Greedy / `4096` | `31.25%` | — | `64.1%` | `68.8%` | `35.9%` |
| Track B-v2 (`OpenR1` R1 LoRA) | Yes | `18.68M` (`2.14%`) | `64` | `t=0.6` / `4096` | `39.06%` | **`24/36` (`66.7%`)** | `43.8%` | `62.5%` | `57.8%` |
| Track B-v2 + `wsp=1.0` | Yes+WSP | LoRA + `130,524` | `64` | `t=0.6` / `4096` | `32.81%` | `20/34` (`58.8%`) | `46.9%` | `60.9%` | `56.2%` |
| Track B-v2 + `wsp=0.6 + rp=1.05` | Yes+WSP | LoRA + `130,524` | `64` | `t=0.6, rp=1.05` / `4k` | `37.50%` | `24/38` (`63.2%`) | `40.6%` | `48.4%` | `64.1%` |
| **Track B-v2 + `rp=1.08` (Best)** | Yes | `18.68M` (`2.14%`) | **`64`** | **`t=0.6, rp=1.08` / `4k`** | **`40.62%`** | `26/41` (`63.4%`) | `35.9%` | `43.8%` | `65.6%` |
| Track B-v2 + `rp=1.08` (`8192`) | Yes | `18.68M` (`2.14%`) | `64` | `t=0.6, rp=1.08` / `8k` | `35.94%` | `22/47` (`46.8%`) | **`26.6%`** | `59.4%` | **`76.6%`** |

### Key Findings
- **Zero-gradient loop control:** Contrasting verbatim loop & pre-`"Wait"`/`"Hmm"`/`"Alternatively"` states against real `</think>` closing states reaches **`AUROC 0.989`** (`d = 3.57`). Editing **`129,024` weights (`0.0151%`, `L15/19/23`, `α=12`, 0 grads)** cuts val repetition loops from **`89.6% → 6.2%`**.
- **Data-length ablation:** Terse `hendrycks_math` proofs cure timeouts (`100% → 15.2%`) but induce premature ~60-token guesses (`25.0%` `N=64` / `19.8%` `N=500`). Verified **DeepSeek-R1 long-CoT (`open-r1/OpenR1-Math-220k`)** lifts accuracy to **`40.62%`** (`66.7%` on finished problems at `t=0.6`).
- **8 GB GPU systems contribution:** Exact gradient-checkpointed token-chunked `lm_head` cross-entropy reduces `248,320`-vocab peak VRAM at `seq_len=2304` from **`7,793 MiB` (WDDM paging) → `2,758 MiB` alloc / `3,110 MiB` resv** (`bs=1`) and **`3,693 MiB`** (`bs=2`).

---

## Repository Structure

```text
├── data/                                    # Included (SHA-256 disjoint from MATH-500!)
│   ├── openr1_longcot_train.jsonl           # 1,800 verified DeepSeek-R1 <think> traces (8.83 MB)
│   └── openr1_longcot_val.jsonl             # 64 verified validation traces (0.32 MB)
├── src/
│   ├── model_utils.py                       # Qwen3.5 loader, hybrid layer inspector, patch diff I/O
│   ├── math_eval.py                         # MATH-500 + disjoint pool, SymPy grader, loop detector
│   ├── wsp_loop_patch.py                    # Track A baseline discovery & sparse patching
│   ├── wsp_causal_discover.py               # Causal loop/Wait vs. </think> discovery (AUROC 0.989)
│   ├── wsp_causal_search.py                 # 24-patch logit-margin screening
│   ├── wsp_dlm_search.py                    # d_lm_close steering & decoding sanity checks
│   ├── wsp_alpha_sweep.py                   # Rank-1 over-subtraction alpha sweep (alpha=4..12)
│   ├── wsp_vwait_sweep.py                   # Focused v_wait_mlp sweep (alpha=6..24, 2L/3L)
│   ├── train_lora_bf16.py                   # Track B-v1 hybrid WSP + bf16 LoRA trainer
│   ├── prepare_openr1.py                    # Streaming OpenR1-Math-220k verifier & zero-leakage filter
│   ├── train_longcot_lora.py                # Track B-v2 Long-CoT LoRA + exact chunked lm_head CE
│   ├── eval_matched_subset.py               # Matched stratified N=64 MATH-500 evaluator
│   ├── eval_longcot_unlock.py               # WSP / repetition_penalty / 8192-token unlock evals
│   ├── generate_paper_assets.py             # Generates 300-DPI fig1–fig5 & gif1–gif3
│   ├── generate_static_gifs.py              # Generates static 300-DPI fig6–fig8
│   └── build_final_dashboard.py             # Builds dark-mode 2x2 comparison dashboard
├── tests/
│   └── test_grader.py                       # Unit tests for \boxed{}, SymPy, loops, zero-leakage
├── outputs/
│   ├── wsp_patch.safetensors                # Winning Track A zero-gradient patch (130,524 nonzero weights)
│   ├── track_b_lora_adapter/                # Track B-v1 LoRA adapter weights & config
│   ├── track_b_longcot/lora_adapter/        # Track B-v2 LoRA adapter weights & config
│   ├── *.json / *.jsonl                     # Full verified logs & summaries for every experiment
│   └── paper_assets/                        # fig1–fig8 (300 DPI PNG), gif1–gif3, summary & prompt
├── run_experiment.py                        # End-to-end CLI orchestrator
├── setup_env.ps1                            # Windows CUDA venv setup script
└── requirements.txt
```

> **Note on datasets & checkpoints:** The full filtered `OpenR1-Math-220k` dataset (`data/openr1_longcot_train.jsonl`, `data/openr1_longcot_val.jsonl`), Track A patch (`outputs/wsp_patch.safetensors`), both LoRA adapters, all per-problem JSONL logs, and all publication figures/GIFs are **committed and visible directly in this repo**. Only `.venv/` and the oversized `1.63 GB` merged model shards (`outputs/*/merged/model.safetensors`) are excluded via `.gitignore`. External benchmarks (`HuggingFaceH4/MATH-500`, `EleutherAI/hendrycks_math`) are downloaded automatically by `src/math_eval.py`.

---

## Reproducing Key Steps

```powershell
# 1. Environment (Windows, RTX 5060 Blackwell sm_120)
.\setup_env.ps1

# 2. Unit tests (grader, loop detector, zero-leakage assertion)
.\.venv\Scripts\python.exe tests\test_grader.py

# 3. Track A zero-gradient causal discovery & WSP sweep
.\.venv\Scripts\python.exe src\wsp_causal_discover.py
.\.venv\Scripts\python.exe src\wsp_vwait_sweep.py

# 4. Track B-v2 OpenR1 Long-CoT bf16 LoRA (exact chunked CE, <3.7 GB VRAM)
.\.venv\Scripts\python.exe src\prepare_openr1.py   # optional; data/*.jsonl already included
.\.venv\Scripts\python.exe src\train_longcot_lora.py --epochs 1 --batch-size 2 --grad-accum 8

# 5. Regenerate all paper figures & GIFs
.\.venv\Scripts\python.exe src\generate_paper_assets.py
.\.venv\Scripts\python.exe src\generate_static_gifs.py
```

## Paper Assets Gallery

- **Static Figures (300 DPI):** `fig1` Accuracy vs. Blog · `fig2` Timeout/Loop/`</think>` & Finished-Only · `fig3` 24-Layer Forensics & α-Sweep · `fig4` Val Loss & Chunked-CE VRAM · `fig5` Difficulty Levels 1–5 · `fig6` Step-by-Step Progression · `fig7` Hybrid Layer Scan · `fig8` Zero-Grad Loop Collapse
- **GIFs:** `gif1_experiment_progression.gif` · `gif2_loop_vs_closure_layers.gif` · `gif3_wsp_alpha_control.gif`
- **Docs:** [paper_results_summary.md](outputs/paper_assets/paper_results_summary.md) · [master_paper_prompt.txt](outputs/paper_assets/master_paper_prompt.txt)
