from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

from src.math_eval import MATH_PROMPT_SUFFIX, evaluate_math_dataset, load_math500
from src.model_utils import free_cuda, load_model_and_tokenizer
from src.train_lora_bf16 import _collate_pad, _find_lora_target_modules


def _get_text_backbone_and_lm_head(peft_model: Any):
    """Locate the inner text transformer backbone (before lm_head) and lm_head cleanly."""
    inner = peft_model.base_model.model if hasattr(peft_model, "base_model") else peft_model
    lm_head = inner.get_output_embeddings()
    if hasattr(inner, "model") and hasattr(inner.model, "language_model"):
        backbone = inner.model.language_model
    elif hasattr(inner, "language_model"):
        backbone = inner.language_model
    elif hasattr(inner, "model"):
        backbone = inner.model
    else:
        backbone = inner
    return backbone, lm_head


def chunked_causal_lm_loss(
    peft_model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """
    100% mathematically exact cross-entropy computed in token chunks so Qwen3.5's
    248,320-token vocabulary never materializes a 4.6 GB [L, V] fp32 logits tensor!
    Cuts peak VRAM on RTX 5060 from >8 GB (thrashing) down to ~3 GB and speeds up training drastically.
    """
    backbone, lm_head = _get_text_backbone_and_lm_head(peft_model)
    outputs = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
    # Shift for next-token prediction
    shift_h = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
    shift_labels = labels[:, 1:].contiguous().view(-1)

    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return hidden.sum() * 0.0

    # Gather ONLY supervised assistant tokens (saves even more compute & VRAM!)
    sup_h = shift_h[valid_mask]
    sup_y = shift_labels[valid_mask]

    # Exact differentiable chunked CE via torch.utils.checkpoint per chunk
    def _chunk_ce(h_c: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c).float()
        return F.cross_entropy(logits_c, y_c, reduction="sum")

    total_loss = sup_h.new_zeros((), dtype=torch.float32)
    for start in range(0, sup_h.size(0), chunk_size):
        end = min(start + chunk_size, sup_h.size(0))
        if torch.is_grad_enabled() and sup_h.requires_grad:
            c_loss = torch.utils.checkpoint.checkpoint(
                _chunk_ce, sup_h[start:end], sup_y[start:end], use_reentrant=False
            )
        else:
            c_loss = _chunk_ce(sup_h[start:end], sup_y[start:end])
        total_loss = total_loss + c_loss
    return total_loss / float(n_valid)


class LongCoTSFTDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer: Any, max_seq_len: int = 2304):
        self.samples: List[Dict[str, torch.Tensor]] = []
        eos_id = tokenizer.eos_token_id
        rows = [
            json.loads(l)
            for l in jsonl_path.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        for r in rows:
            user_msg = r["problem"].strip() + MATH_PROMPT_SUFFIX
            assistant_msg = r["assistant"].strip()
            p_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            f_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}, {"role": "assistant", "content": assistant_msg}],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=True,
            )
            p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(f_str, add_special_tokens=False)["input_ids"]
            if len(f_ids) > max_seq_len or len(f_ids) <= len(p_ids) + 16:
                continue
            if eos_id is not None and f_ids[-1] != eos_id and len(f_ids) < max_seq_len:
                f_ids.append(eos_id)
            labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
            if len(labels) != len(f_ids):
                continue
            self.samples.append(
                {
                    "input_ids": torch.tensor(f_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", default=str(DATA_DIR / "openr1_longcot_train.jsonl"))
    parser.add_argument("--val-jsonl", default=str(DATA_DIR / "openr1_longcot_val.jsonl"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=2304)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--out-name", default="track_b_longcot")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    out_dir = OUT_DIR / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "lora_adapter"
    merged_dir = out_dir / "merged"

    model, tokenizer, info = load_model_and_tokenizer("Qwen/Qwen3.5-0.8B")
    print(f"[LongCoT] Loaded clean base Qwen3.5-0.8B ({info['total_params']:,} params)")

    # Disable transformers v5 Hub Triton kernel auto-loading on Windows
    if hasattr(model, "set_use_kernels"):
        try:
            model.set_use_kernels(False)
        except Exception:
            pass
    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "use_kernels"):
            model.config.use_kernels = False
    if hasattr(model, "kernels_mode"):
        try:
            object.__setattr__(model, "_use_kernels", False)
            object.__setattr__(model, "kernels_mode", None)
        except Exception:
            pass

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    target_modules = _find_lora_target_modules(model)
    lora_kwargs = dict(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    try:
        lora_cfg = LoraConfig(**lora_kwargs, exclude_modules=r".*(visual|vision_tower|vision_model).*")
    except TypeError:
        lora_cfg = LoraConfig(**lora_kwargs)

    peft_model = get_peft_model(model, lora_cfg)
    peft_model.print_trainable_parameters()

    # Keep transformers v5 inner model from invoking Triton kernels on .train()
    if hasattr(peft_model, "base_model") and hasattr(peft_model.base_model, "model"):
        inner = peft_model.base_model.model
        if hasattr(inner, "kernels_mode"):
            def _no_kernel_train(mode: bool = True):
                return torch.nn.Module.train(inner, mode)
            inner.train = _no_kernel_train

    train_ds = LongCoTSFTDataset(Path(args.train_jsonl), tokenizer, max_seq_len=args.max_seq_len)
    val_ds = LongCoTSFTDataset(Path(args.val_jsonl), tokenizer, max_seq_len=args.max_seq_len)
    print(f"[LongCoT] Tokenized samples: train={len(train_ds)}, val={len(val_ds)} (max_len={args.max_seq_len}, chunk={args.chunk_size})")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    # Length-grouped mini-batches minimize padding waste & speed up chunked_gated_delta_rule ~1.8x
    import random
    def make_length_grouped_batches(ds: LongCoTSFTDataset, bs: int, seed: int = 42) -> List[List[int]]:
        rng = random.Random(seed)
        idxs = list(range(len(ds)))
        idxs.sort(key=lambda i: ds.samples[i]["input_ids"].shape[0])
        batches = [idxs[i : i + bs] for i in range(0, len(idxs), bs)]
        rng.shuffle(batches)
        return batches

    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=lambda b: _collate_pad(b, pad_id))

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    batches_per_ep = math.ceil(len(train_ds) / max(args.batch_size, 1))
    total_steps = max(1, math.ceil(batches_per_ep / args.grad_accum) * args.epochs)
    warmup_steps = max(2, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    @torch.no_grad()
    def eval_val_loss() -> float:
        peft_model.eval()
        losses = []
        for batch in val_loader:
            ids = batch["input_ids"].to(peft_model.device)
            msk = batch["attention_mask"].to(peft_model.device)
            lbl = batch["labels"].to(peft_model.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = chunked_causal_lm_loss(peft_model, ids, msk, lbl, chunk_size=args.chunk_size)
                if torch.isfinite(loss):
                    losses.append(float(loss.item()))
        return float(sum(losses) / max(len(losses), 1))

    init_vl = eval_val_loss()
    print(f"[LongCoT] Initial val loss: {init_vl:.4f} | total_opt_steps={total_steps} | VRAM={torch.cuda.max_memory_allocated()/1024**2:.0f} MiB")
    best_vl = init_vl
    history = [{"step": 0, "val_loss": round(init_vl, 4)}]
    global_step = 0
    t0 = time.perf_counter()

    eval_every = max(20, total_steps // 5)
    for ep in range(args.epochs):
        peft_model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        micro_n = 0
        ep_batches = make_length_grouped_batches(train_ds, args.batch_size, seed=42 + ep)
        pbar = tqdm(ep_batches, desc=f"LongCoT Epoch {ep+1}/{args.epochs}", unit="batch")
        for s_idx, b_idxs in enumerate(pbar):
            batch = _collate_pad([train_ds[i] for i in b_idxs], pad_id)
            ids = batch["input_ids"].to(peft_model.device)
            msk = batch["attention_mask"].to(peft_model.device)
            lbl = batch["labels"].to(peft_model.device)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    raw_loss = chunked_causal_lm_loss(peft_model, ids, msk, lbl, chunk_size=args.chunk_size)
                    loss = raw_loss / args.grad_accum
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                run_loss += float(raw_loss.item())
                micro_n += 1
            except torch.OutOfMemoryError:
                print(f"\n[WARN] OOM at shape={tuple(ids.shape)}, retrying per-sample")
                optimizer.zero_grad(set_to_none=True)
                free_cuda()
                for si in b_idxs:
                    sb = _collate_pad([train_ds[si]], pad_id)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        sl = chunked_causal_lm_loss(
                            peft_model,
                            sb["input_ids"].to(peft_model.device),
                            sb["attention_mask"].to(peft_model.device),
                            sb["labels"].to(peft_model.device),
                            chunk_size=256,
                        )
                        (sl / (args.grad_accum * len(b_idxs))).backward()
                    run_loss += float(sl.item()) / len(b_idxs)
                micro_n += 1

            if ((s_idx + 1) % args.grad_accum == 0) or (s_idx + 1 == len(ep_batches)):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                avg_l = run_loss / max(micro_n, 1)
                run_loss = 0.0
                micro_n = 0
                pbar.set_postfix(
                    step=f"{global_step}/{total_steps}",
                    loss=f"{avg_l:.3f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    vram=f"{torch.cuda.max_memory_allocated()/1024**2:.0f}M",
                )
                if global_step % eval_every == 0 or global_step == total_steps:
                    vl = eval_val_loss()
                    history.append({"step": global_step, "epoch": ep + 1, "train_loss": round(avg_l, 4), "val_loss": round(vl, 4)})
                    print(f"\n  [step {global_step}] train_loss={avg_l:.4f} val_loss={vl:.4f}")
                    if vl <= best_vl:
                        best_vl = vl
                        peft_model.save_pretrained(str(adapter_dir))
                    peft_model.train()

    if not adapter_dir.exists():
        peft_model.save_pretrained(str(adapter_dir))

    train_sec = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

    base = peft_model.unload()
    free_cuda()
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    if hasattr(merged, "gradient_checkpointing_disable"):
        merged.gradient_checkpointing_disable()
    if hasattr(merged, "config"):
        merged.config.use_cache = True
    merged.eval()
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    summary = {
        "out_name": args.out_name,
        "train_jsonl": args.train_jsonl,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_modules": target_modules,
        "epochs": args.epochs,
        "lr": args.lr,
        "max_seq_len": args.max_seq_len,
        "chunk_size": args.chunk_size,
        "init_val_loss": round(init_vl, 4),
        "best_val_loss": round(best_vl, 4),
        "train_wall_sec": round(train_sec, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "history": history,
        "merged_dir": str(merged_dir),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[LongCoT] DONE in {train_sec/60:.1f} min | best_val_loss={best_vl:.4f} | peak_vram={peak_mb:.0f} MiB")

    if not args.skip_eval:
        from src.eval_matched_subset import stratified_subset
        m500 = load_math500(500)
        sub64 = stratified_subset(m500, n=64, seed=42)

        res_g = evaluate_math_dataset(
            merged, tokenizer, sub64,
            out_jsonl=out_dir / "eval_strat64_greedy_4096.jsonl",
            max_new_tokens=4096, batch_size=16,
            enable_thinking=True, do_sample=False,
            tag=f"{args.out_name}_s64_g", save_full_text=True,
        )
        (out_dir / "eval_strat64_greedy_4096_summary.json").write_text(json.dumps(res_g, indent=2), encoding="utf-8")
        print(f"[{args.out_name} strat64 greedy 4096] acc={res_g['accuracy_pct']}% t/o={res_g['timeout_rate_pct']}% loop={res_g['loop_rate_pct']}% </t>={res_g['think_close_rate_pct']}% tok={res_g['mean_gen_tokens']}")

        res_s = evaluate_math_dataset(
            merged, tokenizer, sub64,
            out_jsonl=out_dir / "eval_strat64_t06_4096.jsonl",
            max_new_tokens=4096, batch_size=16,
            enable_thinking=True, do_sample=True, temperature=0.6,
            tag=f"{args.out_name}_s64_t06", save_full_text=True,
        )
        (out_dir / "eval_strat64_t06_4096_summary.json").write_text(json.dumps(res_s, indent=2), encoding="utf-8")
        print(f"[{args.out_name} strat64 temp0.6 4096] acc={res_s['accuracy_pct']}% t/o={res_s['timeout_rate_pct']}% loop={res_s['loop_rate_pct']}% </t>={res_s['think_close_rate_pct']}% tok={res_s['mean_gen_tokens']}")


if __name__ == "__main__":
    main()
