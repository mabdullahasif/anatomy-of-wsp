from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .math_eval import MATH_PROMPT_SUFFIX, evaluate_math_dataset
from .model_utils import apply_patch_diff, free_cuda


class MathSFTDataset(Dataset):
    """Tokenized assistant-only-masked SFT dataset for concise step-by-step math."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        tokenizer: Any,
        max_seq_len: int = 1536,
        enable_thinking: bool = False,
    ):
        self.samples: List[Dict[str, torch.Tensor]] = []
        eos_id = tokenizer.eos_token_id
        for it in items:
            user_msg = it["problem"].strip() + MATH_PROMPT_SUFFIX
            sol = it["solution"].strip()
            if enable_thinking:
                assistant_msg = f"<think>\n{sol}\n</think>\n\nTherefore, the final answer is $\\boxed{{{it['answer']}}}$."
            else:
                assistant_msg = sol

            # Build prompt & full text via chat template when available
            messages_prompt = [{"role": "user", "content": user_msg}]
            messages_full = [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ]
            if hasattr(tokenizer, "apply_chat_template"):
                try:
                    prompt_str = tokenizer.apply_chat_template(
                        messages_prompt,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                    full_str = tokenizer.apply_chat_template(
                        messages_full,
                        tokenize=False,
                        add_generation_prompt=False,
                        enable_thinking=enable_thinking,
                    )
                except TypeError:
                    prompt_str = tokenizer.apply_chat_template(
                        messages_prompt, tokenize=False, add_generation_prompt=True
                    )
                    full_str = tokenizer.apply_chat_template(
                        messages_full, tokenize=False, add_generation_prompt=False
                    )
            else:
                prompt_str = user_msg + "\n"
                full_str = prompt_str + assistant_msg

            p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
            if len(f_ids) > max_seq_len or len(f_ids) <= len(p_ids) + 4:
                continue
            if eos_id is not None and f_ids[-1] != eos_id:
                if len(f_ids) < max_seq_len:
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


def _collate_pad(batch: List[Dict[str, torch.Tensor]], pad_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(x["input_ids"].shape[0] for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, x in enumerate(batch):
        L = x["input_ids"].shape[0]
        input_ids[i, :L] = x["input_ids"]
        attention_mask[i, :L] = 1
        labels[i, :L] = x["labels"]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _find_lora_target_modules(model: Any) -> List[str]:
    """Detect linear layer names actually present inside Qwen3.5 hybrid decoder blocks."""
    preferred = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkv", "out_proj",
    ]
    present = set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in preferred and ("visual" not in name.lower()) and ("vision" not in name.lower()):
                present.add(leaf)
    return sorted(present)


def train_hybrid_lora_bf16(
    model: Any,
    tokenizer: Any,
    wsp_patch_path: Path,
    train_items: List[Dict[str, Any]],
    val_items: List[Dict[str, Any]],
    out_dir: Path,
    epochs: int = 1,
    batch_size: int = 1,
    grad_accum: int = 16,
    lr: float = 1.5e-4,
    lora_r: int = 32,
    lora_alpha: int = 64,
    max_seq_len: int = 1536,
    train_enable_thinking: bool = True,
) -> Dict[str, Any]:
    """
    Track B: Apply winning Track A zero-gradient WSP patch first, then run fast local
    bf16 LoRA fine-tuning on strictly disjoint MATH train data (fits comfortably in 8 GB VRAM).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_applied_count = 0
    if wsp_patch_path.exists():
        patch_applied_count = apply_patch_diff(model, wsp_patch_path, scale=1.0)
        print(f"[Track B] Applied Track A WSP patch ({patch_applied_count:,} weights changed) before LoRA.")

    # Disable transformers v5 Hub Triton kernel auto-loading on Windows (uses exact PyTorch fallback)
    if hasattr(model, "set_use_kernels"):
        try:
            model.set_use_kernels(False)
        except Exception:
            pass
    if hasattr(model, "config") and hasattr(model.config, "use_kernels"):
        model.config.use_kernels = False
    if hasattr(model, "kernels_mode"):
        # Neutralize automatic kernelize() triggered by model.train()
        try:
            object.__setattr__(model, "_use_kernels", False)
            object.__setattr__(model, "kernels_mode", None)
        except Exception:
            pass

    # Freeze base weights and enable gradient checkpointing
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    target_modules = _find_lora_target_modules(model)
    print(f"[Track B] LoRA target modules: {target_modules}")

    lora_kwargs = dict(
        r=lora_r,
        lora_alpha=lora_alpha,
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
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())

    train_ds = MathSFTDataset(
        train_items, tokenizer, max_seq_len=max_seq_len, enable_thinking=train_enable_thinking
    )
    val_ds = MathSFTDataset(
        val_items, tokenizer, max_seq_len=max_seq_len, enable_thinking=train_enable_thinking
    )
    print(f"[Track B] Tokenized SFT samples: train={len(train_ds)}, val={len(val_ds)} (max_len={max_seq_len})")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: _collate_pad(b, pad_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: _collate_pad(b, pad_id),
    )

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    total_opt_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    @torch.no_grad()
    def eval_val_loss() -> float:
        peft_model.eval()
        losses = []
        for batch in val_loader:
            batch = {k: v.to(peft_model.device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = peft_model(**batch)
                if torch.isfinite(out.loss):
                    losses.append(float(out.loss.item()))
        return float(sum(losses) / max(len(losses), 1))

    init_val_loss = eval_val_loss()
    print(f"[Track B] Initial val loss: {init_val_loss:.4f}")

    history: List[Dict[str, Any]] = [{"step": 0, "val_loss": round(init_val_loss, 4)}]
    t0 = time.perf_counter()
    global_step = 0
    best_val_loss = init_val_loss
    adapter_dir = out_dir / "track_b_lora_adapter"

    import contextlib
    if hasattr(peft_model, "base_model") and hasattr(peft_model.base_model, "model"):
        inner = peft_model.base_model.model
        if hasattr(inner, "kernels_mode"):
            try:
                orig_train = inner.train
                def _no_kernel_train(mode: bool = True):
                    return torch.nn.Module.train(inner, mode)
                inner.train = _no_kernel_train
            except Exception:
                pass

    for ep in range(epochs):
        peft_model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_count = 0
        pbar = tqdm(train_loader, desc=f"Track B LoRA Epoch {ep+1}/{epochs}", unit="ex")
        for step_idx, batch in enumerate(pbar):
            batch = {k: v.to(peft_model.device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = peft_model(**batch)
                loss = out.loss / grad_accum
            if not torch.isfinite(loss):
                continue
            loss.backward()
            running_loss += float(out.loss.item())
            micro_count += 1

            is_update = ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(train_loader))
            if is_update:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in peft_model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                avg_loss = running_loss / max(micro_count, 1)
                running_loss = 0.0
                micro_count = 0
                pbar.set_postfix(
                    step=f"{global_step}/{total_opt_steps}",
                    loss=f"{avg_loss:.3f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )
                # Periodic val check
                eval_every = max(25, total_opt_steps // 4)
                if global_step % eval_every == 0 or global_step == total_opt_steps:
                    vl = eval_val_loss()
                    history.append(
                        {
                            "step": global_step,
                            "train_loss": round(avg_loss, 4),
                            "val_loss": round(vl, 4),
                            "lr": round(scheduler.get_last_lr()[0], 8),
                        }
                    )
                    print(f"\n  [step {global_step}] train_loss={avg_loss:.4f} val_loss={vl:.4f}")
                    if vl <= best_val_loss:
                        best_val_loss = vl
                        peft_model.save_pretrained(str(adapter_dir))
                    peft_model.train()

    # If adapter wasn't saved (e.g. monotonic increase), still save final
    if not adapter_dir.exists():
        peft_model.save_pretrained(str(adapter_dir))

    train_wall_sec = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0

    # Reload best adapter weights & merge into base model
    from peft import PeftModel

    base_model = peft_model.unload()
    free_cuda()
    merged = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
    if hasattr(merged, "gradient_checkpointing_disable"):
        merged.gradient_checkpointing_disable()
    if hasattr(merged, "config"):
        merged.config.use_cache = True
    merged.eval()

    merged_dir = out_dir / "track_b_merged"
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    meta = {
        "wsp_patch_applied_params": patch_applied_count,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "target_modules": target_modules,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "pct_trainable": round(100.0 * trainable_params / total_params, 4),
        "epochs": epochs,
        "lr": lr,
        "grad_accum": grad_accum,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "max_seq_len": max_seq_len,
        "train_enable_thinking": train_enable_thinking,
        "init_val_loss": round(init_val_loss, 4),
        "best_val_loss": round(best_val_loss, 4),
        "train_wall_sec": round(train_wall_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "history": history,
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
    }
    (out_dir / "track_b_train_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"model": merged, "meta": meta}
