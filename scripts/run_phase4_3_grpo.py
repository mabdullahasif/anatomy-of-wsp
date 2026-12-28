from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
P4_DIR = OUT_DIR / "phase4_extensions"
sys.path.insert(0, str(ROOT))

from src.eval_matched_subset import stratified_subset
from src.math_eval import (
    _get_stop_token_ids,
    detect_repetition_loop,
    evaluate_math_dataset,
    extract_boxed_answer,
    format_math_prompt,
    grade_math_answer,
    load_disjoint_math_pool,
    load_math500,
)
from src.model_utils import free_cuda, load_model_and_tokenizer
from src.train_longcot_lora import _get_text_backbone_and_lm_head
from src.train_lora_bf16 import _find_lora_target_modules


def _disable_triton_kernels(model: Any) -> None:
    """Windows cp314 safeguard matching train_longcot_lora.py."""
    for mod in model.modules():
        if hasattr(mod, "_use_kernels"):
            mod._use_kernels = False
        if hasattr(mod, "kernels_mode"):
            mod.kernels_mode = None
    if hasattr(model, "config") and hasattr(model.config, "use_kernels"):
        model.config.use_kernels = False
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
        inner.train = lambda mode=True: torch.nn.Module.train(inner, mode)


def chunked_token_kl_and_logp(
    peft_model: Any,
    full_ids: torch.Tensor,
    prompt_len: int,
    ref_hidden: torch.Tensor,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact chunked per-token policy logp sum & Schulman k3 KL penalty vs frozen base (disable_adapter),
    avoiding [L, 248320] fp32 logits materialization on 8 GB GPUs.
    """
    backbone, lm_head = _get_text_backbone_and_lm_head(peft_model)
    out = backbone(input_ids=full_ids, attention_mask=torch.ones_like(full_ids), use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    # Positions predicting generated tokens: [prompt_len - 1 : L - 1] -> targets [prompt_len : L]
    pol_h = hidden[0, prompt_len - 1 : -1, :]
    ref_h = ref_hidden[0, prompt_len - 1 : -1, :].detach()
    tgt = full_ids[0, prompt_len:]
    T = int(tgt.size(0))
    if T == 0:
        z = hidden.sum() * 0.0
        return z, z

    def _chunk_fn(hp: torch.Tensor, hr: torch.Tensor, y: torch.Tensor):
        lp = -F.cross_entropy(lm_head(hp).float(), y, reduction="none")
        with torch.no_grad():
            lr = -F.cross_entropy(lm_head(hr).float(), y, reduction="none")
        diff = torch.clamp(lr - lp, min=-10.0, max=10.0)
        kl = torch.exp(diff) - diff - 1.0
        return lp.sum(), kl.sum()

    sum_lp = pol_h.new_zeros((), dtype=torch.float32)
    sum_kl = pol_h.new_zeros((), dtype=torch.float32)
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        if torch.is_grad_enabled() and pol_h.requires_grad:
            c_lp, c_kl = torch.utils.checkpoint.checkpoint(
                _chunk_fn, pol_h[start:end], ref_h[start:end], tgt[start:end], use_reentrant=False
            )
        else:
            c_lp, c_kl = _chunk_fn(pol_h[start:end], ref_h[start:end], tgt[start:end])
        sum_lp = sum_lp + c_lp
        sum_kl = sum_kl + c_kl
    return sum_lp / float(T), sum_kl / float(T)


def compute_reward(ok: bool, has_close: bool, hit_lim: bool, is_loop: bool) -> float:
    return (1.0 if ok else 0.0) + (0.15 if has_close else 0.0) - (0.50 if hit_lim else 0.0) - (0.35 if is_loop else 0.0)


def _parse_level(val: Any, default: int = 3) -> int:
    if val is None:
        return default
    if isinstance(val, int):
        return val
    s = str(val).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else default


def main() -> None:
    P4_DIR.mkdir(parents=True, exist_ok=True)
    t0_all = time.perf_counter()

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Load TB-v2 merged checkpoint as starting policy + reference
    base_path = str(OUT_DIR / "track_b_longcot" / "merged")
    model, tokenizer, info = load_model_and_tokenizer(base_path)
    target_modules = _find_lora_target_modules(model)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    _disable_triton_kernels(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"GRPO LoRA trainable params: {trainable_params:,} (targets={target_modules})")

    # Strictly disjoint prompts from MATH train split (asserted zero overlap with MATH-500)
    m500 = load_math500(500)
    sub64 = stratified_subset(m500, n=64, seed=42)
    _, train_pool, _ = load_disjoint_math_pool(m500, val_size=48, train_size=240)
    # Focus on L2-L4 where small model has non-degenerate reward variance
    candidates = [it for it in train_pool if _parse_level(it.get("level", 3)) in (2, 3, 4)]
    if len(candidates) < 40:
        candidates = train_pool
    random.shuffle(candidates)

    stop_ids = _get_stop_token_ids(tokenizer)
    eos_arg = stop_ids[0] if len(stop_ids) == 1 else stop_ids

    n_target_steps = 16
    group_size = 4
    max_rollout_tokens = 1536
    lr = 2e-5
    kl_beta = 0.04
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    step_logs: List[dict] = []
    prompt_idx = 0
    step = 0
    max_attempts = min(len(candidates), 40)

    pbar = tqdm(total=n_target_steps, desc="GRPO updates")
    while step < n_target_steps and prompt_idx < max_attempts:
        item = candidates[prompt_idx]
        prompt_idx += 1
        p_str = format_math_prompt(tokenizer, item["problem"], enable_thinking=True)
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        prompt_t = torch.tensor([p_ids], device=model.device).repeat(group_size, 1)

        # 1) Rollout generation (eval mode, no grad)
        model.eval()
        with torch.inference_mode():
            out_ids = model.generate(
                input_ids=prompt_t,
                attention_mask=torch.ones_like(prompt_t),
                max_new_tokens=max_rollout_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_arg,
                use_cache=True,
            )

        rollouts = []
        rewards = []
        for g in range(group_size):
            seq = out_ids[g, len(p_ids) :].tolist()
            trimmed, hit_stop = [], False
            for tid in seq:
                if tid in stop_ids:
                    trimmed.append(tid)
                    hit_stop = True
                    break
                trimmed.append(tid)
            if not trimmed:
                continue
            hit_lim = (not hit_stop) and (len(seq) >= max_rollout_tokens)
            txt = tokenizer.decode(trimmed, skip_special_tokens=False)
            after = txt.split("</think>")[-1] if "</think>" in txt else txt
            pred = extract_boxed_answer(after) or (extract_boxed_answer(txt) if after is not txt else None)
            ok = grade_math_answer(pred, item["answer"])
            li = detect_repetition_loop(txt)
            r = compute_reward(ok, li["has_think_close"], hit_lim, li["is_loop"])
            rewards.append(r)
            rollouts.append({
                "full_ids": torch.tensor([p_ids + trimmed], device=model.device),
                "ok": bool(ok),
                "has_close": bool(li["has_think_close"]),
                "hit_lim": bool(hit_lim),
                "is_loop": bool(li["is_loop"]),
                "gen_len": len(trimmed),
                "reward": r,
            })

        if len(rollouts) < 2:
            continue
        r_arr = np.array(rewards, dtype=np.float32)
        r_std = float(r_arr.std())
        if r_std < 1e-4:
            step_logs.append({
                "attempt": prompt_idx, "updated": False, "reason": "zero_variance",
                "mean_reward": round(float(r_arr.mean()), 4),
                "acc_frac": round(float(np.mean([x["ok"] for x in rollouts])), 3),
                "loop_frac": round(float(np.mean([x["is_loop"] for x in rollouts])), 3),
                "to_frac": round(float(np.mean([x["hit_lim"] for x in rollouts])), 3),
            })
            continue

        advs = ((r_arr - r_arr.mean()) / (r_std + 1e-6)).tolist()

        # 2) Policy update with exact chunked lm_head logp + Schulman k3 KL
        model.train()
        _disable_triton_kernels(model)
        opt.zero_grad(set_to_none=True)
        backbone, _ = _get_text_backbone_and_lm_head(model)

        tot_loss = 0.0
        tot_kl = 0.0
        for ro, adv in zip(rollouts, advs):
            fids = ro["full_ids"]
            with torch.no_grad(), model.disable_adapter():
                r_out = backbone(input_ids=fids, attention_mask=torch.ones_like(fids), use_cache=False)
                ref_h = (r_out.last_hidden_state if hasattr(r_out, "last_hidden_state") else r_out[0]).detach()
            mean_lp, mean_kl = chunked_token_kl_and_logp(model, fids, len(p_ids), ref_h, chunk_size=256)
            loss_i = (-adv * mean_lp + kl_beta * mean_kl) / float(len(rollouts))
            loss_i.backward()
            tot_loss += float(loss_i.detach().item())
            tot_kl += float(mean_kl.detach().item()) / float(len(rollouts))

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        free_cuda()
        step += 1
        pbar.update(1)
        rec = {
            "step": step, "attempt": prompt_idx, "updated": True,
            "level": _parse_level(item.get("level", 0), 0),
            "mean_reward": round(float(r_arr.mean()), 4),
            "std_reward": round(r_std, 4),
            "loss": round(tot_loss, 5),
            "kl": round(tot_kl, 5),
            "grad_norm": round(grad_norm, 4),
            "acc_frac": round(float(np.mean([x["ok"] for x in rollouts])), 3),
            "close_frac": round(float(np.mean([x["has_close"] for x in rollouts])), 3),
            "loop_frac": round(float(np.mean([x["is_loop"] for x in rollouts])), 3),
            "to_frac": round(float(np.mean([x["hit_lim"] for x in rollouts])), 3),
            "mean_len": round(float(np.mean([x["gen_len"] for x in rollouts])), 1),
        }
        step_logs.append(rec)
        pbar.set_postfix(r=f"{rec['mean_reward']:+.2f}", kl=f"{rec['kl']:.3f}", lp=f"{rec['loop_frac']:.2f}")
    pbar.close()

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    adapter_dir = P4_DIR / "tbv2_grpo_adapter"
    model.save_pretrained(str(adapter_dir))

    # Merge adapter in-place and evaluate on matched MATH-500 strat64 (4096 tok, t=0.6, no rp)
    merged = model.merge_and_unload()
    merged.eval()
    eval_jsonl = P4_DIR / "tbv2_grpo_strat64_4096.jsonl"
    eval_res = evaluate_math_dataset(
        merged, tokenizer, sub64,
        out_jsonl=eval_jsonl,
        max_new_tokens=4096, batch_size=16,
        enable_thinking=True, do_sample=True, temperature=0.6,
        tag="tbv2_grpo_s64", save_full_text=False,
    )
    rows = [json.loads(l) for l in eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    fin = [r for r in rows if not r["hit_token_limit"]]
    eval_res["finished_correct"] = sum(r["correct"] for r in fin)
    eval_res["finished_n"] = len(fin)
    eval_res["finished_acc_pct"] = round(100.0 * eval_res["finished_correct"] / max(len(fin), 1), 2)

    out = {
        "config": {
            "base": "track_b_longcot/merged",
            "lora_r": 16, "lora_alpha": 32, "trainable_params": trainable_params,
            "updates_completed": step, "prompts_seen": prompt_idx,
            "group_size": group_size, "max_rollout_tokens": max_rollout_tokens,
            "lr": lr, "kl_beta": kl_beta,
            "reward_formula": "1.0*correct + 0.15*think_close - 0.50*timeout - 0.35*loop",
        },
        "peak_vram_mb": peak_vram_mb,
        "train_wall_sec": round(time.perf_counter() - t0_all - eval_res["wall_sec"], 1),
        "step_logs": step_logs,
        "math500_strat64_t06_4096": eval_res,
    }
    (P4_DIR / "phase4_3_grpo_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n>> [TB-v2 GRPO strat64, 4096, t=0.6] acc={eval_res['accuracy_pct']}% fin={eval_res['finished_correct']}/{eval_res['finished_n']} ({eval_res['finished_acc_pct']}%) t/o={eval_res['timeout_rate_pct']}% loop={eval_res['loop_rate_pct']}% </t>={eval_res['think_close_rate_pct']}%")
    print(f"Peak VRAM: {peak_vram_mb} MiB | Saved: {P4_DIR / 'phase4_3_grpo_results.json'}")


if __name__ == "__main__":
    main()
