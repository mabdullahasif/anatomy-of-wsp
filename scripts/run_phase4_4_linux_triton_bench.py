from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
P4_DIR = OUT_DIR / "phase4_extensions"
sys.path.insert(0, str(ROOT))

from peft import LoraConfig, get_peft_model
from src.model_utils import free_cuda, load_model_and_tokenizer
from src.train_longcot_lora import chunked_causal_lm_loss
from src.train_lora_bf16 import _find_lora_target_modules


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def main() -> None:
    P4_DIR.mkdir(parents=True, exist_ok=True)
    has_cc1d = _has_module("causal_conv1d")
    has_fla = _has_module("fla")
    has_triton = _has_module("triton")
    backend = "native_triton" if (has_cc1d and has_fla and has_triton) else "pytorch_fallback"

    t0 = time.perf_counter()
    model, tokenizer, info = load_model_and_tokenizer("Qwen/Qwen3.5-0.8B")
    load_sec = round(time.perf_counter() - t0, 2)
    load_vram_mb = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)

    # 1) Decode benchmark: bs=16, L_prompt=128, max_new_tokens=128 (2 warmups -> timed)
    torch.cuda.reset_peak_memory_stats()
    in_ids = torch.randint(100, 1000, (16, 128), device=model.device)
    msk = torch.ones_like(in_ids)
    with torch.inference_mode():
        _ = model.generate(input_ids=in_ids[:, :32], attention_mask=msk[:, :32], max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id, use_cache=True)
        torch.cuda.synchronize()
        t_dec = time.perf_counter()
        out = model.generate(input_ids=in_ids, attention_mask=msk, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.pad_token_id, use_cache=True)
        torch.cuda.synchronize()
        dec_sec = time.perf_counter() - t_dec
    dec_toks = int(16 * (out.shape[1] - 128))
    dec_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)

    # 2) Train step benchmark: LoRA r=32, bs=2, L=2304, exact chunked lm_head CE (chunk=512)
    free_cuda()
    target_modules = _find_lora_target_modules(model)
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=target_modules, bias="none", task_type="CAUSAL_LM"))
    if backend == "pytorch_fallback":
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
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()

    x = torch.randint(100, 1000, (2, 2304), device=model.device)
    m = torch.ones_like(x)
    y = x.clone()
    y[:, :256] = -100  # assistant-only mask matching TB-v2

    torch.cuda.reset_peak_memory_stats()
    # Warmup
    loss = chunked_causal_lm_loss(model, x, m, y, chunk_size=512)
    loss.backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    n_iters = 3
    t_tr = time.perf_counter()
    for _ in range(n_iters):
        loss = chunked_causal_lm_loss(model, x, m, y, chunk_size=512)
        loss.backward()
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    tr_sec = (time.perf_counter() - t_tr) / n_iters
    tr_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    tr_tok_s = round((2 * 2304) / tr_sec, 1)

    res = {
        "os": platform.system(),
        "os_release": platform.release(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "backend": backend,
        "has_causal_conv1d": has_cc1d,
        "has_flash_linear_attention": has_fla,
        "has_triton": has_triton,
        "load_sec": load_sec,
        "load_vram_mb": load_vram_mb,
        "decode_bs16_p128_g128": {
            "wall_sec": round(dec_sec, 3),
            "tokens_generated": dec_toks,
            "tok_per_sec": round(dec_toks / dec_sec, 1),
            "peak_vram_mb": dec_peak_mb,
        },
        "train_bs2_L2304_chunk512": {
            "sec_per_step": round(tr_sec, 3),
            "tok_per_sec": tr_tok_s,
            "peak_vram_mb": tr_peak_mb,
            "sample_loss": round(float(loss.detach().item()), 4),
        },
    }
    out_path = P4_DIR / f"kernel_benchmark_{platform.system().lower()}_{backend}.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
