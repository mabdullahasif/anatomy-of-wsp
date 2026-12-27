from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


def _resolve_model_class(model_id: str):
    """Return the best matching transformers AutoModel class for a checkpoint."""
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
    model_type = getattr(cfg, "model_type", "").lower()
    archs = [a.lower() for a in (getattr(cfg, "architectures", None) or [])]

    import transformers

    candidates: List[str] = []
    # Check if this is a multimodal early-fusion checkpoint (e.g. Qwen3.5)
    if any("conditionalgeneration" in a or "multimodal" in a for a in archs) or (
        "vision_config" in cfg.to_dict()
    ):
        for name in (
            "AutoModelForImageTextToText",
            "AutoModelForMultimodalLM",
            "AutoModelForCausalLM",
        ):
            if hasattr(transformers, name):
                candidates.append(name)
    else:
        for name in (
            "AutoModelForCausalLM",
            "AutoModelForImageTextToText",
            "AutoModelForMultimodalLM",
        ):
            if hasattr(transformers, name):
                candidates.append(name)

    return cfg, model_type, archs, candidates


def load_model_and_tokenizer(
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """Load Qwen3.5-0.8B cleanly in bf16 on GPU, handling causal or multimodal wrappers."""
    import transformers

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    cfg, model_type, archs, candidates = _resolve_model_class(model_id)

    model = None
    used_cls = None
    errors: List[str] = []
    for cls_name in candidates:
        cls = getattr(transformers, cls_name)
        try:
            model = cls.from_pretrained(
                model_id,
                dtype=dtype,
                attn_implementation=attn_implementation,
                device_map=None,
                trust_remote_code=False,
            )
            used_cls = cls_name
            break
        except TypeError:
            try:
                model = cls.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    attn_implementation=attn_implementation,
                    device_map=None,
                    trust_remote_code=False,
                )
                used_cls = cls_name
                break
            except Exception as exc:
                errors.append(f"{cls_name}(torch_dtype): {exc}")
        except Exception as exc:
            errors.append(f"{cls_name}: {exc}")

    if model is None:
        raise RuntimeError(
            f"Failed to load {model_id} with classes {candidates}:\n"
            + "\n".join(errors)
        )

    model = model.to(device=device, dtype=dtype)
    model.eval()

    layers, layers_path = get_decoder_layers(model)
    total_params = sum(p.numel() for p in model.parameters())
    text_params = count_text_backbone_params(model)
    vram_mb = (
        torch.cuda.memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    )

    info = {
        "model_id": model_id,
        "loader_class": used_cls,
        "model_type": model_type,
        "architectures": archs,
        "layers_path": layers_path,
        "num_layers": len(layers),
        "total_params": int(total_params),
        "text_backbone_params": int(text_params),
        "dtype": str(dtype),
        "vram_allocated_mb": round(vram_mb, 2),
        "layer_types": [get_layer_attn_type(layer) for layer in layers],
        "down_proj_shapes": [
            tuple(get_layer_mlp_down(layer)[0].weight.shape)
            for layer in layers
        ],
    }
    return model, tokenizer, info


def get_decoder_layers(model: nn.Module) -> Tuple[nn.ModuleList, str]:
    """Locate the transformer decoder layer ModuleList regardless of wrapper nesting."""
    candidate_paths = [
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "language_model.layers",
        "transformer.h",
    ]
    for path in candidate_paths:
        obj = model
        ok = True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList) and len(obj) > 0:
            # Verify it actually has MLP down_proj
            if hasattr(obj[0], "mlp") and hasattr(obj[0].mlp, "down_proj"):
                return obj, path

    # Fallback: recursive search for the longest ModuleList whose items have mlp.down_proj
    best: Tuple[int, str, nn.ModuleList | None] = (0, "", None)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > best[0]:
            first = mod[0]
            if hasattr(first, "mlp") and hasattr(first.mlp, "down_proj"):
                best = (len(mod), name, mod)
    if best[2] is not None:
        return best[2], best[1]

    raise RuntimeError("Could not locate decoder layers with mlp.down_proj in model.")


def get_layer_mlp_down(layer: nn.Module) -> Tuple[nn.Linear, str]:
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
        return layer.mlp.down_proj, "mlp.down_proj"
    raise RuntimeError(f"Layer {type(layer).__name__} has no mlp.down_proj")


def get_layer_mlp_gate(layer: nn.Module) -> Tuple[nn.Linear | None, str]:
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate_proj"):
        return layer.mlp.gate_proj, "mlp.gate_proj"
    return None, ""


def get_layer_attn_type(layer: nn.Module) -> str:
    """Classify hybrid Qwen3.5 layers (GatedDeltaNet / linear vs full attention)."""
    if hasattr(layer, "linear_attn"):
        return "linear_attn"
    if hasattr(layer, "self_attn"):
        return "full_attn"
    for name, _ in layer.named_children():
        if "linear" in name or "delta" in name:
            return f"linear({name})"
        if "attn" in name:
            return f"attn({name})"
    return "unknown"


def count_text_backbone_params(model: nn.Module) -> int:
    """Count parameters excluding vision tower if present."""
    total = 0
    for name, p in model.named_parameters():
        lname = name.lower()
        if "visual" in lname or "vision_tower" in lname or "vision_model" in lname:
            continue
        total += p.numel()
    return total


def find_full_param_name(model: nn.Module, module: nn.Module, suffix: str = "weight") -> str:
    target = getattr(module, suffix)
    for name, p in model.named_parameters():
        if p is target:
            return name
    raise RuntimeError(f"Parameter {suffix} not found in model.named_parameters().")


def inspect_model_summary(info: Dict[str, Any]) -> str:
    lines = [
        f"Model: {info['model_id']} ({info['loader_class']}, model_type={info['model_type']})",
        f"Architectures: {info['architectures']}",
        f"Layers path: {info['layers_path']} ({info['num_layers']} layers)",
        f"Total params: {info['total_params']:,} | Text backbone params: {info['text_backbone_params']:,}",
        f"Dtype: {info['dtype']} | VRAM allocated: {info['vram_allocated_mb']:.1f} MiB",
    ]
    ltypes = info["layer_types"]
    lin_idx = [i for i, t in enumerate(ltypes) if "linear" in t]
    full_idx = [i for i, t in enumerate(ltypes) if "full" in t]
    lines.append(f"Full-attention layers ({len(full_idx)}): {full_idx}")
    lines.append(f"Linear-attention layers ({len(lin_idx)}): {lin_idx}")
    unique_shapes = sorted(set(info["down_proj_shapes"]))
    lines.append(f"mlp.down_proj shapes: {unique_shapes}")
    return "\n".join(lines)


def snapshot_layer_weights(model: nn.Module, layer_indices: List[int]) -> Dict[int, torch.Tensor]:
    """Keep CPU fp32 snapshots of down_proj weights for fast lossless patch resets."""
    layers, _ = get_decoder_layers(model)
    snap: Dict[int, torch.Tensor] = {}
    for idx in layer_indices:
        mod, _ = get_layer_mlp_down(layers[idx])
        snap[idx] = mod.weight.detach().cpu().clone()
    return snap


def restore_layer_weights(model: nn.Module, snap: Dict[int, torch.Tensor]) -> None:
    layers, _ = get_decoder_layers(model)
    with torch.no_grad():
        for idx, orig in snap.items():
            mod, _ = get_layer_mlp_down(layers[idx])
            mod.weight.copy_(orig.to(device=mod.weight.device, dtype=mod.weight.dtype))


def save_patch_diff(
    model: nn.Module,
    orig_snap: Dict[int, torch.Tensor],
    out_path: Path,
    metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Save sparse weight deltas (patched - orig) in safetensors format."""
    layers, layers_path = get_decoder_layers(model)
    tensors: Dict[str, torch.Tensor] = {}
    total_changed = 0
    total_frob_sq = 0.0
    per_layer = {}
    for idx, orig in orig_snap.items():
        mod, rel = get_layer_mlp_down(layers[idx])
        delta = (mod.weight.detach().cpu().float() - orig.float())
        changed = int((delta != 0).sum().item())
        if changed > 0:
            frob = float(torch.linalg.norm(delta).item())
            # Effective rank via singular values
            svals = torch.linalg.svdvals(delta)
            tol = max(svals.max().item() * 1e-5, 1e-8)
            eff_rank = int((svals > tol).sum().item())
            tensors[f"layer_{idx}.{rel}.delta"] = delta.to(torch.bfloat16)
            total_changed += changed
            total_frob_sq += frob * frob
            per_layer[str(idx)] = {
                "changed_params": changed,
                "frob_norm": round(frob, 6),
                "effective_rank": eff_rank,
                "shape": list(delta.shape),
                "top5_singular_values": [round(float(x), 5) for x in svals[:5].tolist()],
            }

    meta_str = {"layers_path": layers_path}
    if metadata:
        for k, v in metadata.items():
            meta_str[k] = str(v)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata=meta_str)
    total_params = sum(p.numel() for p in model.parameters())
    text_params = count_text_backbone_params(model)
    return {
        "patch_path": str(out_path),
        "total_changed_params": total_changed,
        "pct_of_total_params": round(100.0 * total_changed / total_params, 6),
        "pct_of_text_params": round(100.0 * total_changed / text_params, 6),
        "total_frob_norm": round(total_frob_sq**0.5, 6),
        "per_layer": per_layer,
        "has_nan_or_inf": bool(
            any(torch.isnan(t).any().item() or torch.isinf(t).any().item() for t in tensors.values())
        ),
    }


def apply_patch_diff(model: nn.Module, patch_path: Path, scale: float = 1.0) -> int:
    """Apply a saved safetensors delta patch onto the base model in-place."""
    layers, _ = get_decoder_layers(model)
    tensors = load_file(str(patch_path))
    total_changed = 0
    with torch.no_grad():
        for key, delta in tensors.items():
            # key format: layer_{idx}.mlp.down_proj.delta
            idx = int(key.split(".")[0].replace("layer_", ""))
            mod, _ = get_layer_mlp_down(layers[idx])
            d = delta.to(device=mod.weight.device, dtype=mod.weight.dtype) * scale
            mod.weight.add_(d)
            total_changed += int((d != 0).sum().item())
    return total_changed


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
