from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from .math_eval import (
    detect_repetition_loop,
    evaluate_math_dataset,
    format_math_prompt,
)
from .model_utils import (
    count_text_backbone_params,
    free_cuda,
    get_decoder_layers,
    get_layer_mlp_down,
    restore_layer_weights,
    save_patch_diff,
    snapshot_layer_weights,
)


def _find_loop_and_prod_positions(
    token_ids: List[int],
    tokenizer: Any,
    is_loop: bool,
    hit_limit: bool,
    has_think_close: bool,
    ngram_n: int = 8,
    max_per_side: int = 24,
) -> Tuple[List[int], List[int]]:
    """
    Identify token indices belonging to repetitive loops vs. productive progress.
    Works both cross-trace (looping vs. clean finished traces) and within-trace
    (repeated n-gram tail vs. clean early derivation / closing </think> + \\boxed{}).
    """
    L = len(token_ids)
    if L < 16:
        return [], []

    # Build n-gram counts over token IDs (exact & fast)
    loop_mask = np.zeros(L, dtype=bool)
    if L >= ngram_n * 2:
        first_seen: Dict[Tuple[int, ...], int] = {}
        repeat_counts: Dict[Tuple[int, ...], int] = {}
        for i in range(L - ngram_n + 1):
            ng = tuple(token_ids[i : i + ngram_n])
            repeat_counts[ng] = repeat_counts.get(ng, 0) + 1
            if ng not in first_seen:
                first_seen[ng] = i
            elif repeat_counts[ng] >= 2:
                # Mark repeated occurrences as loop positions
                loop_mask[i : i + ngram_n] = True

    loop_positions: List[int] = np.where(loop_mask)[0].tolist()
    # If the response hit token limit or was flagged as looping by text detector,
    # include the final quarter as loop-like if n-gram mask was sparse.
    if (is_loop or hit_limit) and len(loop_positions) < 12:
        start_tail = max(0, int(L * 0.72))
        loop_positions = sorted(set(loop_positions + list(range(start_tail, L))))

    # Productive positions: non-looping tokens, emphasizing finished clean traces & closing segment
    prod_positions: List[int] = []
    if (not is_loop) and (not hit_limit):
        # Clean finished trace: sample across middle-to-end (including closing </think> / boxed)
        clean_candidates = np.where(~loop_mask)[0].tolist()
        if clean_candidates:
            prod_positions = clean_candidates
    else:
        # Even in a looping trace, the very early reasoning steps before looping starts are contrastable
        first_loop = loop_positions[0] if loop_positions else int(L * 0.3)
        early_end = min(first_loop, max(16, int(L * 0.25)))
        if early_end > 8:
            prod_positions = [i for i in range(4, early_end) if not loop_mask[i]]

    # Evenly subsample to keep memory small and balanced
    if len(loop_positions) > max_per_side:
        idxs = np.linspace(0, len(loop_positions) - 1, max_per_side, dtype=int)
        loop_positions = [loop_positions[i] for i in idxs]
    if len(prod_positions) > max_per_side:
        idxs = np.linspace(0, len(prod_positions) - 1, max_per_side, dtype=int)
        prod_positions = [prod_positions[i] for i in idxs]

    return loop_positions, prod_positions


@torch.no_grad()
def discover_loop_subspace(
    model: Any,
    tokenizer: Any,
    val_eval_jsonl: Path,
    out_dir: Path,
    max_seq_len: int = 2048,
    max_traces: int = 60,
    enable_thinking: bool = True,
) -> Dict[str, Any]:
    """
    Zero-gradient contrastive activation discovery across all transformer layers.
    Collects MLP down_proj output activations AND input activation magnitudes at
    looping vs. productive reasoning token positions.
    """
    model.eval()
    layers, _ = get_decoder_layers(model)
    num_layers = len(layers)

    records = []
    with val_eval_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    records = records[:max_traces]

    # Per-layer accumulators stored on CPU fp32
    loop_acts: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    prod_acts: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    in_mag_loop: List[Optional[torch.Tensor]] = [None] * num_layers
    in_mag_prod: List[Optional[torch.Tensor]] = [None] * num_layers
    n_in_loop = [0] * num_layers
    n_in_prod = [0] * num_layers

    # Temporary buffers for current forward pass
    cur_loop_idx: List[int] = []
    cur_prod_idx: List[int] = []

    handles = []

    def make_hook(layer_idx: int):
        def hook(mod, inp, out):
            # inp[0]: [1, seq, intermediate_size], out: [1, seq, hidden_size]
            h_out = out[0].detach().float()
            h_in = inp[0][0].detach().float()
            if cur_loop_idx:
                idx_t = torch.tensor(cur_loop_idx, device=h_out.device, dtype=torch.long)
                loop_acts[layer_idx].append(h_out[idx_t].cpu())
                m = h_in[idx_t].abs().sum(dim=0).cpu()
                in_mag_loop[layer_idx] = m if in_mag_loop[layer_idx] is None else (in_mag_loop[layer_idx] + m)
                n_in_loop[layer_idx] += len(cur_loop_idx)
            if cur_prod_idx:
                idx_t = torch.tensor(cur_prod_idx, device=h_out.device, dtype=torch.long)
                prod_acts[layer_idx].append(h_out[idx_t].cpu())
                m = h_in[idx_t].abs().sum(dim=0).cpu()
                in_mag_prod[layer_idx] = m if in_mag_prod[layer_idx] is None else (in_mag_prod[layer_idx] + m)
                n_in_prod[layer_idx] += len(cur_prod_idx)
        return hook

    for li in range(num_layers):
        down_mod, _ = get_layer_mlp_down(layers[li])
        handles.append(down_mod.register_forward_hook(make_hook(li)))

    total_loop_toks = 0
    total_prod_toks = 0
    used_traces = 0
    n_loop_traces = 0
    n_clean_traces = 0

    try:
        for rec in tqdm(records, desc="WSP Discover (0-grad forward)", unit="trace"):
            prompt_str = format_math_prompt(tokenizer, rec["problem"], enable_thinking=enable_thinking)
            resp_str = rec.get("response", "")
            if not resp_str:
                continue

            p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            r_ids = tokenizer(resp_str, add_special_tokens=False)["input_ids"]

            # Keep prompt + up to (max_seq_len - len(p_ids)) response tokens; if looping tail is beyond, slice tail + early
            budget = max(128, max_seq_len - len(p_ids))
            if len(r_ids) > budget:
                r_ids_use = r_ids[:budget]
            else:
                r_ids_use = r_ids

            l_pos, p_pos = _find_loop_and_prod_positions(
                r_ids_use,
                tokenizer,
                is_loop=bool(rec.get("is_loop", False)),
                hit_limit=bool(rec.get("hit_token_limit", False)),
                has_think_close=bool(rec.get("has_think_close", False)),
            )
            if not l_pos and not p_pos:
                continue

            # If we truncated a long looping trace, also capture the very end of the response
            if len(r_ids) > budget and (rec.get("is_loop") or rec.get("hit_token_limit")):
                tail_r = r_ids[-min(512, budget // 2) :]
                l_tail, _ = _find_loop_and_prod_positions(
                    tail_r, tokenizer, is_loop=True, hit_limit=True, has_think_close=False
                )
                # Run forward pass on prompt + tail if needed
                if l_tail:
                    offset = len(p_ids)
                    cur_loop_idx = [offset + i for i in l_tail if offset + i < max_seq_len]
                    cur_prod_idx = []
                    ids_t = torch.tensor([p_ids + tail_r], device=model.device, dtype=torch.long)
                    model(input_ids=ids_t, use_cache=False)
                    total_loop_toks += len(cur_loop_idx)

            offset = len(p_ids)
            full_ids = p_ids + r_ids_use
            cur_loop_idx = [offset + i for i in l_pos if offset + i < len(full_ids)]
            cur_prod_idx = [offset + i for i in p_pos if offset + i < len(full_ids)]
            if not cur_loop_idx and not cur_prod_idx:
                continue

            ids_t = torch.tensor([full_ids], device=model.device, dtype=torch.long)
            model(input_ids=ids_t, use_cache=False)
            total_loop_toks += len(cur_loop_idx)
            total_prod_toks += len(cur_prod_idx)
            used_traces += 1
            if rec.get("is_loop") or rec.get("hit_token_limit"):
                n_loop_traces += 1
            else:
                n_clean_traces += 1
    finally:
        for h in handles:
            h.remove()

    if total_loop_toks < 10 or total_prod_toks < 10:
        raise RuntimeError(
            f"Insufficient contrastive tokens collected (loop={total_loop_toks}, prod={total_prod_toks}). "
            "Check val_eval JSONL or increase max_traces."
        )

    # Compute per-layer directions, SVD basis, and separability metrics
    vectors_payload: Dict[str, torch.Tensor] = {}
    layer_stats: List[Dict[str, Any]] = []

    for li in range(num_layers):
        H_loop = torch.cat(loop_acts[li], dim=0)  # [N_l, d]
        H_prod = torch.cat(prod_acts[li], dim=0)  # [N_p, d]

        mu_loop = H_loop.mean(dim=0)
        mu_prod = H_prod.mean(dim=0)
        diff = mu_loop - mu_prod
        diff_norm = float(diff.norm().item())
        v1 = diff / max(diff_norm, 1e-8)

        # Residualize loop activations against v1 to find orthogonal rank-2 loop direction
        centered_loop = H_loop - mu_prod
        proj_1 = (centered_loop @ v1).unsqueeze(1) * v1.unsqueeze(0)
        resid_loop = centered_loop - proj_1
        try:
            # Fast randomized/exact SVD on CPU
            _, svals, vh = torch.linalg.svd(resid_loop, full_matrices=False)
            v2 = vh[0]
            # Re-orthogonalize v2 vs v1 for exact numerical orthogonality
            v2 = v2 - (v2 @ v1) * v1
            v2 = v2 / max(v2.norm().item(), 1e-8)
            sv_ratio = float(svals[0].item() / max(svals.norm().item(), 1e-8))
        except Exception:
            v2 = torch.zeros_like(v1)
            sv_ratio = 0.0

        # Input-channel loop contrast score E[|h_in| | loop] - E[|h_in| | prod]
        mean_in_l = (in_mag_loop[li] / max(n_in_loop[li], 1)) if in_mag_loop[li] is not None else torch.ones(get_layer_mlp_down(layers[li])[0].in_features)
        mean_in_p = (in_mag_prod[li] / max(n_in_prod[li], 1)) if in_mag_prod[li] is not None else torch.zeros_like(mean_in_l)
        in_delta = mean_in_l - mean_in_p

        # Separability metrics along v1
        s_loop = (H_loop @ v1).numpy()
        s_prod = (H_prod @ v1).numpy()
        y = np.concatenate([np.ones(len(s_loop)), np.zeros(len(s_prod))])
        scores = np.concatenate([s_loop, s_prod])
        auroc = float(roc_auc_score(y, scores))
        pooled_std = float(np.sqrt(0.5 * (np.var(s_loop) + np.var(s_prod)) + 1e-8))
        cohen_d = float((np.mean(s_loop) - np.mean(s_prod)) / pooled_std)
        cos_sep = float(
            torch.nn.functional.cosine_similarity(
                mu_loop.unsqueeze(0), mu_prod.unsqueeze(0)
            ).item()
        )

        # Layer type
        layer_type = "linear_attn" if hasattr(layers[li], "linear_attn") else (
            "full_attn" if hasattr(layers[li], "self_attn") else "other"
        )

        vectors_payload[f"layer_{li}.v1"] = v1
        vectors_payload[f"layer_{li}.v2"] = v2
        vectors_payload[f"layer_{li}.in_mean_loop"] = mean_in_l
        vectors_payload[f"layer_{li}.in_delta"] = in_delta

        layer_stats.append(
            {
                "layer": li,
                "layer_type": layer_type,
                "diff_norm": round(diff_norm, 4),
                "auroc": round(auroc, 4),
                "cohen_d": round(cohen_d, 4),
                "mean_cos_sim": round(cos_sep, 4),
                "resid_sv1_ratio": round(sv_ratio, 4),
                "n_loop_tokens": int(H_loop.shape[0]),
                "n_prod_tokens": int(H_prod.shape[0]),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    vec_path = out_dir / "loop_vectors.pt"
    torch.save(vectors_payload, str(vec_path))

    ranked = sorted(layer_stats, key=lambda x: (x["cohen_d"], x["auroc"]), reverse=True)
    summary = {
        "val_eval_jsonl": str(val_eval_jsonl),
        "used_traces": used_traces,
        "loop_traces": n_loop_traces,
        "clean_traces": n_clean_traces,
        "total_loop_tokens": total_loop_toks,
        "total_prod_tokens": total_prod_toks,
        "vectors_path": str(vec_path),
        "top_ranked_layers": [r["layer"] for r in ranked[:8]],
        "layer_stats": layer_stats,
    }
    disc_path = out_dir / "loop_discovery.json"
    disc_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Per-Layer Loop Separability (Zero-Gradient Discovery) ===")
    print(f"{'Layer':>5} {'Type':>12} {'Cohen d':>9} {'AUROC':>7} {'DiffNorm':>9} {'CosSim':>7}")
    for r in layer_stats:
        mark = "  <-- blog" if r["layer"] in (15, 19) else ""
        print(f"{r['layer']:>5} {r['layer_type']:>12} {r['cohen_d']:>9.3f} {r['auroc']:>7.3f} {r['diff_norm']:>9.2f} {r['mean_cos_sim']:>7.3f}{mark}")
    free_cuda()
    return summary


def apply_sparse_loop_patch(
    model: Any,
    vectors: Dict[str, torch.Tensor],
    layer_indices: Sequence[int],
    top_k_cols: int = 64,
    alpha: float = 1.0,
    rank: int = 1,
    col_selection: str = "act_weighted",
) -> Dict[str, Any]:
    """
    Zero-gradient surgical edit of mlp.down_proj weights in selected layers.
    For each layer l, selects top_k_cols input columns aligned with the loop subspace
    U = [v1] (or [v1, v2] for rank=2) and applies:
        W[:, cols] <- W[:, cols] - alpha * U @ (U^T @ W[:, cols])
    With hidden_size=1024, 2 layers x 64 cols = 131,072 weights (~0.016%).
    """
    layers, _ = get_decoder_layers(model)
    total_changed = 0
    selected_cols_map: Dict[int, List[int]] = {}

    with torch.no_grad():
        for li in layer_indices:
            down_mod, _ = get_layer_mlp_down(layers[li])
            W = down_mod.weight  # [out_features, in_features]
            W_f = W.detach().float()
            dev = W.device

            v1 = vectors[f"layer_{li}.v1"].to(device=dev, dtype=torch.float32)
            v1 = v1 / max(v1.norm().item(), 1e-8)
            basis = [v1]
            if rank >= 2:
                v2 = vectors[f"layer_{li}.v2"].to(device=dev, dtype=torch.float32)
                v2 = v2 - (v2 @ v1) * v1
                if v2.norm().item() > 1e-5:
                    basis.append(v2 / v2.norm())
            U = torch.stack(basis, dim=1)  # [out_features, r]

            # Projections of every column onto loop subspace: [r, in_features]
            proj_coeff = U.T @ W_f
            # Alignment magnitude per input column j: ||U^T W[:, j]||_2
            col_align = proj_coeff.norm(dim=0)

            if col_selection == "act_weighted":
                in_m = vectors[f"layer_{li}.in_mean_loop"].to(device=dev, dtype=torch.float32)
                score = col_align * in_m
            elif col_selection == "act_delta":
                in_d = vectors[f"layer_{li}.in_delta"].to(device=dev, dtype=torch.float32).clamp(min=0.0)
                score = col_align * (in_d + 1e-3)
            elif col_selection == "weight_only":
                score = col_align
            elif col_selection == "all_cols":
                score = None
            else:
                raise ValueError(f"Unknown col_selection: {col_selection}")

            if score is None or top_k_cols >= W_f.shape[1]:
                cols_t = torch.arange(W_f.shape[1], device=dev)
            else:
                cols_t = torch.topk(score, k=top_k_cols).indices
            selected_cols_map[li] = sorted(cols_t.cpu().tolist())

            # Subtract alpha * U @ (U^T @ W[:, cols])
            delta_cols = -alpha * (U @ proj_coeff[:, cols_t])
            W_new = W_f.clone()
            W_new[:, cols_t] = W_f[:, cols_t] + delta_cols
            # Copy back in model dtype
            W.copy_(W_new.to(dtype=W.dtype))
            total_changed += int(cols_t.numel() * W.shape[0])

    return {
        "layers": list(layer_indices),
        "top_k_cols": int(top_k_cols),
        "alpha": float(alpha),
        "rank": int(rank),
        "col_selection": col_selection,
        "nominal_changed_params": total_changed,
        "selected_cols_sample": {str(k): v[:8] for k, v in selected_cols_map.items()},
    }


def _candidate_score(res: Dict[str, Any], pct_text: float) -> Tuple[float, float, float, float]:
    """Strict validation ranking: accuracy ↑, timeout_rate ↓, loop_rate ↓, % edited ↓."""
    return (
        res["accuracy_pct"],
        -res["timeout_rate_pct"],
        -res["loop_rate_pct"],
        -pct_text,
    )


def run_wsp_sweep(
    model: Any,
    tokenizer: Any,
    val_items: List[Dict[str, Any]],
    discovery: Dict[str, Any],
    out_dir: Path,
    max_new_tokens: int = 2048,
    batch_size: int = 8,
    enable_thinking: bool = True,
) -> Dict[str, Any]:
    """
    Tune surgical zero-gradient patch hyperparameters STRICTLY on the disjoint
    validation split (zero test-set leakage into MATH-500).
    """
    vectors = torch.load(discovery["vectors_path"], map_location="cpu", weights_only=True)
    text_params = count_text_backbone_params(model)
    num_layers = len(discovery["layer_stats"])

    # Determine empirical top layers from discovery (prefer mid-late layers + blog's 15 & 19)
    stats_sorted = sorted(
        discovery["layer_stats"], key=lambda x: (x["cohen_d"], x["auroc"]), reverse=True
    )
    top_layers = [s["layer"] for s in stats_sorted]
    # Also find top full_attn layers & top mid-late layers (>= num_layers // 2)
    top_late = [s["layer"] for s in stats_sorted if s["layer"] >= num_layers // 2]
    top_full = [s["layer"] for s in stats_sorted if s["layer_type"] == "full_attn"]

    layer_sets: List[Tuple[str, List[int]]] = [
        ("blog_15_19", [15, 19]),
    ]
    if len(top_late) >= 2:
        pair_late = sorted(top_late[:2])
        if pair_late != [15, 19]:
            layer_sets.append((f"top_late_{pair_late[0]}_{pair_late[1]}", pair_late))
    if len(top_full) >= 2:
        pair_full = sorted(top_full[:2])
        if pair_full not in [ls[1] for ls in layer_sets]:
            layer_sets.append((f"top_full_{pair_full[0]}_{pair_full[1]}", pair_full))
    if len(top_layers) >= 2:
        pair_any = sorted(top_layers[:2])
        if pair_any not in [ls[1] for ls in layer_sets]:
            layer_sets.append((f"top_any_{pair_any[0]}_{pair_any[1]}", pair_any))
    if len(top_late) >= 3:
        tri_late = sorted(top_late[:3])
        layer_sets.append((f"top_late3_{'_'.join(map(str, tri_late))}", tri_late))

    # Build a crisp, budget-conscious sweep grid (targeting <= 0.016% first, plus slight variations)
    candidates: List[Dict[str, Any]] = []
    # Stage 1: Exact blog budget (k=64 cols on 2 layers => 131,072 weights = ~0.016%)
    for lname, lidx in layer_sets:
        k_val = 64 if len(lidx) == 2 else 42  # keep 3-layer edits at <= 0.016% too!
        for alpha in (0.8, 1.0, 1.5):
            candidates.append(
                {
                    "name": f"{lname}_k{k_val}_a{alpha}_r1_aw",
                    "layers": lidx,
                    "top_k_cols": k_val,
                    "alpha": alpha,
                    "rank": 1,
                    "col_selection": "act_weighted",
                }
            )

    # Snapshot all layers that might be touched once
    touched_union = sorted({li for c in candidates for li in c["layers"]})
    orig_snap = snapshot_layer_weights(model, touched_union)

    sweep_results: List[Dict[str, Any]] = []
    best_entry: Optional[Dict[str, Any]] = None
    best_key: Optional[Tuple[float, float, float, float]] = None

    sweep_dir = out_dir / "sweep_logs"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1 evaluation
    print(f"\n=== Track A Sweep Stage 1: {len(candidates)} candidates (<=0.016% target) on {len(val_items)} val problems ===")
    for cand in candidates:
        restore_layer_weights(model, orig_snap)
        patch_meta = apply_sparse_loop_patch(
            model,
            vectors,
            layer_indices=cand["layers"],
            top_k_cols=cand["top_k_cols"],
            alpha=cand["alpha"],
            rank=cand["rank"],
            col_selection=cand["col_selection"],
        )
        pct_text = 100.0 * patch_meta["nominal_changed_params"] / text_params
        res = evaluate_math_dataset(
            model,
            tokenizer,
            val_items,
            out_jsonl=sweep_dir / f"{cand['name']}.jsonl",
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            enable_thinking=enable_thinking,
            do_sample=False,
            tag=cand["name"],
            save_full_text=False,
        )
        entry = {
            **cand,
            "pct_of_text_params": round(pct_text, 6),
            "nominal_changed_params": patch_meta["nominal_changed_params"],
            "val_accuracy_pct": res["accuracy_pct"],
            "val_boxed_rate_pct": res["boxed_rate_pct"],
            "val_timeout_rate_pct": res["timeout_rate_pct"],
            "val_loop_rate_pct": res["loop_rate_pct"],
            "val_mean_tokens": res["mean_gen_tokens"],
            "val_think_close_rate_pct": res["think_close_rate_pct"],
        }
        sweep_results.append(entry)
        key = _candidate_score(res, pct_text)
        print(
            f"  [{cand['name']}] acc={res['accuracy_pct']:.1f}% "
            f"timeout={res['timeout_rate_pct']:.1f}% loop={res['loop_rate_pct']:.1f}% "
            f"tok={res['mean_gen_tokens']:.0f} edited={pct_text:.4f}%"
        )
        if best_key is None or key > best_key:
            best_key = key
            best_entry = entry

    # Stage 2: Fine-grained refinement around Stage-1 winner (rank, k, alpha, col_selection)
    assert best_entry is not None
    w_layers = best_entry["layers"]
    w_k = best_entry["top_k_cols"]
    refine_cands: List[Dict[str, Any]] = []
    for k_try in sorted({max(16, w_k // 2), w_k, min(96, int(w_k * 1.5))}):
        for alpha_try in (0.6, 1.0, 1.25, 2.0):
            for rank_try in (1, 2):
                for cs_try in ("act_weighted", "weight_only"):
                    cname = f"ref_{'_'.join(map(str, w_layers))}_k{k_try}_a{alpha_try}_r{rank_try}_{cs_try[:2]}"
                    if any(
                        r["layers"] == w_layers
                        and r["top_k_cols"] == k_try
                        and r["alpha"] == alpha_try
                        and r["rank"] == rank_try
                        and r["col_selection"] == cs_try
                        for r in sweep_results
                    ):
                        continue
                    # Prioritize compact refinement grid
                    if k_try != w_k and cs_try == "weight_only":
                        continue
                    if rank_try == 2 and alpha_try in (0.6, 2.0):
                        continue
                    refine_cands.append(
                        {
                            "name": cname,
                            "layers": w_layers,
                            "top_k_cols": k_try,
                            "alpha": alpha_try,
                            "rank": rank_try,
                            "col_selection": cs_try,
                        }
                    )

    print(f"\n=== Track A Sweep Stage 2: {len(refine_cands)} refinements around {best_entry['name']} ===")
    for cand in refine_cands:
        restore_layer_weights(model, orig_snap)
        patch_meta = apply_sparse_loop_patch(
            model,
            vectors,
            layer_indices=cand["layers"],
            top_k_cols=cand["top_k_cols"],
            alpha=cand["alpha"],
            rank=cand["rank"],
            col_selection=cand["col_selection"],
        )
        pct_text = 100.0 * patch_meta["nominal_changed_params"] / text_params
        res = evaluate_math_dataset(
            model,
            tokenizer,
            val_items,
            out_jsonl=sweep_dir / f"{cand['name']}.jsonl",
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            enable_thinking=enable_thinking,
            do_sample=False,
            tag=cand["name"],
            save_full_text=False,
        )
        entry = {
            **cand,
            "pct_of_text_params": round(pct_text, 6),
            "nominal_changed_params": patch_meta["nominal_changed_params"],
            "val_accuracy_pct": res["accuracy_pct"],
            "val_boxed_rate_pct": res["boxed_rate_pct"],
            "val_timeout_rate_pct": res["timeout_rate_pct"],
            "val_loop_rate_pct": res["loop_rate_pct"],
            "val_mean_tokens": res["mean_gen_tokens"],
            "val_think_close_rate_pct": res["think_close_rate_pct"],
        }
        sweep_results.append(entry)
        key = _candidate_score(res, pct_text)
        print(
            f"  [{cand['name']}] acc={res['accuracy_pct']:.1f}% "
            f"timeout={res['timeout_rate_pct']:.1f}% loop={res['loop_rate_pct']:.1f}% "
            f"tok={res['mean_gen_tokens']:.0f} edited={pct_text:.4f}%"
        )
        if best_key is None or key > best_key:
            best_key = key
            best_entry = entry

    # Also test exact "act_delta" and strong alpha=1.25 / 1.0 on layers [15, 19] with k=64 if not winner
    # Now apply winner cleanly & save exact diff safetensors
    restore_layer_weights(model, orig_snap)
    apply_sparse_loop_patch(
        model,
        vectors,
        layer_indices=best_entry["layers"],
        top_k_cols=best_entry["top_k_cols"],
        alpha=best_entry["alpha"],
        rank=best_entry["rank"],
        col_selection=best_entry["col_selection"],
    )
    patch_report = save_patch_diff(
        model,
        orig_snap,
        out_path=out_dir / "wsp_patch.safetensors",
        metadata={
            "winner_name": best_entry["name"],
            "layers": json.dumps(best_entry["layers"]),
            "top_k_cols": best_entry["top_k_cols"],
            "alpha": best_entry["alpha"],
            "rank": best_entry["rank"],
            "col_selection": best_entry["col_selection"],
            "gradients_used": 0,
        },
    )
    assert not patch_report["has_nan_or_inf"], "Patched weights contain NaN/Inf!"

    # Restore original weights before exiting so caller stays clean
    restore_layer_weights(model, orig_snap)

    sweep_results_sorted = sorted(
        sweep_results,
        key=lambda e: (
            e["val_accuracy_pct"],
            -e["val_timeout_rate_pct"],
            -e["val_loop_rate_pct"],
            -e["pct_of_text_params"],
        ),
        reverse=True,
    )
    payload = {
        "best": best_entry,
        "patch_integrity": patch_report,
        "num_candidates_tested": len(sweep_results),
        "val_size": len(val_items),
        "val_max_new_tokens": max_new_tokens,
        "ranked_results": sweep_results_sorted,
    }
    (out_dir / "wsp_sweep_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    free_cuda()
    return payload
