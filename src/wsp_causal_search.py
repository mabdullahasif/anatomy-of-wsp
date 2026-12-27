from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

from src.math_eval import evaluate_math_dataset, format_math_prompt, load_disjoint_math_pool, load_math500
from src.model_utils import (
    count_text_backbone_params,
    free_cuda,
    get_decoder_layers,
    get_layer_mlp_down,
    load_model_and_tokenizer,
    restore_layer_weights,
    save_patch_diff,
    snapshot_layer_weights,
)


def apply_op(
    model,
    vecs: Dict[str, torch.Tensor],
    op_type: str,
    layers_idx: List[int],
    k_cols: int,
    alpha: float,
    rank: int = 1,
) -> int:
    layers, _ = get_decoder_layers(model)
    d_lm_close = vecs["d_lm_close"]
    changed = 0
    with torch.no_grad():
        for li in layers_idx:
            mod, _ = get_layer_mlp_down(layers[li])
            W = mod.weight
            Wf = W.detach().float()
            dev = W.device
            d_close = d_lm_close.to(dev)

            if op_type in ("proj_v_res", "proj_v_mlp", "proj_v_wait", "proj_d_lm"):
                if op_type == "proj_v_res":
                    v = vecs[f"layer_{li}.v_loop_res"].to(dev)
                elif op_type == "proj_v_mlp":
                    v = vecs[f"layer_{li}.v_loop_mlp"].to(dev)
                elif op_type == "proj_v_wait":
                    v = vecs.get(f"layer_{li}.v_wait_mlp", vecs[f"layer_{li}.v_loop_mlp"]).to(dev)
                else:
                    v = d_close
                v = v / max(v.norm().item(), 1e-8)
                proj = v @ Wf  # [in_features]
                in_m = vecs[f"layer_{li}.in_mean_loop"].to(dev)
                score = proj.abs() * in_m
                cols = torch.arange(Wf.shape[1], device=dev) if k_cols >= Wf.shape[1] else torch.topk(score, k=k_cols).indices
                Wnew = Wf.clone()
                Wnew[:, cols] = Wf[:, cols] - alpha * torch.outer(v, proj[cols])
                W.copy_(Wnew.to(W.dtype))
                changed += int(cols.numel() * W.shape[0])

            elif op_type == "proj_v_res_delta":
                # Select neurons that fire MORE in loops than in </think>, remove v_loop_res component
                v = vecs[f"layer_{li}.v_loop_res"].to(dev)
                v = v / max(v.norm().item(), 1e-8)
                proj = v @ Wf
                in_d = vecs[f"layer_{li}.in_delta"].to(dev).clamp(min=0.0)
                score = proj.abs() * (in_d + 1e-3)
                cols = torch.topk(score, k=min(k_cols, Wf.shape[1])).indices
                Wnew = Wf.clone()
                Wnew[:, cols] = Wf[:, cols] - alpha * torch.outer(v, proj[cols])
                W.copy_(Wnew.to(W.dtype))
                changed += int(cols.numel() * W.shape[0])

            elif op_type == "zero_wait_cols":
                # Neurons most aligned with (Wait - </think>) * loop activation
                in_m = vecs[f"layer_{li}.in_mean_loop"].to(dev)
                align = (-d_close @ Wf) * in_m
                cols = torch.topk(align, k=min(k_cols, Wf.shape[1])).indices
                Wnew = Wf.clone()
                Wnew[:, cols] = Wf[:, cols] * (1.0 - alpha)
                W.copy_(Wnew.to(W.dtype))
                changed += int(cols.numel() * W.shape[0])

            elif op_type == "swap_wait_close":
                # Half cols: suppress Wait-promoting; half cols: amplify </think>-promoting
                half = max(1, k_cols // 2)
                in_m = vecs[f"layer_{li}.in_mean_loop"].to(dev)
                wait_score = (-d_close @ Wf) * in_m
                close_score = (d_close @ Wf)
                w_cols = torch.topk(wait_score, k=half).indices
                c_cols = torch.topk(close_score, k=half).indices
                Wnew = Wf.clone()
                Wnew[:, w_cols] = Wf[:, w_cols] * max(0.0, 1.0 - alpha)
                Wnew[:, c_cols] = Wf[:, c_cols] * (1.0 + alpha)
                W.copy_(Wnew.to(W.dtype))
                changed += int((len(w_cols) + len(c_cols)) * W.shape[0])

            elif op_type == "rank1_flip_res":
                # Not just subtract: push projection slightly toward </think> (-alpha * proj) where alpha > 1
                # Wait: also allow direct rank-1 shift adding beta * (-v_res) on top active loop cols!
                v_src = vecs[f"layer_{li}.v_loop_mlp"].to(dev)
                v_src = v_src / max(v_src.norm().item(), 1e-8)
                v_dst = -vecs[f"layer_{li}.v_loop_res"].to(dev)
                v_dst = v_dst / max(v_dst.norm().item(), 1e-8)
                in_d = vecs[f"layer_{li}.in_delta"].to(dev).clamp(min=0.0)
                score = (v_src @ Wf).abs() * (in_d + 1e-3)
                cols = torch.topk(score, k=min(k_cols, Wf.shape[1])).indices
                Wnew = Wf.clone()
                col_norms = Wf[:, cols].norm(dim=0).clamp(min=1e-4)
                # Tilt active loop-firing neurons slightly toward productive closure direction
                Wnew[:, cols] = Wf[:, cols] + alpha * torch.outer(v_dst, col_norms)
                W.copy_(Wnew.to(W.dtype))
                changed += int(cols.numel() * W.shape[0])

            elif op_type == "scale_loop_cols":
                # Directly damp top-k neurons that fire hardest during loops vs clean closure
                in_d = vecs[f"layer_{li}.in_delta"].to(dev)
                cols = torch.topk(in_d, k=min(k_cols, Wf.shape[1])).indices
                Wnew = Wf.clone()
                Wnew[:, cols] = Wf[:, cols] * (1.0 - alpha)
                W.copy_(Wnew.to(W.dtype))
                changed += int(cols.numel() * W.shape[0])

            else:
                raise ValueError(op_type)
    return changed


@torch.inference_mode()
def quick_logit_shift(
    model,
    loop_batches: List[torch.Tensor],
    think_close_id: int,
    wait_ids: List[int],
) -> Tuple[float, float, float]:
    """Measure mean (logit[</think>], logit[Wait], delta = </think> - Wait) at looping ends."""
    c_vals, w_vals = [], []
    for ids in loop_batches:
        logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        c_vals.append(float(logits[think_close_id].item()))
        w_vals.append(float(logits[wait_ids].mean().item()))
    cm = sum(c_vals) / len(c_vals)
    wm = sum(w_vals) / len(w_vals)
    return cm, wm, cm - wm


def main() -> None:
    model, tokenizer, info = load_model_and_tokenizer()
    total_params = info["total_params"]
    text_params = count_text_backbone_params(model)
    vecs = torch.load(OUT_DIR / "causal_loop_vectors.pt", map_location="cpu", weights_only=True)

    think_close_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    wait_ids = sorted(
        {
            tokenizer.encode(w, add_special_tokens=False)[0]
            for w in ("Wait", " Wait", "Hmm", " Hmm", "Alternatively", " Alternatively")
            if tokenizer.encode(w, add_special_tokens=False)
        }
    )

    val_rows = [
        json.loads(l)
        for l in (OUT_DIR / "eval_val_baseline.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    # Build 12 compact looping contexts (prompt + last 256 tokens of verbatim loop) for ultra-fast causal screening
    loop_batches = []
    for rec in val_rows[:12]:
        p_ids = tokenizer(format_math_prompt(tokenizer, rec["problem"], enable_thinking=True), add_special_tokens=False)["input_ids"]
        r_ids = tokenizer(rec["response"], add_special_tokens=False)["input_ids"]
        ids = p_ids + r_ids[-min(256, len(r_ids)) :]
        loop_batches.append(torch.tensor([ids], device=model.device, dtype=torch.long))

    base_c, base_w, base_d = quick_logit_shift(model, loop_batches, think_close_id, wait_ids)
    print(f"BASE looping logits: </think>={base_c:.2f}, Wait={base_w:.2f}, margin(close-Wait)={base_d:.2f}")

    # Test a rich menu of 0-grad causal operators (strictly <= 0.017% budget!)
    screen_specs = [
        # (name, op_type, layers, k_cols, alpha)
        ("15_19_proj_vres_k64_a1.0", "proj_v_res", [15, 19], 64, 1.0),
        ("15_19_proj_vres_k64_a1.5", "proj_v_res", [15, 19], 64, 1.5),
        ("15_19_proj_vres_delta_k64_a1.0", "proj_v_res_delta", [15, 19], 64, 1.0),
        ("15_19_proj_vwait_k64_a1.0", "proj_v_wait", [15, 19], 64, 1.0),
        ("15_19_proj_dlm_k64_a1.5", "proj_d_lm", [15, 19], 64, 1.5),
        ("15_19_zero_wait_k64_a1.0", "zero_wait_cols", [15, 19], 64, 1.0),
        ("15_19_swap_wc_k64_a1.0", "swap_wait_close", [15, 19], 64, 1.0),
        ("15_19_scale_loop_k64_a1.0", "scale_loop_cols", [15, 19], 64, 1.0),
        ("15_19_flip_res_k64_a0.15", "rank1_flip_res", [15, 19], 64, 0.15),
        ("15_19_flip_res_k64_a0.30", "rank1_flip_res", [15, 19], 64, 0.30),
        ("15_19_flip_res_k64_a0.50", "rank1_flip_res", [15, 19], 64, 0.50),
        ("14_22_scale_loop_k64_a1.0", "scale_loop_cols", [14, 22], 64, 1.0),
        ("14_22_flip_res_k64_a0.20", "rank1_flip_res", [14, 22], 64, 0.20),
        ("22_23_zero_wait_k64_a1.0", "zero_wait_cols", [22, 23], 64, 1.0),
        ("22_23_swap_wc_k64_a1.0", "swap_wait_close", [22, 23], 64, 1.0),
        ("22_23_flip_res_k64_a0.15", "rank1_flip_res", [22, 23], 64, 0.15),
        ("10_14_scale_loop_k64_a1.0", "scale_loop_cols", [10, 14], 64, 1.0),
        ("15_19_23_flip_k42_a0.20", "rank1_flip_res", [15, 19, 23], 42, 0.20),
        ("15_19_proj_vres_k64_a2.0", "proj_v_res", [15, 19], 64, 2.0),
        ("15_19_proj_vmlp_k64_a1.5", "proj_v_mlp", [15, 19], 64, 1.5),
        ("15_19_scale_loop_k64_a0.5", "scale_loop_cols", [15, 19], 64, 0.5),
        ("19_22_flip_res_k64_a0.20", "rank1_flip_res", [19, 22], 64, 0.20),
        ("15_19_flip_res_k64_a0.08", "rank1_flip_res", [15, 19], 64, 0.08),
        ("15_19_swap_wc_k64_a0.6", "swap_wait_close", [15, 19], 64, 0.6),
    ]

    all_layers = sorted({li for s in screen_specs for li in s[2]})
    orig_snap = snapshot_layer_weights(model, all_layers)

    print("\n=== Ultra-Fast 0-Grad Causal Logit-Margin Screen (24 patches, <=0.016% weights) ===")
    screened = []
    for name, op, lidx, k, alpha in screen_specs:
        restore_layer_weights(model, orig_snap)
        n_chg = apply_op(model, vecs, op, lidx, k, alpha)
        c, w, d = quick_logit_shift(model, loop_batches, think_close_id, wait_ids)
        pct = 100.0 * n_chg / total_params
        print(f"  {name:32s} | </t>={c:6.2f} ({c-base_c:+.2f}) | Wait={w:6.2f} ({w-base_w:+.2f}) | margin_Δ={d-base_d:+.2f} | edit={pct:.4f}%")
        screened.append({
            "name": name, "op": op, "layers": lidx, "k_cols": k, "alpha": alpha,
            "changed_params": n_chg, "pct_total": round(pct, 5),
            "close_logit": round(c, 3), "wait_logit": round(w, 3),
            "margin_shift": round(d - base_d, 3),
        })

    # Pick diverse top candidates: top 5 by margin_shift + best proj_v_res + best scale_loop + best flip_res
    ranked = sorted(screened, key=lambda x: x["margin_shift"], reverse=True)
    chosen_names = []
    for r in ranked:
        if r["name"] not in chosen_names and len(chosen_names) < 5:
            chosen_names.append(r["name"])
    for must in ("15_19_proj_vres_k64_a1.5", "15_19_scale_loop_k64_a1.0", "15_19_swap_wc_k64_a1.0", "15_19_flip_res_k64_a0.15"):
        if must not in chosen_names:
            chosen_names.append(must)

    math500 = load_math500()
    val_items, _, _ = load_disjoint_math_pool(math500, val_size=48, train_size=50)
    gen_items = val_items[:16]  # fast generation eval on 16 disjoint val problems

    print(f"\n=== Real Generation Test on {len(gen_items)} Disjoint Val Problems (max_tok=1536, bs=16) ===")
    gen_dir = OUT_DIR / "causal_gen_logs"
    gen_dir.mkdir(parents=True, exist_ok=True)
    gen_results = []
    for cname in chosen_names:
        spec = next(s for s in screened if s["name"] == cname)
        restore_layer_weights(model, orig_snap)
        free_cuda()
        apply_op(model, vecs, spec["op"], spec["layers"], spec["k_cols"], spec["alpha"])
        res = evaluate_math_dataset(
            model, tokenizer, gen_items,
            out_jsonl=gen_dir / f"{cname}.jsonl",
            max_new_tokens=1536, batch_size=16,
            enable_thinking=True, do_sample=False,
            tag=cname, save_full_text=True,
        )
        rec = {
            **spec,
            "acc_pct": res["accuracy_pct"],
            "boxed_pct": res["boxed_rate_pct"],
            "timeout_pct": res["timeout_rate_pct"],
            "loop_pct": res["loop_rate_pct"],
            "think_close_pct": res["think_close_rate_pct"],
            "mean_tokens": res["mean_gen_tokens"],
            "wall_sec": res["wall_sec"],
        }
        gen_results.append(rec)
        print(
            f"  >> {cname:32s} | acc={rec['acc_pct']:5.1f}% | box={rec['boxed_pct']:5.1f}% | "
            f"t/o={rec['timeout_pct']:5.1f}% | loop={rec['loop_pct']:5.1f}% | "
            f"</t>={rec['think_close_pct']:5.1f}% | tok={rec['mean_tokens']:6.0f} ({rec['wall_sec']:.0f}s)"
        )
        (OUT_DIR / "causal_search_results.json").write_text(
            json.dumps({"screened": screened, "gen_results": gen_results}, indent=2), encoding="utf-8"
        )

    restore_layer_weights(model, orig_snap)
    print("\nDONE! Saved outputs/causal_search_results.json")


if __name__ == "__main__":
    main()
