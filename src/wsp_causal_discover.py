from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

from src.math_eval import (
    format_math_prompt,
    load_disjoint_math_pool,
    load_math500,
)
from src.model_utils import (
    free_cuda,
    get_decoder_layers,
    get_layer_mlp_down,
    load_model_and_tokenizer,
)


@torch.no_grad()
def main() -> None:
    model, tokenizer, info = load_model_and_tokenizer()
    layers, _ = get_decoder_layers(model)
    num_layers = len(layers)

    math500 = load_math500()
    val_items, _, pool_src = load_disjoint_math_pool(math500, val_size=48, train_size=50)
    print(f"Loaded {len(val_items)} disjoint val_tune solutions from {pool_src} (zero overlap with MATH-500).")

    # Load model's own looping traces on val_tune
    val_rows = [
        json.loads(l)
        for l in (OUT_DIR / "eval_val_baseline.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    think_close_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    wait_ids = sorted(
        {
            tokenizer.encode(w, add_special_tokens=False)[0]
            for w in ("Wait", " Wait", "Hmm", " Hmm", "Alternatively", " Alternatively")
            if tokenizer.encode(w, add_special_tokens=False)
        }
    )
    print(f"think_close_id={think_close_id} | wait_ids={[(i, tokenizer.decode([i])) for i in wait_ids]}")

    # Capture MLP down_proj output AND input AND residual stream output at target positions
    loop_res: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    close_res: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    loop_down_out: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    close_down_out: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    wait_tok_down_out: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    in_sum_loop: List[torch.Tensor | None] = [None] * num_layers
    in_sum_close: List[torch.Tensor | None] = [None] * num_layers
    n_in_loop = [0] * num_layers
    n_in_close = [0] * num_layers

    mode = {"kind": "", "idx": []}
    handles = []

    def make_layer_hook(li: int):
        def hook(mod, inp, out):
            if not mode["idx"]:
                return
            h = out[0] if isinstance(out, tuple) else out
            idx_t = torch.tensor(mode["idx"], device=h.device, dtype=torch.long)
            vec = h[0, idx_t].detach().float().cpu()
            if mode["kind"] == "loop":
                loop_res[li].append(vec)
            elif mode["kind"] == "close":
                close_res[li].append(vec)
        return hook

    def make_down_hook(li: int):
        def hook(mod, inp, out):
            if not mode["idx"]:
                return
            idx_t = torch.tensor(mode["idx"], device=out.device, dtype=torch.long)
            h_out = out[0, idx_t].detach().float().cpu()
            h_in = inp[0][0, idx_t].detach().float()
            if mode["kind"] == "loop":
                loop_down_out[li].append(h_out)
                m = h_in.abs().sum(dim=0).cpu()
                in_sum_loop[li] = m if in_sum_loop[li] is None else (in_sum_loop[li] + m)
                n_in_loop[li] += len(mode["idx"])
            elif mode["kind"] == "wait":
                wait_tok_down_out[li].append(h_out)
            elif mode["kind"] == "close":
                close_down_out[li].append(h_out)
                m = h_in.abs().sum(dim=0).cpu()
                in_sum_close[li] = m if in_sum_close[li] is None else (in_sum_close[li] + m)
                n_in_close[li] += len(mode["idx"])
        return hook

    for li in range(num_layers):
        handles.append(layers[li].register_forward_hook(make_layer_hook(li)))
        down_mod, _ = get_layer_mlp_down(layers[li])
        handles.append(down_mod.register_forward_hook(make_down_hook(li)))

    try:
        # 1. Looping positions + exact pre-"Wait" positions from the model's own looping val traces
        for rec in tqdm(val_rows[:40], desc="Pass 1: Looping & Wait states", unit="trace"):
            p_str = format_math_prompt(tokenizer, rec["problem"], enable_thinking=True)
            r_str = rec.get("response", "")
            p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
            r_ids = tokenizer(r_str, add_special_tokens=False)["input_ids"]
            if len(r_ids) < 64:
                continue
            # Use last 768 tokens of looping trace (where verbatim loops live!)
            tail = r_ids[-min(768, len(r_ids)) :]
            full = p_ids + tail
            off = len(p_ids)
            # Sample 12 tail loop positions evenly
            t_len = len(tail)
            loop_pos = [off + int(x) for x in np.linspace(max(0, t_len // 3), t_len - 1, 12, dtype=int)]
            mode["kind"] = "loop"
            mode["idx"] = loop_pos
            model(input_ids=torch.tensor([full], device=model.device), use_cache=False)

            # Positions immediately BEFORE emitting Wait / Hmm / Alternatively
            wait_pos = [off + i - 1 for i in range(1, len(tail)) if tail[i] in wait_ids][:12]
            if wait_pos:
                mode["kind"] = "wait"
                mode["idx"] = wait_pos
                model(input_ids=torch.tensor([full], device=model.device), use_cache=False)

        # 2. Clean productive & </think> closing states from disjoint val_tune reference solutions
        for it in tqdm(val_items[:40], desc="Pass 2: Clean & </think> states", unit="sol"):
            p_str = format_math_prompt(tokenizer, it["problem"], enable_thinking=True)
            sol_str = it["solution"].strip()
            ans_str = str(it["answer"]).strip()
            full_str = p_str + sol_str + "\n</think>\n\nTherefore, the final answer is $\\boxed{" + ans_str + "}$."
            p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
            if len(f_ids) > 1792:
                continue
            # Find exact position predicting </think> (token right before </think>) + final 8 reasoning tokens
            close_pos = []
            for i in range(len(p_ids), len(f_ids)):
                if f_ids[i] == think_close_id:
                    start = max(len(p_ids), i - 6)
                    close_pos.extend(range(start, i))
                    break
            if not close_pos:
                continue
            mode["kind"] = "close"
            mode["idx"] = close_pos
            model(input_ids=torch.tensor([f_ids], device=model.device), use_cache=False)
    finally:
        for h in handles:
            h.remove()

    # Check lm_head alignment of wait vs </think> direction
    lm = model.get_output_embeddings().weight.detach().float().cpu()
    d_lm_close = lm[think_close_id] - lm[wait_ids].mean(dim=0)
    d_lm_close = d_lm_close / d_lm_close.norm()

    vectors: Dict[str, torch.Tensor] = {
        "d_lm_close": d_lm_close,
        "lm_think_close": (lm[think_close_id] / lm[think_close_id].norm()),
        "lm_wait_mean": (lm[wait_ids].mean(dim=0) / lm[wait_ids].mean(dim=0).norm()),
    }

    stats = []
    print("\n=== Causal Loop-vs-Close Analysis (0-grad, REAL </think> states!) ===")
    print(f"{'L':>3} {'Type':>11} {'res_d':>7} {'res_AUC':>7} {'mlp_d':>7} {'mlp_AUC':>7} {'cos(lm_cls)':>11} {'WaitTok_N':>9}")
    for li in range(num_layers):
        H_lr = torch.cat(loop_res[li], dim=0)
        H_cr = torch.cat(close_res[li], dim=0)
        diff_r = H_lr.mean(0) - H_cr.mean(0)
        vr = diff_r / max(diff_r.norm().item(), 1e-8)

        H_lm = torch.cat(loop_down_out[li], dim=0)
        H_cm = torch.cat(close_down_out[li], dim=0)
        diff_m = H_lm.mean(0) - H_cm.mean(0)
        vm = diff_m / max(diff_m.norm().item(), 1e-8)

        # Wait-token-specific direction if collected
        n_wait = sum(t.shape[0] for t in wait_tok_down_out[li])
        if n_wait >= 8:
            H_wm = torch.cat(wait_tok_down_out[li], dim=0)
            diff_w = H_wm.mean(0) - H_cm.mean(0)
            vw = diff_w / max(diff_w.norm().item(), 1e-8)
            vectors[f"layer_{li}.v_wait_mlp"] = vw

        def sep(Ha, Hb, v):
            sa, sb = (Ha @ v).numpy(), (Hb @ v).numpy()
            y = np.concatenate([np.ones(len(sa)), np.zeros(len(sb))])
            auc = float(roc_auc_score(y, np.concatenate([sa, sb])))
            d = float((sa.mean() - sb.mean()) / np.sqrt(0.5 * (sa.var() + sb.var()) + 1e-8))
            return d, auc

        rd, rauc = sep(H_lr, H_cr, vr)
        md, mauc = sep(H_lm, H_cm, vm)
        cos_lm = float(-(vr @ d_lm_close).item())  # positive if vr suppresses </think> / promotes Wait

        mean_in_l = in_sum_loop[li] / max(n_in_loop[li], 1)
        mean_in_c = in_sum_close[li] / max(n_in_close[li], 1)

        vectors[f"layer_{li}.v_loop_res"] = vr
        vectors[f"layer_{li}.v_loop_mlp"] = vm
        vectors[f"layer_{li}.diff_res_norm"] = torch.tensor(float(diff_r.norm().item()))
        vectors[f"layer_{li}.diff_mlp_norm"] = torch.tensor(float(diff_m.norm().item()))
        vectors[f"layer_{li}.in_mean_loop"] = mean_in_l
        vectors[f"layer_{li}.in_delta"] = mean_in_l - mean_in_c

        lt = "linear_attn" if hasattr(layers[li], "linear_attn") else "full_attn"
        mark = "  <-- blog" if li in (15, 19) else ""
        print(f"{li:>3} {lt:>11} {rd:>7.2f} {rauc:>7.3f} {md:>7.2f} {mauc:>7.3f} {cos_lm:>11.3f} {n_wait:>9}{mark}")
        stats.append({
            "layer": li, "type": lt,
            "res_cohen_d": round(rd, 3), "res_auroc": round(rauc, 3),
            "mlp_cohen_d": round(md, 3), "mlp_auroc": round(mauc, 3),
            "cos_suppress_close": round(cos_lm, 4),
            "diff_res_norm": round(float(diff_r.norm().item()), 3),
            "diff_mlp_norm": round(float(diff_m.norm().item()), 3),
            "n_wait_tokens": int(n_wait),
        })

    # Inspect direct neuron alignment with (lm_wait - lm_think_close) in layers 15 & 19!
    print("\n=== Top Direct Wait-vs-</think> Neurons in Layers 15 & 19 mlp.down_proj ===")
    for li in (15, 19, 22, 23):
        W = get_layer_mlp_down(layers[li])[0].weight.detach().float().cpu()
        # Score = dot(col, lm_wait - lm_close)
        align = -d_lm_close @ W  # positive means neuron promotes Wait over </think>
        topv, topi = torch.topk(align, 6)
        botv, boti = torch.topk(-align, 6)
        print(f"L{li} Wait-promoting cols: {list(zip(topi.tolist(), [round(x,3) for x in topv.tolist()]))}")
        print(f"L{li} Close-promoting cols: {list(zip(boti.tolist(), [round(-x,3) for x in botv.tolist()]))}")

    torch.save(vectors, str(OUT_DIR / "causal_loop_vectors.pt"))
    (OUT_DIR / "causal_loop_discovery.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    free_cuda()
    print(f"\nSaved: {OUT_DIR / 'causal_loop_vectors.pt'} & causal_loop_discovery.json")


if __name__ == "__main__":
    main()
