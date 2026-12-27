from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
sys.path.insert(0, str(ROOT))

from src.math_eval import (
    MATH_PROMPT_SUFFIX,
    assert_zero_leakage,
    extract_boxed_answer,
    load_math500,
    normalize_problem_key,
)


def _pick_best_verified_trace(row: dict, min_chars: int = 1200, max_chars: int = 7200) -> Optional[str]:
    gens = row.get("generations") or []
    corr = row.get("correctness_math_verify") or []
    fin = row.get("finish_reasons") or []
    comp = row.get("is_reasoning_complete") or []

    cands = []
    for i, g in enumerate(gens):
        if not isinstance(g, str) or "<think>" not in g or "</think>" not in g:
            continue
        is_ok = corr[i] if i < len(corr) else False
        is_stop = (fin[i] == "stop") if i < len(fin) else True
        is_comp = comp[i] if i < len(comp) else True
        if not (is_ok and is_stop and is_comp):
            continue
        L = len(g)
        if min_chars <= L <= max_chars:
            # Ensure final answer after </think> has \boxed{}
            after = g.split("</think>", 1)[1]
            if extract_boxed_answer(after) is not None:
                cands.append((L, g))
    if not cands:
        return None
    # Pick shortest verified complete reflective R1 trace (high info density, low rambling!)
    cands.sort(key=lambda x: x[0])
    return cands[0][1]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target_train = 1800
    target_val = 64
    max_tok_len = 2304
    min_tok_len = 450

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", trust_remote_code=False)
    math500 = load_math500(500)
    eval_keys = {normalize_problem_key(x["problem"]) for x in math500}
    seen_keys = set()

    print(f"Streaming open-r1/OpenR1-Math-220k for {target_train} train + {target_val} val verified R1 <think> traces...")
    ds = load_dataset("open-r1/OpenR1-Math-220k", split="train", streaming=True)

    kept = []
    scanned = 0
    for row in ds:
        scanned += 1
        prob = (row.get("problem") or "").strip()
        if not prob:
            continue
        k = normalize_problem_key(prob)
        if k in eval_keys or k in seen_keys:
            continue
        trace = _pick_best_verified_trace(row, min_chars=1200, max_chars=8200)
        if trace is None:
            continue

        # Verify exact token length fits cleanly in RTX 5060 bf16 LoRA budget
        think_part, ans_part = trace.split("</think>", 1)
        think_clean = think_part.replace("<think>", "").strip()
        ans_clean = ans_part.strip()
        assistant_msg = f"<think>\n{think_clean}\n</think>\n\n{ans_clean}"
        user_msg = prob + MATH_PROMPT_SUFFIX

        full_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}, {"role": "assistant", "content": assistant_msg}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=True,
        )
        tok_len = len(tokenizer(full_str, add_special_tokens=False)["input_ids"])
        if not (min_tok_len <= tok_len <= max_tok_len):
            continue

        ans_boxed = extract_boxed_answer(ans_clean)
        if not ans_boxed:
            continue

        seen_keys.add(k)
        kept.append(
            {
                "problem": prob,
                "assistant": assistant_msg,
                "answer": ans_boxed,
                "source": row.get("source", "openr1"),
                "problem_type": row.get("problem_type", "math"),
                "tok_len": tok_len,
            }
        )
        if len(kept) % 200 == 0:
            print(f"  kept {len(kept)}/{target_train + target_val} (scanned={scanned}, last_tok={tok_len}, src={row.get('source')})")
        if len(kept) >= target_train + target_val:
            break

    assert len(kept) >= 800, f"Too few kept traces: {len(kept)}"
    assert_zero_leakage(math500, kept, label="OpenR1-Math-220k")

    # Deterministic split into train & val
    val_items = kept[:target_val]
    train_items = kept[target_val:]
    train_path = DATA_DIR / "openr1_longcot_train.jsonl"
    val_path = DATA_DIR / "openr1_longcot_val.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for r in val_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mean_tok = sum(r["tok_len"] for r in train_items) / len(train_items)
    from collections import Counter
    srcs = Counter(r["source"] for r in train_items)
    ptypes = Counter(r["problem_type"] for r in train_items)
    print(f"\nDONE! Saved train={len(train_items)} ({train_path}), val={len(val_items)} ({val_path})")
    print(f"Mean token length: {mean_tok:.1f} | Sources: {dict(srcs)} | Types: {dict(ptypes)}")
    print(f"Sample check (has single <think>): open={train_items[0]['assistant'].count('<think>')} close={train_items[0]['assistant'].count('</think>')}")


if __name__ == "__main__":
    main()
