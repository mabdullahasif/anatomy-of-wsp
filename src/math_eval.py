from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from tqdm import tqdm

MATH500_DATASET = "HuggingFaceH4/MATH-500"
MATH_PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."

# Candidate disjoint training datasets (MATH train split mirrors + GSM8K fallback)
MATH_TRAIN_CANDIDATES = [
    ("EleutherAI/hendrycks_math", ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"], "train"),
    ("qwedsacf/competition_math", [None], "train"),
    ("hendrycks/competition_math", [None], "train"),
    ("lighteval/MATH", ["all"], "train"),
]


def normalize_problem_key(text: str) -> str:
    """Canonical hash key for strict zero-leakage deduplication."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def assert_zero_leakage(
    eval_items: List[Dict[str, Any]],
    other_items: List[Dict[str, Any]],
    label: str = "val/train",
) -> None:
    eval_keys = {normalize_problem_key(x["problem"]) for x in eval_items}
    other_keys = {normalize_problem_key(x["problem"]) for x in other_items}
    overlap = eval_keys & other_keys
    if overlap:
        raise AssertionError(
            f"DATA LEAKAGE DETECTED between MATH-500 and {label}: {len(overlap)} overlapping problems!"
        )


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract the last \\boxed{...} (or \\fbox{...}) expression handling nested braces."""
    if not text:
        return None
    matches: List[str] = []
    for macro in (r"\boxed", r"\fbox"):
        start = 0
        while True:
            idx = text.find(macro, start)
            if idx == -1:
                break
            pos = idx + len(macro)
            # Skip optional whitespace
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos < len(text) and text[pos] == "{":
                depth = 0
                begin = pos + 1
                while pos < len(text):
                    ch = text[pos]
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            matches.append(text[begin:pos].strip())
                            break
                    pos += 1
                start = pos + 1
            else:
                start = idx + len(macro)
    if not matches:
        return None
    return matches[-1]


def _strip_latex_wrappers(s: str) -> str:
    if s is None:
        return ""
    s = s.strip()
    # Remove outer $ delimiters
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\!", "").replace(r"\,", "").replace(r"\;", "").replace(r"\:", "")
    s = s.replace(r"\ ", " ").replace("~", " ")
    s = s.replace(r"\$", "").replace("%", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace(r"\pi", "pi")
    s = s.replace(r"^\circ", "").replace(r"\circ", "").replace("°", "")
    # Unwrap simple \text{...}, \mathrm{...}, \mathbf{...}
    for cmd in ("text", "mathrm", "mathbf", "mathit", "textbf"):
        s = re.sub(rf"\\{cmd}\{{([^{{}}]*)\}}", r"\1", s)
    # Remove trailing periods or units if trivial
    s = s.strip().rstrip(".")
    # Normalize \frac{a}{b} or \frac ab to (a)/(b) for fallback
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    return s.strip()


def _latex_to_sympy_str(s: str) -> str:
    s = _strip_latex_wrappers(s)
    # Convert nested \frac{num}{den} iteratively (inside-out)
    frac_pat = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    for _ in range(6):
        ns = frac_pat.sub(r"((\1)/(\2))", s)
        if ns == s:
            break
        s = ns
    # Convert \sqrt{x} and \sqrt[n]{x}
    s = re.sub(r"\\sqrt\[([^{}\]]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
    sqrt_pat = re.compile(r"\\sqrt\{([^{}]+)\}")
    for _ in range(6):
        ns = sqrt_pat.sub(r"(sqrt(\1))", s)
        if ns == s:
            break
        s = ns
    # Handle exponents
    s = s.replace("^", "**")
    # Convert braces to parens
    s = s.replace("{", "(").replace("}", ")")
    # Replace common math functions
    s = s.replace(r"\ln", "log").replace(r"\log", "log")
    s = s.replace(r"\sin", "sin").replace(r"\cos", "cos").replace(r"\tan", "tan")
    s = s.replace(r"\infty", "oo")
    # Implicit multiplication like 2pi -> 2*pi, 2sqrt(3) -> 2*sqrt(3), 2(x) -> 2*(x), )( -> )*(
    s = re.sub(r"(\d)(pi|sqrt|log|sin|cos|tan|[a-zA-Z]\b)", r"\1*\2", s)
    s = re.sub(r"(\d)\(", r"\1*(", s)
    s = re.sub(r"\)\(", r")*(", s)
    s = re.sub(r"\)([0-9a-zA-Z])", r")*\1", s)
    # Remove thousands commas inside numbers like 1,000 -> 1000 (keep tuple commas!)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s.strip()


def _try_parse_sympy(expr_str: str):
    import sympy as sp

    # Skip overly complex strings to avoid slowdowns
    if not expr_str or len(expr_str) > 160:
        return None
    if any(ch in expr_str for ch in ["\\", "=", ";", ":"]):
        return None
    try:
        local_dict = {"pi": sp.pi, "e": sp.E, "i": sp.I, "sqrt": sp.sqrt, "oo": sp.oo}
        return sp.sympify(expr_str, locals=local_dict)
    except Exception:
        return None


def _compare_single(pred: str, gold: str) -> bool:
    np = _strip_latex_wrappers(pred)
    ng = _strip_latex_wrappers(gold)
    if not np or not ng:
        return False

    # 1. Exact case-insensitive whitespace-collapsed match
    cp = re.sub(r"\s+", "", np).lower()
    cg = re.sub(r"\s+", "", ng).lower()
    if cp == cg:
        return True

    # 2. Tuple / list coordinate match: (a, b) vs (a,b)
    if (
        cp.startswith("(") and cp.endswith(")")
        and cg.startswith("(") and cg.endswith(")")
        and "," in cp and "," in cg
    ):
        parts_p = [x.strip() for x in np[1:-1].split(",")]
        parts_g = [x.strip() for x in ng[1:-1].split(",")]
        if len(parts_p) == len(parts_g):
            return all(_compare_single(a, b) for a, b in zip(parts_p, parts_g))

    # 3. Direct numeric comparison (including 1,000 -> 1000)
    def _to_float(x: str) -> Optional[float]:
        xx = x.replace(",", "").strip()
        if re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", xx):
            try:
                return float(xx)
            except Exception:
                return None
        return None

    fp, fg = _to_float(cp), _to_float(cg)
    if fp is not None and fg is not None:
        return math.isclose(fp, fg, rel_tol=1e-6, abs_tol=1e-6)

    # 4. SymPy symbolic & numeric equivalence
    import sympy as sp

    sp_p = _try_parse_sympy(_latex_to_sympy_str(pred))
    sp_g = _try_parse_sympy(_latex_to_sympy_str(gold))
    if sp_p is not None and sp_g is not None:
        try:
            if sp_p == sp_g:
                return True
            diff = sp.simplify(sp_p - sp_g)
            if diff == 0:
                return True
        except Exception:
            pass
        try:
            vp = complex(sp_p.evalf())
            vg = complex(sp_g.evalf())
            if (
                math.isfinite(vp.real) and math.isfinite(vp.imag)
                and math.isfinite(vg.real) and math.isfinite(vg.imag)
            ):
                if (
                    math.isclose(vp.real, vg.real, rel_tol=1e-5, abs_tol=1e-5)
                    and math.isclose(vp.imag, vg.imag, rel_tol=1e-5, abs_tol=1e-5)
                ):
                    return True
        except Exception:
            pass

    return False


def grade_math_answer(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    return _compare_single(pred, gold)


def detect_repetition_loop(text: str, ngram_n: int = 10, min_repeats: int = 3) -> Dict[str, Any]:
    """Detect repetitive thinking loops via repeated word n-grams and sentence blocks."""
    words = text.split()
    if len(words) < ngram_n * min_repeats:
        return {
            "is_loop": False,
            "max_ngram_repeat": 1,
            "unique_ngram_ratio": 1.0,
            "has_think_open": "<think>" in text,
            "has_think_close": "</think>" in text,
        }

    ngrams = [tuple(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1)]
    counts = Counter(ngrams)
    max_rep = max(counts.values()) if counts else 1
    unique_ratio = len(counts) / max(len(ngrams), 1)

    # Also check repeated tail characters (handles degenerate token spam)
    tail = text[-400:]
    tail_loop = False
    if len(tail) >= 200:
        half = tail[-100:]
        if tail.count(half) >= 2:
            tail_loop = True

    is_loop = (max_rep >= min_repeats) or (unique_ratio < 0.55) or tail_loop
    return {
        "is_loop": bool(is_loop),
        "max_ngram_repeat": int(max_rep),
        "unique_ngram_ratio": round(float(unique_ratio), 4),
        "has_think_open": "<think>" in text,
        "has_think_close": "</think>" in text,
    }


def load_math500(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    ds = load_dataset(MATH500_DATASET, split="test")
    items: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds):
        items.append(
            {
                "id": row.get("unique_id", f"math500_{idx}"),
                "problem": row["problem"],
                "answer": str(row["answer"]),
                "subject": row.get("subject", "unknown"),
                "level": int(row.get("level", 0) or 0),
                "solution": row.get("solution", ""),
            }
        )
    if limit is not None:
        items = items[:limit]
    return items


def load_disjoint_math_pool(
    math500_items: List[Dict[str, Any]],
    val_size: int = 60,
    train_size: int = 2400,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Load disjoint MATH train problems (zero overlap with MATH-500) for Track A tuning & Track B LoRA."""
    import random

    eval_keys = {normalize_problem_key(x["problem"]) for x in math500_items}
    pool: List[Dict[str, Any]] = []
    used_source = ""

    for repo_id, configs, split in MATH_TRAIN_CANDIDATES:
        try:
            loaded: List[Dict[str, Any]] = []
            for cfg in configs:
                ds = load_dataset(repo_id, cfg, split=split) if cfg is not None else load_dataset(repo_id, split=split)
                for row in ds:
                    prob = row.get("problem", "")
                    sol = row.get("solution", "")
                    ans = row.get("answer")
                    if not ans:
                        ans = extract_boxed_answer(sol)
                    if not prob or not sol or not ans:
                        continue
                    if normalize_problem_key(prob) in eval_keys:
                        continue
                    loaded.append(
                        {
                            "problem": prob,
                            "solution": sol,
                            "answer": str(ans),
                            "subject": row.get("type", row.get("subject", cfg or "math")),
                            "level": row.get("level", "unknown"),
                        }
                    )
            if len(loaded) >= val_size + 200:
                pool = loaded
                used_source = repo_id
                break
        except Exception:
            continue

    # Deduplicate pool internally
    seen = set()
    deduped = []
    for item in pool:
        k = normalize_problem_key(item["problem"])
        if k in seen or k in eval_keys:
            continue
        seen.add(k)
        deduped.append(item)

    if len(deduped) < val_size + 50:
        # Fallback to openai/gsm8k train if no MATH train mirror is reachable
        ds = load_dataset("openai/gsm8k", "main", split="train")
        deduped = []
        for row in ds:
            q = row["question"]
            a_raw = row["answer"]
            if "####" in a_raw:
                sol_part, ans_part = a_raw.rsplit("####", 1)
                ans = ans_part.strip().replace(",", "")
                sol = f"{sol_part.strip()}\n\nTherefore, the answer is \\boxed{{{ans}}}."
            else:
                continue
            if normalize_problem_key(q) in eval_keys:
                continue
            deduped.append(
                {
                    "problem": q,
                    "solution": sol,
                    "answer": ans,
                    "subject": "gsm8k",
                    "level": "grade_school",
                }
            )
        used_source = "openai/gsm8k"

    rng = random.Random(seed)
    rng.shuffle(deduped)

    # For val_tune, prefer a balanced mix of levels / subjects if available
    val_items = deduped[:val_size]
    train_items = deduped[val_size : val_size + train_size]

    assert_zero_leakage(math500_items, val_items, label=f"{used_source}:val_tune")
    assert_zero_leakage(math500_items, train_items, label=f"{used_source}:train_lora")
    return val_items, train_items, used_source


def format_math_prompt(
    tokenizer: Any,
    problem: str,
    enable_thinking: bool = True,
) -> str:
    messages = [{"role": "user", "content": problem.strip() + MATH_PROMPT_SUFFIX}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return messages[0]["content"] + "\n"


def _get_stop_token_ids(tokenizer: Any) -> List[int]:
    ids = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid != tokenizer.unk_token_id and int(tid) not in ids:
            ids.append(int(tid))
    return ids


@torch.inference_mode()
def evaluate_math_dataset(
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    out_jsonl: Path,
    max_new_tokens: int = 4096,
    batch_size: int = 32,
    enable_thinking: bool = True,
    do_sample: bool = False,
    temperature: float = 0.0,
    tag: str = "eval",
    save_full_text: bool = True,
    max_prefill_tokens: int = 16384,
) -> Dict[str, Any]:
    """Run batched GPU generation & strict MATH grading, writing per-problem JSONL logs."""
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    stop_ids = _get_stop_token_ids(tokenizer)
    eos_arg = stop_ids[0] if len(stop_ids) == 1 else stop_ids

    prompts = [format_math_prompt(tokenizer, it["problem"], enable_thinking=enable_thinking) for it in items]
    # Approximate token length cheaply for prompt-budgeted dynamic batching
    prompt_tok_lens = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]

    # Sort indices by prompt length to minimize left-padding waste, restore order at end
    order = sorted(range(len(items)), key=lambda i: prompt_tok_lens[i])

    # Build dynamic batches so (bs * max_prompt_len <= max_prefill_tokens) prevents prefill VRAM spikes
    batches: List[List[int]] = []
    cur: List[int] = []
    for idx in order:
        cand_max_len = prompt_tok_lens[idx]
        if cur and (len(cur) >= batch_size or (len(cur) + 1) * cand_max_len > max_prefill_tokens):
            batches.append(cur)
            cur = [idx]
        else:
            cur.append(idx)
    if cur:
        batches.append(cur)

    results: List[Optional[Dict[str, Any]]] = [None] * len(items)

    t0 = time.perf_counter()
    total_gen_tokens = 0

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_arg,
        "use_cache": True,
    }
    if do_sample and temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95

    pbar = tqdm(batches, desc=f"Eval[{tag}] (max_tok={max_new_tokens})", unit="batch")
    for b_indices in pbar:
        b_prompts = [prompts[i] for i in b_indices]
        enc = tokenizer(
            b_prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        input_ids = enc["input_ids"].to(model.device)
        attention_mask = enc["attention_mask"].to(model.device)
        prompt_len = input_ids.shape[1]

        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs,
        )
        gen_part = out[:, prompt_len:]

        for j, orig_idx in enumerate(b_indices):
            seq = gen_part[j].tolist()
            # Trim tokens after first EOS/stop token
            hit_stop = False
            trimmed = []
            for tid in seq:
                if tid in stop_ids:
                    hit_stop = True
                    break
                trimmed.append(tid)
            n_tok = len(trimmed)
            total_gen_tokens += n_tok
            hit_limit = (not hit_stop) and (len(seq) >= max_new_tokens)

            text = tokenizer.decode(trimmed, skip_special_tokens=False)
            # For boxed extraction, prefer text AFTER </think> if present (avoid intermediate boxed guesses)
            after_think = text.split("</think>")[-1] if "</think>" in text else text
            pred = extract_boxed_answer(after_think)
            if pred is None and after_think is not text:
                pred = extract_boxed_answer(text)

            item = items[orig_idx]
            correct = grade_math_answer(pred, item["answer"])
            loop_info = detect_repetition_loop(text)

            rec = {
                "idx": orig_idx,
                "id": item.get("id", f"{tag}_{orig_idx}"),
                "subject": item.get("subject", "unknown"),
                "level": item.get("level", 0),
                "gold": item["answer"],
                "pred": pred,
                "correct": bool(correct),
                "has_boxed": pred is not None,
                "gen_tokens": int(n_tok),
                "hit_token_limit": bool(hit_limit),
                "is_loop": bool(loop_info["is_loop"]),
                "max_ngram_repeat": int(loop_info["max_ngram_repeat"]),
                "unique_ngram_ratio": float(loop_info["unique_ngram_ratio"]),
                "has_think_close": bool(loop_info["has_think_close"]),
            }
            if save_full_text:
                rec["problem"] = item["problem"]
                rec["response"] = text
            results[orig_idx] = rec

        done_so_far = [r for r in results if r is not None]
        acc_so_far = 100.0 * sum(r["correct"] for r in done_so_far) / len(done_so_far)
        lim_so_far = 100.0 * sum(r["hit_token_limit"] for r in done_so_far) / len(done_so_far)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        pbar.set_postfix(
            acc=f"{acc_so_far:.1f}%",
            timeout=f"{lim_so_far:.1f}%",
            tps=f"{total_gen_tokens / elapsed:.0f}",
        )

    wall_sec = time.perf_counter() - t0
    final_results = [r for r in results if r is not None]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in final_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(final_results)
    n_correct = sum(r["correct"] for r in final_results)
    n_boxed = sum(r["has_boxed"] for r in final_results)
    n_timeout = sum(r["hit_token_limit"] for r in final_results)
    n_loop = sum(r["is_loop"] for r in final_results)
    n_think_close = sum(r["has_think_close"] for r in final_results)

    # Breakdown by subject & level
    by_level: Dict[str, Dict[str, Any]] = {}
    for r in final_results:
        lk = str(r["level"])
        d = by_level.setdefault(lk, {"n": 0, "correct": 0, "timeout": 0, "loop": 0})
        d["n"] += 1
        d["correct"] += int(r["correct"])
        d["timeout"] += int(r["hit_token_limit"])
        d["loop"] += int(r["is_loop"])
    for lk, d in by_level.items():
        d["accuracy_pct"] = round(100.0 * d["correct"] / d["n"], 2)

    summary = {
        "tag": tag,
        "num_problems": n,
        "correct": int(n_correct),
        "accuracy_pct": round(100.0 * n_correct / max(n, 1), 2),
        "boxed_rate_pct": round(100.0 * n_boxed / max(n, 1), 2),
        "timeout_rate_pct": round(100.0 * n_timeout / max(n, 1), 2),
        "loop_rate_pct": round(100.0 * n_loop / max(n, 1), 2),
        "think_close_rate_pct": round(100.0 * n_think_close / max(n, 1), 2),
        "mean_gen_tokens": round(total_gen_tokens / max(n, 1), 1),
        "total_gen_tokens": int(total_gen_tokens),
        "wall_sec": round(wall_sec, 2),
        "tok_per_sec": round(total_gen_tokens / max(wall_sec, 1e-6), 1),
        "max_new_tokens": int(max_new_tokens),
        "batch_size": int(batch_size),
        "enable_thinking": bool(enable_thinking),
        "do_sample": bool(do_sample),
        "temperature": float(temperature),
        "jsonl_path": str(out_jsonl),
        "by_level": by_level,
    }
    return summary
