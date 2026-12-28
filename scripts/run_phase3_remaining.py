from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import load_dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
P3_DIR = OUT_DIR / "phase3_cross_domain"
sys.path.insert(0, str(ROOT))

from src.math_eval import _get_stop_token_ids, detect_repetition_loop
from src.model_utils import apply_patch_diff, free_cuda, load_model_and_tokenizer


def _wilson_se(k: int, n: int) -> Dict[str, Any]:
    p = k / max(n, 1)
    se = 100.0 * math.sqrt(p * (1.0 - p) / max(n, 1))
    return {"correct": k, "n": n, "acc_pct": round(100.0 * p, 2), "se_pct": round(se, 2)}


def _extract_code(text: str, entry_point: str | None = None) -> str:
    after = text.split("</think>")[-1] if "</think>" in text else text
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", after, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        if entry_point:
            for b in blocks:
                if f"def {entry_point}" in b:
                    return b
        return blocks[0]
    # Unclosed fence
    m = re.search(r"```(?:python|py)?\s*\n(.*)", after, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    return after


def _run_python_code(code: str, timeout_sec: float = 5.0) -> Tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tpath = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tpath],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            text=True,
        )
        return proc.returncode == 0, ("ok" if proc.returncode == 0 else proc.stderr[-180:].strip())
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, str(exc)[:120]
    finally:
        try:
            os.remove(tpath)
        except OSError:
            pass


def _grade_humaneval(gen_text: str, item: Dict[str, Any]) -> bool:
    extracted = _extract_code(gen_text, item["entry_point"])
    # If model output includes the full def signature, use it directly; else append to prompt
    if f"def {item['entry_point']}" in extracted:
        prefix = item["prompt"].split(f"def {item['entry_point']}")[0]
        src = prefix + "\n" + extracted
    else:
        src = item["prompt"] + "\n" + extracted
    full = f"{src}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"
    ok, _ = _run_python_code(full)
    return ok


def _grade_mbpp(gen_text: str, item: Dict[str, Any]) -> bool:
    extracted = _extract_code(gen_text)
    imports = "\n".join(item.get("test_imports") or [])
    tests = "\n".join(item["test_list"])
    full = f"{imports}\n\n{extracted}\n\n{tests}\n"
    ok, _ = _run_python_code(full)
    return ok


def _extract_choice_10(text: str, valid_choices: List[str]) -> Optional[str]:
    after = text.split("</think>")[-1] if "</think>" in text else text
    m = re.findall(r"(?:answer(?:\s+is)?[:\s\*]*|boxed\{)\s*\(?([A-J])\)?\}?", after, flags=re.IGNORECASE)
    if m:
        for ch in reversed(m):
            if ch.upper() in valid_choices:
                return ch.upper()
    m2 = re.findall(r"\b([A-J])\b", after[-80:])
    if m2:
        for ch in reversed(m2):
            if ch in valid_choices:
                return ch
    return None


def _check_relation(actual: int, expected: int, relation: str | None) -> bool:
    if expected is None:
        return True
    rel = (relation or "at least").lower()
    if rel == "at least":
        return actual >= expected
    if rel == "less than":
        return actual < expected
    if rel == "at most":
        return actual <= expected
    if rel == "more than":
        return actual > expected
    return actual >= expected


def _detect_lang_simple(text: str, target_lang: str) -> bool:
    t = text.strip()
    if not t:
        return False
    tl = target_lang.lower()
    # Script-based exact checks for non-Latin scripts
    script_ranges = {
        "ru": ("\u0400", "\u04ff"),
        "uk": ("\u0400", "\u04ff"),
        "bg": ("\u0400", "\u04ff"),
        "zh": ("\u4e00", "\u9fff"),
        "ja": ("\u3040", "\u30ff"),
        "ko": ("\uac00", "\ud7af"),
        "ar": ("\u0600", "\u06ff"),
        "fa": ("\u0600", "\u06ff"),
        "he": ("\u0590", "\u05ff"),
        "hi": ("\u0900", "\u097f"),
        "mr": ("\u0900", "\u097f"),
        "bn": ("\u0980", "\u09ff"),
        "gu": ("\u0a80", "\u0aff"),
        "pa": ("\u0a00", "\u0a7f"),
        "ta": ("\u0b80", "\u0bff"),
        "te": ("\u0c00", "\u0c7f"),
        "kn": ("\u0c80", "\u0cff"),
        "ml": ("\u0d00", "\u0d7f"),
        "th": ("\u0e00", "\u0e7f"),
        "el": ("\u0370", "\u03ff"),
    }
    letters = [ch for ch in t if ch.isalpha()]
    if not letters:
        return False
    if tl in script_ranges:
        lo, hi = script_ranges[tl]
        hits = sum(lo <= ch <= hi for ch in letters)
        return (hits / len(letters)) >= 0.30
    # Optional langdetect if installed
    try:
        from langdetect import detect
        return detect(t).lower().startswith(tl[:2])
    except Exception:
        # Stopword heuristic for common Latin-script languages
        words = set(re.findall(r"[a-zA-Z\u00c0-\u024f]+", t.lower()))
        sw = {
            "en": {"the", "and", "is", "of", "to", "in", "that", "for", "it", "with"},
            "es": {"el", "la", "de", "que", "y", "en", "un", "una", "los", "por"},
            "fr": {"le", "la", "de", "et", "les", "des", "un", "une", "est", "pour"},
            "de": {"der", "die", "das", "und", "ist", "ein", "eine", "zu", "den", "mit"},
            "it": {"il", "la", "di", "che", "e", "in", "un", "una", "per", "con"},
            "pt": {"o", "a", "de", "que", "e", "em", "um", "uma", "para", "com"},
            "nl": {"de", "het", "een", "van", "en", "in", "is", "dat", "op", "voor"},
            "pl": {"i", "w", "z", "na", "nie", "do", "to", "się", "że", "jest"},
            "vi": {"và", "là", "của", "trong", "cho", "với", "không", "các", "một", "có"},
            "tr": {"ve", "bir", "bu", "da", "de", "için", "ile", "olarak", "gibi", "daha"},
            "sw": {"na", "ya", "wa", "kwa", "ni", "la", "za", "katika", "au", "si"},
        }
        if tl in sw:
            hits = len(words & sw[tl])
            other_max = max((len(words & v) for k, v in sw.items() if k != tl), default=0)
            return hits >= 2 and hits >= other_max
        return True


def _verify_ifeval_instruction(resp: str, inst_id: str, kw: Dict[str, Any]) -> bool:
    r = resp.strip()
    if inst_id == "punctuation:no_comma":
        return "," not in r
    elif inst_id == "change_case:english_capital":
        alpha = [c for c in r if c.isalpha()]
        return bool(alpha) and r == r.upper()
    elif inst_id == "change_case:english_lowercase":
        alpha = [c for c in r if c.isalpha()]
        return bool(alpha) and r == r.lower()
    elif inst_id == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-z]+\b", r)
        n_cap = sum(1 for w in words if w.isupper() and len(w) > 0)
        return _check_relation(n_cap, kw.get("capital_frequency"), kw.get("capital_relation"))
    elif inst_id == "keywords:existence":
        kws = kw.get("keywords") or []
        rl = r.lower()
        return all(re.search(re.escape(k.lower()), rl) is not None for k in kws)
    elif inst_id == "keywords:forbidden_words":
        kws = kw.get("forbidden_words") or []
        rl = r.lower()
        return all(re.search(r"\b" + re.escape(k.lower()) + r"\b", rl) is None for k in kws)
    elif inst_id == "keywords:frequency":
        k = (kw.get("keyword") or "").lower()
        cnt = len(re.findall(r"\b" + re.escape(k) + r"\b", r.lower())) if k else 0
        return _check_relation(cnt, kw.get("frequency"), kw.get("relation"))
    elif inst_id == "keywords:letter_frequency":
        ltr = (kw.get("letter") or "").lower()
        cnt = r.lower().count(ltr) if ltr else 0
        return _check_relation(cnt, kw.get("let_frequency"), kw.get("let_relation"))
    elif inst_id == "length_constraints:number_words":
        n_words = len(r.split())
        return _check_relation(n_words, kw.get("num_words"), kw.get("relation"))
    elif inst_id == "length_constraints:number_sentences":
        sents = [s.strip() for s in re.split(r"[.!?]+", r) if s.strip()]
        return _check_relation(len(sents), kw.get("num_sentences"), kw.get("relation"))
    elif inst_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\n", r) if p.strip()]
        target = kw.get("num_paragraphs")
        if target is None:
            return True
        nth = kw.get("nth_paragraph")
        return len(paras) == int(target) if nth is None else (len(paras) == int(target))
    elif inst_id == "detectable_format:json_format":
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", r, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            json.loads(txt)
            return True
        except Exception:
            return False
    elif inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", r))
    elif inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*(?:[-*]|\u2022)\s+", r, flags=re.MULTILINE)
        n = kw.get("num_bullets")
        return len(bullets) == int(n) if n is not None else len(bullets) > 0
    elif inst_id == "detectable_format:number_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", r)
        n = kw.get("num_highlights")
        return len(hl) >= int(n) if n is not None else len(hl) > 0
    elif inst_id == "detectable_format:multiple_sections":
        spl = kw.get("section_spliter") or "SECTION"
        n = kw.get("num_sections") or 2
        cnt = len(re.findall(re.escape(spl) + r"\s+\d+", r, flags=re.IGNORECASE))
        return cnt >= int(n)
    elif inst_id == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", r)
        n = kw.get("num_placeholders")
        return len(phs) >= int(n) if n is not None else len(phs) > 0
    elif inst_id == "detectable_content:postscript":
        mk = (kw.get("postscript_marker") or "P.S.").strip()
        pat = re.escape(mk).replace(r"\.", r"\.?")
        return re.search(pat, r, flags=re.IGNORECASE) is not None
    elif inst_id == "startend:quotation":
        return len(r) >= 2 and r[0] == '"' and r[-1] == '"'
    elif inst_id == "startend:end_checker":
        ep = (kw.get("end_phrase") or "").strip().lower()
        return r.lower().rstrip(" \"'").endswith(ep.rstrip(" \"'")) if ep else True
    elif inst_id == "combination:two_responses":
        parts = [p.strip() for p in r.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    elif inst_id == "combination:repeat_prompt":
        pr = (kw.get("prompt_to_repeat") or "").strip().lower()
        return r.lower().startswith(pr) if pr else False
    elif inst_id == "language:response_language":
        return _detect_lang_simple(r, kw.get("language") or "en")
    return True


def _grade_ifeval(gen_text: str, item: Dict[str, Any]) -> bool:
    after = gen_text.split("</think>")[-1] if "</think>" in gen_text else gen_text
    for inst_id, kw in zip(item["instruction_id_list"], item["kwargs"]):
        clean_kw = {k: v for k, v in (kw or {}).items() if v is not None}
        if not _verify_ifeval_instruction(after, inst_id, clean_kw):
            return False
    return True


def _load_remaining_bench(name: str, limit: int) -> Tuple[List[Dict[str, Any]], str]:
    items: List[Dict[str, Any]] = []
    if name == "humaneval":
        ds = load_dataset("openai/openai_humaneval", split="test")
        for i, r in enumerate(ds):
            if i >= limit:
                break
            prompt = (
                "Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n"
                + r["prompt"]
            )
            items.append({
                "id": r["task_id"], "prompt": prompt,
                "raw_prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"],
                "kind": "humaneval",
            })
        return items, "openai/openai_humaneval:test"
    elif name == "mbpp":
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        for i, r in enumerate(ds):
            if i >= limit:
                break
            t0 = r["test_list"][0] if r["test_list"] else ""
            prompt = (
                f"Write a Python function to solve the following task. Make sure it passes this example test: `{t0}`.\n"
                f"Task: {r['prompt'].strip()}\nReturn only valid Python code inside a ```python``` block."
            )
            items.append({
                "id": f"mbpp_{r['task_id']}", "prompt": prompt,
                "test_list": r["test_list"], "test_imports": r.get("test_imports") or [],
                "kind": "mbpp",
            })
        return items, "google-research-datasets/mbpp:sanitized:test"
    elif name == "ifeval":
        ds = load_dataset("google/IFEval", split="train")
        for i, r in enumerate(ds):
            if i >= limit:
                break
            items.append({
                "id": f"ifeval_{r['key']}", "prompt": r["prompt"],
                "instruction_id_list": r["instruction_id_list"],
                "kwargs": r["kwargs"],
                "kind": "ifeval",
            })
        return items, "google/IFEval:train"
    elif name == "mmlu_pro_stem":
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        stem_cats = {"biology", "chemistry", "computer science", "engineering", "math", "physics"}
        pool = [r for r in ds if r["category"] in stem_cats]
        rng = random.Random(42)
        rng.shuffle(pool)
        letters = list("ABCDEFGHIJ")
        for r in pool[:limit]:
            opts_list = r["options"]
            opts = "\n".join(f"{letters[j]}. {t}" for j, t in enumerate(opts_list))
            valid_ch = letters[: len(opts_list)]
            items.append({
                "id": f"mmlu_pro_{r['question_id']}",
                "prompt": f"{r['question'].strip()}\n{opts}\nOutput the final answer letter ({', '.join(valid_ch)}).",
                "gold": str(r["answer"]).strip().upper(),
                "choices": valid_ch,
                "category": r["category"],
                "kind": "mcq10",
            })
        return items, "TIGER-Lab/MMLU-Pro:test(STEM-6cat,seed=42)"
    raise ValueError(f"Unknown benchmark: {name}")


@torch.inference_mode()
def eval_bench_resumable(
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    out_jsonl: Path,
    max_new_tokens: int = 512,
    batch_size: int = 16,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    tag: str = "bench",
) -> Dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[str(r["id"])] = r
    pending = [it for it in items if str(it["id"]) not in done]

    if pending:
        model.eval()
        tokenizer.padding_side = "left"
        stop_ids = _get_stop_token_ids(tokenizer)
        eos_arg = stop_ids[0] if len(stop_ids) == 1 else stop_ids

        def fmt(p: str) -> str:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )

        prompts = [fmt(it["prompt"]) for it in pending]
        order = sorted(range(len(pending)), key=lambda i: len(prompts[i]))
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": eos_arg,
            "use_cache": True,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        with out_jsonl.open("a", encoding="utf-8") as f:
            for start in tqdm(range(0, len(order), batch_size), desc=f"P3[{tag}]", unit="batch"):
                b = order[start : start + batch_size]
                enc = tokenizer([prompts[i] for i in b], return_tensors="pt", padding=True)
                in_ids = enc["input_ids"].to(model.device)
                msk = enc["attention_mask"].to(model.device)
                plen = in_ids.shape[1]
                out = model.generate(input_ids=in_ids, attention_mask=msk, **gen_kwargs)
                gen = out[:, plen:]
                for j, oi in enumerate(b):
                    it = pending[oi]
                    seq = gen[j].tolist()
                    trimmed, hit_stop = [], False
                    for tid in seq:
                        if tid in stop_ids:
                            hit_stop = True
                            break
                        trimmed.append(tid)
                    hit_lim = (not hit_stop) and (len(seq) >= max_new_tokens)
                    txt = tokenizer.decode(trimmed, skip_special_tokens=False)
                    kind = it["kind"]
                    pred = None
                    if kind == "humaneval":
                        ok = _grade_humaneval(txt, {"prompt": it["raw_prompt"], "test": it["test"], "entry_point": it["entry_point"]})
                    elif kind == "mbpp":
                        ok = _grade_mbpp(txt, it)
                    elif kind == "ifeval":
                        ok = _grade_ifeval(txt, it)
                    else:
                        pred = _extract_choice_10(txt, it["choices"])
                        ok = (pred == it["gold"])
                    li = detect_repetition_loop(txt)
                    rec = {
                        "id": str(it["id"]), "correct": bool(ok), "pred": pred,
                        "hit_token_limit": bool(hit_lim), "is_loop": bool(li["is_loop"]),
                        "gen_tokens": len(trimmed),
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    done[str(it["id"])] = rec

    rows = list(done.values())
    res = _wilson_se(sum(r["correct"] for r in rows), len(rows))
    res["timeout_rate_pct"] = round(100.0 * sum(r["hit_token_limit"] for r in rows) / max(len(rows), 1), 2)
    res["loop_rate_pct"] = round(100.0 * sum(r["is_loop"] for r in rows) / max(len(rows), 1), 2)
    res["mean_tokens"] = round(sum(r["gen_tokens"] for r in rows) / max(len(rows), 1), 1)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=["humaneval", "mbpp", "ifeval", "mmlu_pro_stem"])
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    P3_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "phase3_cross_domain.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    model_specs = [
        ("local_base", "Qwen/Qwen3.5-0.8B", None, 0.0),
        ("track_a_wsp", "Qwen/Qwen3.5-0.8B", OUT_DIR / "wsp_patch.safetensors", 0.0),
        ("tb_v1_terse", str(OUT_DIR / "track_b_merged"), None, 0.0),
        ("tb_v2_longcot", str(OUT_DIR / "track_b_longcot" / "merged"), None, 0.6),
    ]

    datasets = {}
    for b in args.benchmarks:
        items, src = _load_remaining_bench(b, args.limit)
        datasets[b] = (items, src)
        print(f"Loaded {b}: {len(items)} items ({src})")

    for mname, mpath, patch, temp in model_specs:
        print(f"\n=== Model: {mname} ===")
        model, tokenizer, _ = load_model_and_tokenizer(mpath)
        if patch is not None:
            n_chg = apply_patch_diff(model, patch, scale=1.0)
            print(f"  Applied patch: {n_chg:,} weights")
        summary.setdefault(mname, {})
        for b in args.benchmarks:
            items, src = datasets[b]
            res = eval_bench_resumable(
                model, tokenizer, items,
                out_jsonl=P3_DIR / f"{mname}_{b}_n{len(items)}.jsonl",
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                temperature=temp,
                enable_thinking=False,
                tag=f"{mname}_{b}",
            )
            res["source"] = src
            res["enable_thinking"] = False
            res["temperature"] = temp
            summary[mname][b] = res
            print(f"  [{b}] acc={res['acc_pct']}% (+/-{res['se_pct']}%) t/o={res['timeout_rate_pct']}% loop={res['loop_rate_pct']}% tok={res['mean_tokens']}")
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        del model
        free_cuda()

    print(f"\nUpdated Phase 3 summary: {summary_path}")


if __name__ == "__main__":
    main()
