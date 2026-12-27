from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.math_eval import (
    assert_zero_leakage,
    detect_repetition_loop,
    extract_boxed_answer,
    grade_math_answer,
)


def run_tests() -> None:
    # 1. Boxed extraction
    assert extract_boxed_answer(r"So the answer is \boxed{42}.") == "42"
    assert extract_boxed_answer(r"First \boxed{1}, then final \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert extract_boxed_answer(r"\boxed{2\sqrt{3}}") == r"2\sqrt{3}"
    assert extract_boxed_answer(r"No box here") is None

    # 2. Equivalence grading
    assert grade_math_answer("42", "42")
    assert grade_math_answer(r"\frac{1}{2}", "0.5")
    assert grade_math_answer(r"\dfrac{3}{4}", r"\frac{6}{8}")
    assert grade_math_answer(r"-0.75", r"-\frac{3}{4}")
    assert grade_math_answer(r"2\sqrt{3}", r"2*\sqrt{3}")
    assert grade_math_answer(r"(1, \frac{1}{2})", "(1, 0.5)")
    assert grade_math_answer(r"x^2 + 1", r"1 + x^2")
    assert grade_math_answer(r"1,000", "1000")
    assert grade_math_answer(r"90^\circ", "90")
    assert not grade_math_answer("41", "42")
    assert not grade_math_answer(None, "42")

    # 3. Loop detector
    loop_txt = ("Wait, let me double check that calculation again carefully now. " * 6)
    assert detect_repetition_loop(loop_txt)["is_loop"] is True
    clean_txt = (
        "<think>We compute 2 + 2 = 4, then multiply 4 by 3 to get 12. "
        "Next subtract 5 to obtain 7, and square 7 to obtain 49. "
        "Finally add 1 to reach 50, which looks consistent with the prompt.</think> "
        r"The answer is \boxed{50}."
    )
    info = detect_repetition_loop(clean_txt)
    assert info["is_loop"] is False and info["has_think_close"] is True

    # 4. Zero-leakage check
    assert_zero_leakage([{"problem": "Compute 1+1."}], [{"problem": "Compute 2+2."}], "ok")
    caught = False
    try:
        assert_zero_leakage([{"problem": "Compute  1+1."}], [{"problem": "compute 1+1."}], "bad")
    except AssertionError:
        caught = True
    assert caught, "Expected AssertionError on leaked problem!"

    print("ALL GRADER & LEAKAGE UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
