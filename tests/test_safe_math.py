"""Tests for the safe math evaluator: correctness, Persian input, and safety guards."""

import time

import pytest

from agent.tools.numerals import to_ascii_digits, to_persian_digits
from agent.tools.safe_math import MathError, calculate, format_number


def shown(text: str) -> str:
    """Evaluate ``text`` and return the display string of the result."""
    return format_number(calculate(text).value)


def error_code(text: str) -> str:
    """Return the MathError code raised for ``text``."""
    with pytest.raises(MathError) as exc_info:
        calculate(text)
    return exc_info.value.code


# ------------------------------------------------------------------ basic arithmetic

@pytest.mark.parametrize(
    "text, expected",
    [
        ("2+3*4", "14"),
        ("(2+3)*4", "20"),
        ("10/4", "2.5"),
        ("6/3", "2"),
        ("2**10", "1024"),
        ("2 ^ 3", "8"),
        ("-3+5", "2"),
        ("2*-3", "-6"),
        ("0.1+0.2", "0.3"),
        ("1/3", "0.333333333333"),
        ("007 + 1", "8"),
        ("2+2=", "4"),
        ("2*(3+(4-1))", "12"),
    ],
)
def test_basic_arithmetic(text, expected):
    assert shown(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("sqrt(16)+9", "13"),
        ("pow(2,10)", "1024"),
        ("abs(-5)", "5"),
        ("round(2.5)", "3"),
        ("round(3.14159, 2)", "3.14"),
        ("floor(2.7)", "2"),
        ("ceil(2.1)", "3"),
        ("log10(1000)", "3"),
        ("cbrt(27)", "3"),
        ("ln(e)", "1"),
        ("2*pi", "6.28318530718"),
    ],
)
def test_functions_and_constants(text, expected):
    assert shown(text) == expected


# ------------------------------------------------------------------ percentages

@pytest.mark.parametrize(
    "text, expected",
    [
        ("20% of 50", "10"),
        ("15 percent of 80", "12"),
        ("200 + 10%", "220"),
        ("200 - 10%", "180"),
        ("50%", "0.5"),
        ("15% of (200+5)", "30.75"),
    ],
)
def test_percentages(text, expected):
    assert shown(text) == expected


# ------------------------------------------------------------------ Persian and English wording

@pytest.mark.parametrize(
    "text, expected",
    [
        ("۱۲۳ + ۷", "130"),
        ("٣ × ٤", "12"),
        ("۲٫۵ × ۴", "10"),
        ("۱٬۰۰۰ + ۱", "1001"),
        ("۱۲ ضربدر ۳", "36"),
        ("۱۲ ضرب‌در ۳", "36"),  # with ZWNJ
        ("۲ به علاوه ۳", "5"),
        ("۲ بعلاوه ۳", "5"),
        ("۱۰ منهای ۴", "6"),
        ("۱۰ تقسیم بر ۴", "2.5"),
        ("۲ به توان ۱۰", "1024"),
        ("جذر ۱۴۴", "12"),
        ("جذر (۱۶+۹)", "5"),
        ("جذر ۱۶ به علاوه ۹", "13"),
        ("ریشه دوم ۸۱", "9"),
        ("۱۵ درصد از ۲۰۰", "30"),
        ("۲+۲؟", "4"),
    ],
)
def test_persian_input(text, expected):
    assert shown(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2 plus 3", "5"),
        ("10 minus 4", "6"),
        ("6 times 7", "42"),
        ("7 x 6", "42"),
        ("10 divided by 4", "2.5"),
        ("2 to the power of 8", "256"),
        ("square root of 81", "9"),
        ("sqrt of 49", "7"),
        ("5 squared", "25"),
        ("3 cubed", "27"),
    ],
)
def test_english_wording(text, expected):
    assert shown(text) == expected


# ------------------------------------------------------------------ errors are reported, not raised raw

@pytest.mark.parametrize("text", ["1/0", "5/(3-3)", "0**-1", "۵ تقسیم بر ۰", "1/0.0"])
def test_division_by_zero(text):
    assert error_code(text) == "division_by_zero"


@pytest.mark.parametrize("text", ["sqrt(-1)", "(-8)**0.5", "log(0)", "ln(-5)"])
def test_domain_errors(text):
    assert error_code(text) == "domain"


@pytest.mark.parametrize("text", ["2+", "(2+3", "2 3", "", "   ", ")(", "sqrt()", "pow(2)"])
def test_malformed_expressions(text):
    assert error_code(text) == "malformed"


# ------------------------------------------------------------------ DoS guards

@pytest.mark.parametrize(
    "text",
    ["9**9**9", "10**400", "2**100000", "10**300*10", "1e999", "pow(9, 99999)", "2**1000"],
)
def test_huge_results_are_rejected_quickly(text):
    start = time.perf_counter()
    assert error_code(text) == "too_large"
    assert time.perf_counter() - start < 1.0


def test_largest_allowed_power_still_works():
    assert shown("10**300") == "1" + "0" * 300


def test_too_long_expression_rejected():
    assert error_code("9" * 250) == "too_long"


def test_too_complex_expression_rejected():
    assert error_code("+".join(["1"] * 80)) == "too_complex"


def test_deep_unary_chain_rejected():
    assert error_code("-" * 150 + "1") == "too_complex"


def test_parenthesized_nesting_within_limits_still_works():
    assert shown("(" * 90 + "1" + ")" * 90) == "1"


# ------------------------------------------------------------------ nothing but arithmetic is executed

@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('echo hi')",
        "().__class__",
        "open('/etc/passwd')",
        "'a' * 10",
        "lambda: 1",
        "[1, 2]",
        "()",
        "1 if 1 else 2",
        "2 // 1",
        "1 | 2",
        "True + 1",
        "1j",
        "x",
        "1 < 2",
        "sqrt(x=4)",
        "sqrt(*[4])",
    ],
)
def test_non_arithmetic_syntax_is_rejected(text):
    assert error_code(text) in {"unsupported", "malformed"}


# ------------------------------------------------------------------ formatting and numerals

@pytest.mark.parametrize(
    "value, expected",
    [
        (30.0, "30"),
        (0.30000000000000004, "0.3"),
        (-0.0, "0"),
        (10**20, "100000000000000000000"),
        (1e20, "1e+20"),
        (123456789.123456789, "123456789.123"),
        (-7, "-7"),
    ],
)
def test_format_number(value, expected):
    assert format_number(value) == expected


def test_digit_conversion_roundtrip():
    assert to_ascii_digits("۱۲۳٤٥") == "12345"
    assert to_persian_digits("1.5 + 20") == "۱٫۵ + ۲۰"
