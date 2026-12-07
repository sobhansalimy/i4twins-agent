"""Safe arithmetic: input normalization plus an AST-whitelist evaluator (never uses eval)."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from agent.tools.numerals import to_ascii_digits

Number = int | float

MAX_EXPRESSION_CHARS = 200
MAX_AST_NODES = 100
MAX_EXPONENT = 10_000
MAX_MAGNITUDE = 10**300
MAX_DIGITS_OF_POWER = 300
MAX_ROUND_DIGITS = 15

# Error codes meaning "this text is not (yet) a usable expression": the caller may
# retry with an LLM-extracted expression. Every other code is a real math problem.
NOT_AN_EXPRESSION_CODES = frozenset({"malformed", "unsupported", "too_long"})


class MathError(Exception):
    """A calculation could not be performed. ``code`` selects a localized message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Calculation:
    """A successfully evaluated expression."""

    expression: str  # normalized ASCII expression that was evaluated
    value: Number


# --------------------------------------------------------------------------- normalization

_CHAR_MAP = str.maketrans(
    {
        "٫": ".", "٬": "", "،": ",", "٪": "%",
        "×": "*", "✕": "*", "÷": "/", "^": "**",
        "−": "-", "–": "-", "—": "-",
        "؟": "", "?": "",
        "ي": "ی", "ك": "ک",  # Arabic yeh/kaf -> Persian forms, so word matching is uniform
        "\u200c": " ",  # ZWNJ (نیم‌فاصله) acts as a word separator here
        "\u00a0": " ", "\u200b": "", "\u200e": "", "\u200f": "",
    }
)

_WORD_OPERATORS: dict[str, str] = {
    # Persian
    "به علاوه": "+", "بعلاوه": "+", "به اضافه": "+", "باضافه": "+",
    "منهای": "-", "منها": "-",
    "ضرب در": "*", "ضربدر": "*",
    "تقسیم بر": "/", "بخش بر": "/",
    "به توان": "**", "توان": "**",
    "ریشه دوم": "sqrt", "جذر": "sqrt", "ریشه سوم": "cbrt",
    "درصد": "%",
    # English
    "plus": "+", "minus": "-", "times": "*", "multiplied by": "*", "divided by": "/",
    "to the power of": "**", "raised to the power of": "**",
    "square root of": "sqrt", "square root": "sqrt",
    "cube root of": "cbrt", "cube root": "cbrt",
    "squared": "**2", "cubed": "**3", "percent": "%", "per cent": "%",
}

_NUMBER = r"\d+(?:\.\d+)?"
_TIMES_X = re.compile(r"(?<=\d)\s*x\s*(?=\d)")
_PERCENT_OF = re.compile(rf"({_NUMBER})\s*%\s*(?:of|از)\s*")
_PERCENT_ADJUST = re.compile(rf"^\s*({_NUMBER})\s*([+-])\s*({_NUMBER})\s*%\s*$")
_PERCENT = re.compile(rf"({_NUMBER})\s*%")
_ROOT_OF = re.compile(r"\b(sqrt|cbrt)\s+of\b")
_ROOT_OF_NUMBER = re.compile(rf"\b(sqrt|cbrt)\s+({_NUMBER})")
_LEADING_ZEROS = re.compile(r"(?<![\d.])0+(?=\d)")
_TRAILING_EQUALS = re.compile(r"[=\s]+$")
_WHITESPACE = re.compile(r"\s+")


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Match a (possibly multi-word) phrase that is not glued to other letters."""
    body = r"\s+".join(re.escape(part) for part in phrase.split())
    return re.compile(rf"(?<![^\W\d_]){body}(?![^\W\d_])")


# Longest phrases first so "به توان" wins over "توان".
_WORD_PATTERNS = [
    (_phrase_pattern(phrase), f" {symbol} ")
    for phrase, symbol in sorted(_WORD_OPERATORS.items(), key=lambda item: -len(item[0]))
]


def normalize_expression(text: str) -> str:
    """Turn Persian/English math wording and digits into a plain ASCII expression.

    Handles Persian/Arabic-Indic digits and separators, symbols such as × ÷ ^,
    operator words (ضربدر, به علاوه, جذر, plus, divided by, ...) and percentages
    ("15% of 200", "200 + 10%"). It does not evaluate anything.
    """
    cleaned = to_ascii_digits(text).translate(_CHAR_MAP).lower()
    cleaned = _TRAILING_EQUALS.sub("", cleaned)
    cleaned = _TIMES_X.sub(" * ", cleaned)
    for pattern, replacement in _WORD_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = _PERCENT_OF.sub(r"(\1/100)*", cleaned)
    cleaned = _PERCENT_ADJUST.sub(r"\1*(1\2\3/100)", cleaned)
    cleaned = _PERCENT.sub(r"(\1/100)", cleaned)
    cleaned = _ROOT_OF.sub(r"\1", cleaned)
    cleaned = _ROOT_OF_NUMBER.sub(r"\1(\2)", cleaned)
    cleaned = _LEADING_ZEROS.sub("", cleaned)
    return _WHITESPACE.sub(" ", cleaned).strip()


# --------------------------------------------------------------------------- evaluation

def _too_large() -> MathError:
    return MathError("too_large", "The result is too large to compute")


def _check(value: Number) -> Number:
    """Reject non-finite or absurdly large results after every operation."""
    if isinstance(value, float):
        if not math.isfinite(value) or abs(value) > MAX_MAGNITUDE:
            raise _too_large()
    elif abs(value) > MAX_MAGNITUDE:
        raise _too_large()
    return value


def _power(base: Number, exponent: Number) -> Number:
    """Exponentiation with guards against huge results (DoS) and complex numbers."""
    if isinstance(base, int) and isinstance(exponent, int) and exponent >= 0:
        if exponent > MAX_EXPONENT:
            raise _too_large()
        if abs(base) > 1 and exponent * math.log10(abs(base)) > MAX_DIGITS_OF_POWER:
            raise _too_large()
        return base**exponent
    if base == 0 and exponent < 0:
        raise MathError("division_by_zero", "Division by zero")
    try:
        return math.pow(base, exponent)
    except ValueError as exc:  # e.g. (-8) ** 0.5 would be complex
        raise MathError("domain", "Result is not a real number") from exc


def _round(value: Number, digits: Number = 0) -> Number:
    """Round half away from zero (what people expect), unlike Python's banker's rounding."""
    if not isinstance(digits, int) or not 0 <= digits <= MAX_ROUND_DIGITS:
        raise ValueError(f"digits must be an integer between 0 and {MAX_ROUND_DIGITS}")
    if isinstance(value, int):
        return value
    rounded = Decimal(repr(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return int(rounded) if digits == 0 else float(rounded)


_BINARY: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: _power,
}
_UNARY: dict[type[ast.unaryop], Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
# name -> (function, min args, max args)
_FUNCTIONS: dict[str, tuple[Callable[..., Number], int, int]] = {
    "sqrt": (math.sqrt, 1, 1),
    "cbrt": (math.cbrt, 1, 1),
    "pow": (_power, 2, 2),
    "abs": (abs, 1, 1),
    "round": (_round, 1, 2),
    "floor": (math.floor, 1, 1),
    "ceil": (math.ceil, 1, 1),
    "log": (math.log, 1, 2),
    "ln": (math.log, 1, 1),
    "log10": (math.log10, 1, 1),
}
_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}


def _eval(node: ast.AST) -> Number:
    """Recursively evaluate a whitelisted AST node."""
    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float):  # excludes bool, complex, str, None
            return _check(node.value)
        raise MathError("unsupported", "Only plain numbers are allowed")
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise MathError("unsupported", f"Unknown name: {node.id!r}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _check(_UNARY[type(node.op)](_eval(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _eval_binary(node)
    if isinstance(node, ast.Call):
        return _eval_call(node)
    raise MathError("unsupported", f"Unsupported syntax: {type(node).__name__}")


def _eval_binary(node: ast.BinOp) -> Number:
    left, right = _eval(node.left), _eval(node.right)
    try:
        if isinstance(node.op, ast.Div) and right == 0:
            raise MathError("division_by_zero", "Division by zero")
        return _check(_BINARY[type(node.op)](left, right))
    except OverflowError as exc:
        raise _too_large() from exc


def _eval_call(node: ast.Call) -> Number:
    if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS or node.keywords:
        raise MathError("unsupported", "Unsupported function call")
    function, min_args, max_args = _FUNCTIONS[node.func.id]
    if not min_args <= len(node.args) <= max_args:
        raise MathError("malformed", f"Wrong number of arguments for {node.func.id}")
    args = [_eval(arg) for arg in node.args]
    try:
        return _check(function(*args))
    except MathError:
        raise
    except (OverflowError, InvalidOperation) as exc:
        raise _too_large() from exc
    except ValueError as exc:  # sqrt(-1), log(0), ...
        raise MathError("domain", f"Undefined for the given value: {exc}") from exc


def calculate(text: str) -> Calculation:
    """Normalize ``text`` and evaluate it safely.

    Raises:
        MathError: with a ``code`` of malformed, unsupported, too_long, too_complex,
            too_large, division_by_zero or domain. Never executes arbitrary code.
    """
    expression = normalize_expression(text)
    if not expression:
        raise MathError("malformed", "Empty expression")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise MathError("too_long", "Expression is too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise MathError("malformed", f"Malformed expression: {expression!r}") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise MathError("too_complex", "Expression is too complex")
    try:
        return Calculation(expression=expression, value=_eval(tree.body))
    except RecursionError as exc:
        raise MathError("too_complex", "Expression is too deeply nested") from exc


def format_number(value: Number) -> str:
    """Format a result for display: integers plainly, floats to 12 significant digits."""
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.12g}"
    return str(value)
