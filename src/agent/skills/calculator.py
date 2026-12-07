"""Calculator skill: the LLM only extracts an expression; a deterministic tool computes it."""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import ChatModel, StructuredOutputError, invoke_structured
from agent.prompts import calculator as prompt
from agent.prompts.common import wrap_user_input
from agent.schemas import MathExtraction
from agent.tools.numerals import to_persian_digits
from agent.tools.safe_math import (
    NOT_AN_EXPRESSION_CODES,
    Calculation,
    MathError,
    calculate,
    format_number,
)

logger = logging.getLogger(__name__)

_MESSAGES: dict[str, dict[str, str]] = {
    "en": {
        "result": "Result: {value}\n(expression: {expression})",
        "division_by_zero": "Division by zero is undefined.",
        "too_large": "The result or exponent is too large to compute.",
        "too_long": "That expression is too long.",
        "too_complex": "That expression is too complex.",
        "domain": "That operation is undefined for the given value (e.g. square root of a "
        "negative number or log of zero).",
        "malformed": "I couldn't read that as a valid calculation. Please rephrase it.",
        "unsupported": "That operation isn't supported.",
        "no_expression": "I couldn't find a calculation in your message. "
        "For example: \"12 times 3\".",
    },
    "fa": {
        "result": "نتیجه: {value}\n(عبارت: {expression})",
        "division_by_zero": "تقسیم بر صفر تعریف‌نشده است.",
        "too_large": "نتیجه یا توان آن بسیار بزرگ است و محاسبه نشد.",
        "too_long": "عبارت ریاضی بیش از حد طولانی است.",
        "too_complex": "عبارت ریاضی بیش از حد پیچیده است.",
        "domain": "این عملیات برای مقدار داده‌شده تعریف نشده است "
        "(مثلاً جذر عدد منفی یا لگاریتم صفر).",
        "malformed": "نتوانستم این متن را به‌عنوان یک محاسبه معتبر بخوانم. لطفاً واضح‌تر بنویسید.",
        "unsupported": "این عملیات پشتیبانی نمی‌شود.",
        "no_expression": "محاسبه‌ای در پیام شما پیدا نکردم. برای مثال بنویسید: «۱۲ ضربدر ۳».",
    },
}


def run_calculator(llm: ChatModel, text: str, language: str) -> str:
    """Perform the calculation requested in ``text`` and return a user-facing answer.

    Args:
        llm: Chat model used only to extract an expression from free-form text.
        text: The user's request (or the previous step's output when chained).
        language: ISO 639-1 code of the user's language; 'fa' gets Persian output,
            anything else falls back to English.

    LLM provider errors propagate to the caller (the graph handles them).
    """
    messages = _MESSAGES.get(language.lower(), _MESSAGES["en"])
    try:
        calculation = _compute(llm, text)
    except MathError as exc:
        logger.info("Calculation failed (%s): %s", exc.code, exc)
        return messages.get(exc.code, messages["malformed"])
    return _render(calculation, messages, persian_digits=language.lower() == "fa")


def _compute(llm: ChatModel, text: str) -> Calculation:
    """Try the deterministic path first; ask the LLM for an expression only if needed."""
    try:
        return calculate(text)  # pure expressions such as "۱۲ ضربدر ۳" need no LLM call
    except MathError as exc:
        if exc.code not in NOT_AN_EXPRESSION_CODES:
            raise  # a real math error (e.g. division by zero); extraction cannot fix it

    try:
        extraction = invoke_structured(
            llm,
            MathExtraction,
            [
                SystemMessage(content=prompt.EXTRACTOR_SYSTEM),
                HumanMessage(content=wrap_user_input(text)),
            ],
        )
    except StructuredOutputError as exc:
        raise MathError("malformed", "The expression extractor returned unusable output") from exc
    if not extraction.expression:
        raise MathError("no_expression", "The text contains no calculation")
    return calculate(extraction.expression)


def _render(calculation: Calculation, messages: dict[str, str], *, persian_digits: bool) -> str:
    """Format the result, localizing digits for Persian."""
    value = format_number(calculation.value)
    expression = calculation.expression
    if persian_digits:
        value, expression = to_persian_digits(value), to_persian_digits(expression)
    return messages["result"].format(value=value, expression=expression)
