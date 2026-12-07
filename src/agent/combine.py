"""Combine skill outputs into the final answer."""

from __future__ import annotations

from agent.schemas import RouterDecision, SkillName
from agent.state import StepResult

_LABELS: dict[str, dict[SkillName, str]] = {
    "en": {
        "summarizer": "Summary",
        "translator": "Translation",
        "calculator": "Calculation",
        "general_chat": "Reply",
    },
    "fa": {
        "summarizer": "خلاصه",
        "translator": "ترجمه",
        "calculator": "محاسبه",
        "general_chat": "پاسخ",
    },
}


def combine_outputs(decision: RouterDecision, outputs: list[StepResult]) -> str:
    """Build the final answer from executed steps.

    - one step: its output
    - chained steps: only the last output (it already transforms the first one's result)
    - independent steps: both outputs, numbered and labeled in the user's language
    """
    if len(outputs) == 1:
        return outputs[0].output
    if decision.steps[1].use_previous_output:
        return outputs[-1].output
    labels = _LABELS.get(decision.user_language.lower(), _LABELS["en"])
    return "\n\n".join(
        f"{number}. {labels[result.skill]}:\n{result.output}"
        for number, result in enumerate(outputs, start=1)
    )
