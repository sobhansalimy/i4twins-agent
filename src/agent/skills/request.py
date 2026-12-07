"""The typed input every skill receives, built from the router's step and the graph state."""

from __future__ import annotations

from dataclasses import dataclass

from agent.schemas import Step


@dataclass(frozen=True)
class SkillRequest:
    """Everything a skill needs to do its job."""

    user_prompt: str  # the original message, unchanged
    instruction: str  # router's short English description of this step
    text: str  # the text to process: previous output, split input, or the whole prompt
    chained: bool  # True when ``text`` is the previous step's output
    user_language: str  # ISO 639-1 code of the user's language
    target_language: str | None = None  # translator only


def build_request(
    step: Step, user_prompt: str, user_language: str, previous_output: str | None
) -> SkillRequest:
    """Resolve which text a step operates on.

    Priority: previous output (chained step) > router-split ``input_text`` > whole prompt.
    A chained step is given only the previous output plus the router's instruction; the raw
    prompt is not repeated, so the model cannot mistake the original text for the material.
    """
    if step.use_previous_output:
        if previous_output is None:
            raise ValueError("step expects a previous output but none exists")
        text, chained = previous_output, True
    else:
        text, chained = step.input_text or user_prompt, False
    return SkillRequest(
        user_prompt=user_prompt,
        instruction=step.instruction,
        text=text,
        chained=chained,
        user_language=user_language,
        target_language=step.target_language,
    )
