"""Pydantic models describing structured LLM outputs."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

SkillName = Literal["summarizer", "translator", "calculator", "general_chat"]

MAX_SKILLS = 2


class Step(BaseModel):
    """One skill invocation planned by the router."""

    skill: SkillName = Field(description="Skill that must handle this step.")
    instruction: str = Field(
        description="Short English imperative describing what this step must do, "
        "e.g. 'summarize in two sentences' or 'translate to English'."
    )
    input_text: str | None = Field(
        default=None,
        description="Verbatim text for this step. Required for BOTH steps when the prompt "
        "mixes two independent tasks; otherwise null, meaning 'use the original prompt'.",
    )
    use_previous_output: bool = Field(
        default=False,
        description="True when this step must process the previous step's output "
        "(e.g. the translator in 'summarize this, then translate it').",
    )
    target_language: str | None = Field(
        default=None,
        description="Translator only: target language name in English, e.g. 'English' "
        "or 'Persian'. Null when the user did not specify one.",
    )


class RouterDecision(BaseModel):
    """Validated routing decision: which skills run, in which order.

    Field order matters: ``reasoning`` comes before ``steps`` so the model thinks
    briefly before committing to a plan.
    """

    user_language: str = Field(
        description="Language of the user's own request as an ISO 639-1 code (e.g. 'fa', 'en')."
    )
    reasoning: str = Field(description="One or two short sentences explaining the decision.")
    steps: list[Step] = Field(
        default_factory=list,
        max_length=MAX_SKILLS,
        description="Ordered execution plan with at most 2 steps. Empty when "
        "clarification is needed.",
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the decision, 0 to 1.")
    needs_clarification: bool = Field(
        default=False,
        description="True when the request is too ambiguous to act on "
        "(e.g. 'do it', or text with no instruction).",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Short question in the user's language. Required when "
        "needs_clarification is true.",
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        """Reject plans that the graph could not execute."""
        skills = [step.skill for step in self.steps]
        if len(set(skills)) != len(skills):
            raise ValueError("each skill may appear at most once in steps")
        if self.steps and self.steps[0].use_previous_output:
            raise ValueError("the first step cannot use a previous output")
        if (
            len(self.steps) == 2
            and not self.steps[1].use_previous_output
            and not all(step.input_text for step in self.steps)
        ):
            raise ValueError("independent steps must each carry their own input_text")
        if self.needs_clarification and not self.clarification_question:
            raise ValueError("clarification_question is required when needs_clarification is true")
        if self.needs_clarification and self.steps:
            raise ValueError("steps must be empty when needs_clarification is true")
        return self

    @property
    def skills(self) -> list[SkillName]:
        """Skill names in execution order (used by the evaluation script)."""
        return [step.skill for step in self.steps]


class MathExtraction(BaseModel):
    """Expression extracted by the calculator's LLM step. The LLM never evaluates it."""

    expression: str | None = Field(
        description="One ASCII arithmetic expression, or null when the text has no calculation."
    )
