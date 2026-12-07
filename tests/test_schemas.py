"""Schema validation tests for the router decision."""

import pytest
from pydantic import ValidationError

from agent.schemas import RouterDecision


def decision(**overrides):
    """Build a valid single-step decision, with optional overrides."""
    data = {
        "steps": [{"skill": "summarizer", "instruction": "summarize"}],
        "user_language": "en",
        "reasoning": "User wants a summary.",
        "confidence": 0.9,
    }
    data.update(overrides)
    return RouterDecision.model_validate(data)


def step(skill, **extra):
    return {"skill": skill, "instruction": f"do {skill}", **extra}


def test_single_step_is_valid_and_exposes_skills():
    assert decision().skills == ["summarizer"]


def test_chained_two_steps_keep_order():
    d = decision(steps=[step("summarizer"), step("translator", use_previous_output=True)])
    assert d.skills == ["summarizer", "translator"]


def test_independent_two_steps_with_split_inputs():
    d = decision(
        steps=[
            step("translator", input_text="Good morning", target_language="Persian"),
            step("calculator", input_text="15*7"),
        ]
    )
    assert d.skills == ["translator", "calculator"]


def test_empty_steps_are_valid():
    assert decision(steps=[]).skills == []


def test_three_steps_rejected():
    steps = [step("summarizer"), step("translator"), step("calculator")]
    with pytest.raises(ValidationError):
        decision(steps=steps)


def test_duplicate_skill_rejected():
    with pytest.raises(ValidationError, match="at most once"):
        decision(steps=[step("translator"), step("translator")])


def test_first_step_cannot_use_previous_output():
    with pytest.raises(ValidationError, match="first step"):
        decision(steps=[step("translator", use_previous_output=True)])


def test_unknown_skill_rejected():
    with pytest.raises(ValidationError):
        decision(steps=[step("weather")])


@pytest.mark.parametrize("confidence", [-0.1, 1.5])
def test_confidence_out_of_range_rejected(confidence):
    with pytest.raises(ValidationError):
        decision(confidence=confidence)


def test_clarification_requires_question():
    with pytest.raises(ValidationError, match="clarification_question"):
        decision(steps=[], needs_clarification=True)


def test_clarification_excludes_steps():
    with pytest.raises(ValidationError, match="steps must be empty"):
        decision(needs_clarification=True, clarification_question="What do you want?")


def test_clarification_with_question_and_no_steps_is_valid():
    d = decision(steps=[], needs_clarification=True, clarification_question="چه کاری انجام دهم؟")
    assert d.needs_clarification


def test_independent_steps_must_both_carry_input_text():
    with pytest.raises(ValidationError, match="own input_text"):
        decision(steps=[step("translator", input_text="hello"), step("calculator")])


def test_chained_step_needs_no_input_text():
    d = decision(steps=[step("calculator"), step("translator", use_previous_output=True)])
    assert d.steps[1].input_text is None
