"""Tests for combining skill outputs into the final answer."""

from agent.combine import combine_outputs
from agent.schemas import RouterDecision
from agent.state import StepResult


def decision(steps, language="en") -> RouterDecision:
    return RouterDecision.model_validate(
        {"user_language": language, "reasoning": "r", "steps": steps, "confidence": 0.9}
    )


def result(skill, output) -> StepResult:
    return StepResult(skill=skill, output=output)


def test_single_step_returns_its_output():
    d = decision([{"skill": "summarizer", "instruction": "summarize"}])
    assert combine_outputs(d, [result("summarizer", "short")]) == "short"


def test_chained_steps_return_only_the_last_output():
    d = decision(
        [
            {"skill": "summarizer", "instruction": "summarize"},
            {"skill": "translator", "instruction": "translate", "use_previous_output": True},
        ]
    )
    outputs = [result("summarizer", "summary"), result("translator", "ترجمه")]
    assert combine_outputs(d, outputs) == "ترجمه"


INDEPENDENT = [
    {"skill": "translator", "instruction": "translate", "input_text": "hi"},
    {"skill": "calculator", "instruction": "compute", "input_text": "2+2"},
]
INDEPENDENT_OUTPUTS = [result("translator", "سلام"), result("calculator", "Result: 4")]


def test_independent_steps_are_numbered_and_labeled_in_english():
    combined = combine_outputs(decision(INDEPENDENT), INDEPENDENT_OUTPUTS)
    assert combined == "1. Translation:\nسلام\n\n2. Calculation:\nResult: 4"


def test_independent_steps_are_labeled_in_persian_for_persian_users():
    combined = combine_outputs(decision(INDEPENDENT, language="fa"), INDEPENDENT_OUTPUTS)
    assert combined.startswith("1. ترجمه:\n") and "\n\n2. محاسبه:\n" in combined


def test_unknown_language_falls_back_to_english_labels():
    combined = combine_outputs(decision(INDEPENDENT, language="de"), INDEPENDENT_OUTPUTS)
    assert "Translation" in combined
