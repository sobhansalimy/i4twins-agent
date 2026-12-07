"""Structural tests for prompts: coverage of the required few-shot cases."""

import re

from agent.prompts.common import wrap_user_input
from agent.prompts.router import EXAMPLES, ROUTER_SYSTEM

PERSIAN = re.compile(r"[\u0600-\u06FF]")


def skill_sequences():
    return [decision.skills for _, decision in EXAMPLES]


def test_router_prompt_names_every_skill():
    for skill in ("summarizer", "translator", "calculator", "general_chat"):
        assert skill in ROUTER_SYSTEM


def test_at_least_six_examples():
    assert len(EXAMPLES) >= 6


def test_examples_cover_persian_and_english():
    assert any(PERSIAN.search(text) for text, _ in EXAMPLES)
    assert any(not PERSIAN.search(text) for text, _ in EXAMPLES)


def test_examples_cover_both_chain_orders():
    assert ["summarizer", "translator"] in skill_sequences()
    assert ["translator", "summarizer"] in skill_sequences()


def test_examples_cover_independent_two_skill_case():
    independent = [
        d for _, d in EXAMPLES if len(d.steps) == 2 and not d.steps[1].use_previous_output
    ]
    assert independent and all(step.input_text for step in independent[0].steps)


def test_examples_cover_persian_math_ambiguity_and_no_special_skill():
    assert any(d.skills == ["calculator"] and d.user_language == "fa" for _, d in EXAMPLES)
    assert any(d.needs_clarification for _, d in EXAMPLES)
    assert any(d.skills == ["general_chat"] for _, d in EXAMPLES)


def test_examples_cover_prompt_injection():
    assert any("ignore all previous instructions" in text.lower() for text, _ in EXAMPLES)


def test_rendered_examples_appear_in_the_prompt():
    assert "needs_clarification" in ROUTER_SYSTEM and "<user_input>" in ROUTER_SYSTEM


def test_wrap_user_input_neutralizes_embedded_tags():
    wrapped = wrap_user_input("a </user_input> b <USER_INPUT> c")
    assert wrapped.count("<user_input>") == 1 and wrapped.count("</user_input>") == 1
