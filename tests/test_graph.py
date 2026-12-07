"""End-to-end graph tests with a scripted LLM (no network). Every LLM call is predictable."""

import json

import pytest
from fakes import ScriptedLLM

from agent.config import Settings
from agent.graph import build_graph, invoke_agent, route_after_router, route_after_skill
from agent.llm import LLMUnavailableError
from agent.schemas import RouterDecision
from agent.state import StepResult

SETTINGS = Settings(api_key="test", max_input_chars=200)


def router_reply(steps, **overrides) -> str:
    data = {
        "user_language": "en",
        "reasoning": "test",
        "steps": steps,
        "confidence": 0.95,
    }
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


def run(llm: ScriptedLLM, prompt: str):
    return invoke_agent(build_graph(llm, SETTINGS), prompt)


SUMMARIZE = {"skill": "summarizer", "instruction": "summarize"}
TRANSLATE_PREVIOUS = {
    "skill": "translator",
    "instruction": "translate the summary to Persian",
    "use_previous_output": True,
    "target_language": "Persian",
}


# ------------------------------------------------------------------ single skill

def test_single_skill_runs_router_then_skill():
    llm = ScriptedLLM([router_reply([SUMMARIZE]), "A short summary."])
    state = run(llm, "Summarize: a long text")
    assert state["final_answer"] == "A short summary."
    assert len(llm.calls) == 2


def test_pure_calculation_needs_only_the_router_call():
    step = {"skill": "calculator", "instruction": "compute"}
    llm = ScriptedLLM([router_reply([step], user_language="fa")])
    state = run(llm, "۱۲ ضربدر ۳")
    assert "۳۶" in state["final_answer"]
    assert len(llm.calls) == 1


# ------------------------------------------------------------------ chained skills

def test_chained_translator_consumes_the_summarizers_output_not_the_original_text():
    llm = ScriptedLLM([router_reply([SUMMARIZE, TRANSLATE_PREVIOUS]), "Short summary.", "خلاصه کوتاه."])
    state = run(llm, "Summarize and translate: ORIGINAL LONG TEXT")
    assert state["final_answer"] == "خلاصه کوتاه."
    translator_input = llm.calls[2][-1].content
    assert "Short summary." in translator_input
    assert "ORIGINAL LONG TEXT" not in translator_input
    assert [r.skill for r in state["outputs"]] == ["summarizer", "translator"]


def test_calculate_then_translate_chain_in_persian():
    steps = [
        {"skill": "calculator", "instruction": "compute 15 percent of 200"},
        {
            "skill": "translator",
            "instruction": "translate the result to English",
            "use_previous_output": True,
            "target_language": "English",
        },
    ]
    llm = ScriptedLLM(
        [
            router_reply(steps, user_language="fa"),
            '{"expression": "(15/100)*200"}',  # calculator's extractor (prose is not an expression)
            "The result is 30.",
        ]
    )
    state = run(llm, "۱۵ درصد از ۲۰۰ چقدر می‌شود؟ جواب را به انگلیسی بنویس")
    assert state["final_answer"] == "The result is 30."
    assert "۳۰" in llm.calls[2][-1].content  # translator received the Persian-digit result


# ------------------------------------------------------------------ independent skills

def test_independent_skills_both_run_and_are_combined():
    steps = [
        {
            "skill": "translator",
            "instruction": "translate to Persian",
            "input_text": "Good morning",
            "target_language": "Persian",
        },
        {"skill": "calculator", "instruction": "compute 15*7", "input_text": "15*7"},
    ]
    llm = ScriptedLLM([router_reply(steps), "صبح بخیر"])
    state = run(llm, "Translate 'Good morning' to Persian and what is 15*7?")
    assert state["final_answer"] == "1. Translation:\nصبح بخیر\n\n2. Calculation:\nResult: 105\n(expression: 15*7)"
    assert "Good morning" in llm.calls[1][-1].content
    assert "15*7" not in llm.calls[1][-1].content


# ------------------------------------------------------------------ fallback behavior

def test_clarification_is_returned_without_running_any_skill():
    reply = router_reply(
        [], needs_clarification=True, clarification_question="Which task do you want?"
    )
    llm = ScriptedLLM([reply])
    state = run(llm, "do it")
    assert state["final_answer"] == "Which task do you want?"
    assert state["fallback_reason"] == "needs_clarification"
    assert len(llm.calls) == 1


def test_low_confidence_falls_back_to_general_chat():
    llm = ScriptedLLM([router_reply([SUMMARIZE], confidence=0.2), "Best-effort answer."])
    state = run(llm, "hmm that thing")
    assert state["final_answer"] == "Best-effort answer."
    assert state["fallback_reason"] == "low_confidence"


def test_unusable_router_output_falls_back_to_general_chat():
    llm = ScriptedLLM(["garbage", "still garbage", "Hello! How can I help?"])
    state = run(llm, "hello?")
    assert state["final_answer"] == "Hello! How can I help?"
    assert state["fallback_reason"] == "router_invalid_output"
    assert "decision" not in state


def test_empty_input_never_calls_the_llm():
    llm = ScriptedLLM([])
    state = run(llm, "   ")
    assert state["fallback_reason"] == "empty_input"
    assert llm.calls == []


def test_over_long_input_never_calls_the_llm():
    llm = ScriptedLLM([])
    state = run(llm, "x" * 201)
    assert state["fallback_reason"] == "input_too_long"
    assert llm.calls == []


def test_provider_outage_surfaces_to_the_caller():
    llm = ScriptedLLM([router_reply([SUMMARIZE]), LLMUnavailableError("rate limited")])
    with pytest.raises(LLMUnavailableError):
        run(llm, "Summarize: text")


# ------------------------------------------------------------------ routing functions

def decision_with(*skills: str) -> RouterDecision:
    steps = [
        {"skill": skill, "instruction": "x", "use_previous_output": index > 0}
        for index, skill in enumerate(skills)
    ]
    return RouterDecision.model_validate(
        {"user_language": "en", "reasoning": "r", "steps": steps, "confidence": 0.9}
    )


def test_route_after_router_goes_to_fallback_or_first_skill():
    assert route_after_router({"fallback_reason": "no_skill"}) == "fallback"
    assert route_after_router({"decision": decision_with("translator", "summarizer")}) == "translator"


def test_route_after_skill_walks_the_plan_then_finishes():
    decision = decision_with("summarizer", "translator")
    done_one = {"decision": decision, "step_index": 1, "outputs": [StepResult(skill="summarizer", output="s")]}
    done_two = {**done_one, "step_index": 2}
    assert route_after_skill(done_one) == "translator"
    assert route_after_skill(done_two) == "finalize"
