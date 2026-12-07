"""Tests for structured-output validation, repair and error mapping (no network)."""

import httpx
import openai
import pytest
from fakes import ScriptedLLM
from langchain_core.messages import HumanMessage

from agent.llm import (
    LLMUnavailableError,
    StructuredOutputError,
    generate_text,
    invoke_structured,
)
from agent.schemas import RouterDecision

VALID = (
    '{"steps": [{"skill": "calculator", "instruction": "compute"}], '
    '"user_language": "en", "reasoning": "math", "confidence": 0.95}'
)
INVALID_SKILL = VALID.replace("calculator", "weather")


def run(llm, **kwargs):
    return invoke_structured(llm, RouterDecision, [HumanMessage(content="2+2?")], **kwargs)


def test_valid_reply_needs_one_call():
    llm = ScriptedLLM([VALID])
    assert run(llm).skills == ["calculator"]
    assert len(llm.calls) == 1


def test_markdown_fence_is_stripped():
    assert run(ScriptedLLM([f"```json\n{VALID}\n```"])).skills == ["calculator"]


def test_invalid_reply_is_repaired_with_error_feedback():
    llm = ScriptedLLM([INVALID_SKILL, VALID])
    assert run(llm).skills == ["calculator"]
    feedback = llm.calls[1][-1].content
    assert "invalid" in feedback and "steps.0.skill" in feedback


def test_non_json_reply_is_repaired():
    assert run(ScriptedLLM(["Sure! Here you go.", VALID])).skills == ["calculator"]


def test_gives_up_after_repair_attempts():
    llm = ScriptedLLM([INVALID_SKILL, INVALID_SKILL])
    with pytest.raises(StructuredOutputError):
        run(llm, repair_attempts=1)
    assert len(llm.calls) == 2


def test_provider_errors_become_llm_unavailable():
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    llm = ScriptedLLM([openai.APIConnectionError(request=request)])
    with pytest.raises(LLMUnavailableError):
        run(llm)


def test_generate_text_retries_once_on_empty_reply():
    llm = ScriptedLLM(["  ", " hello \n"])
    assert generate_text(llm, "system", "user") == "hello"
    assert len(llm.calls) == 2


def test_generate_text_gives_up_after_repeated_empty_replies():
    with pytest.raises(LLMUnavailableError, match="empty"):
        generate_text(ScriptedLLM(["", ""]), "system", "user")
