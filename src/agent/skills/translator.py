"""Translator skill."""

from __future__ import annotations

from agent.llm import ChatModel, generate_text
from agent.prompts.common import task_message
from agent.prompts.translator import TARGET_NOT_SPECIFIED, TRANSLATOR_SYSTEM
from agent.skills.request import SkillRequest


def run_translator(llm: ChatModel, request: SkillRequest) -> str:
    """Translate ``request.text`` into the requested language (default rule lives in the prompt)."""
    user_message = task_message(
        request.instruction,
        request.text,
        target_language=request.target_language or TARGET_NOT_SPECIFIED,
    )
    return generate_text(llm, TRANSLATOR_SYSTEM, user_message)
