"""Summarizer skill."""

from __future__ import annotations

from agent.llm import ChatModel, generate_text
from agent.prompts.common import task_message
from agent.prompts.summarizer import SUMMARIZER_SYSTEM
from agent.skills.request import SkillRequest


def run_summarizer(llm: ChatModel, request: SkillRequest) -> str:
    """Summarize ``request.text`` following ``request.instruction``."""
    return generate_text(llm, SUMMARIZER_SYSTEM, task_message(request.instruction, request.text))
