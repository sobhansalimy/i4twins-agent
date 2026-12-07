"""General chat skill."""

from __future__ import annotations

from agent.llm import ChatModel, generate_text
from agent.prompts.chat import CHAT_SYSTEM
from agent.prompts.common import task_message
from agent.skills.request import SkillRequest


def run_general_chat(llm: ChatModel, request: SkillRequest) -> str:
    """Reply conversationally in the user's language."""
    return generate_text(llm, CHAT_SYSTEM, task_message(request.instruction, request.text))
