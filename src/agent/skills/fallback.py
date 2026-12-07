"""Fallback behavior for prompts the router could not turn into an executable plan."""

from __future__ import annotations

from agent.llm import ChatModel
from agent.router import FallbackReason
from agent.schemas import RouterDecision
from agent.skills.chat import run_general_chat
from agent.skills.request import SkillRequest

EMPTY_INPUT_MESSAGE = "Please type a message. / لطفاً یک پیام بنویسید."
INPUT_TOO_LONG_MESSAGE = (
    "Your message is too long. Please shorten it. / "
    "پیام شما بیش از حد طولانی است. لطفاً آن را کوتاه‌تر کنید."
)
_FIXED_MESSAGES = {"empty_input": EMPTY_INPUT_MESSAGE, "input_too_long": INPUT_TOO_LONG_MESSAGE}


def run_fallback(
    llm: ChatModel,
    user_prompt: str,
    reason: FallbackReason,
    decision: RouterDecision | None,
) -> str:
    """Produce a reply when routing did not yield an executable plan.

    - empty or over-long input: a fixed bilingual message (no LLM call)
    - needs clarification: the router's short question, already in the user's language
    - anything else (no skill, low confidence, router failure): best-effort General Chat
    """
    if reason in _FIXED_MESSAGES:
        return _FIXED_MESSAGES[reason]
    if reason == "needs_clarification" and decision is not None and decision.clarification_question:
        return decision.clarification_question
    request = SkillRequest(
        user_prompt=user_prompt,
        instruction="reply helpfully",
        text=user_prompt,
        chained=False,
        user_language=decision.user_language if decision else "en",
    )
    return run_general_chat(llm, request)
