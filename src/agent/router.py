"""Routing: ask the LLM for a validated plan and decide whether the fallback must handle it."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import ChatModel, StructuredOutputError, invoke_structured
from agent.prompts.common import wrap_user_input
from agent.prompts.router import ROUTER_SYSTEM
from agent.schemas import RouterDecision

logger = logging.getLogger(__name__)

FallbackReason = Literal[
    "empty_input",
    "input_too_long",
    "router_invalid_output",
    "needs_clarification",
    "no_skill",
    "low_confidence",
]


@dataclass(frozen=True)
class RouteResult:
    """Outcome of routing. ``fallback_reason`` is None when the plan can be executed."""

    decision: RouterDecision | None
    fallback_reason: FallbackReason | None


def fallback_reason(decision: RouterDecision, confidence_threshold: float) -> FallbackReason | None:
    """Return why ``decision`` must go to the fallback node, or None if it is executable."""
    if decision.needs_clarification:
        return "needs_clarification"
    if not decision.steps:
        return "no_skill"
    if decision.confidence < confidence_threshold:
        return "low_confidence"
    return None


def route_prompt(
    llm: ChatModel,
    user_prompt: str,
    *,
    confidence_threshold: float,
    max_input_chars: int,
) -> RouteResult:
    """Route ``user_prompt`` to at most two skills.

    Empty or over-long input is rejected without calling the LLM.

    Invalid router output (after one repair attempt) yields a fallback result instead of
    an exception. Provider outages (LLMUnavailableError) propagate: no node can run then.
    """
    if not user_prompt.strip():
        return RouteResult(decision=None, fallback_reason="empty_input")
    if len(user_prompt) > max_input_chars:
        return RouteResult(decision=None, fallback_reason="input_too_long")
    try:
        decision = invoke_structured(
            llm,
            RouterDecision,
            [SystemMessage(content=ROUTER_SYSTEM), HumanMessage(content=wrap_user_input(user_prompt))],
        )
    except StructuredOutputError as exc:
        logger.warning("Router output unusable: %s", exc)
        return RouteResult(decision=None, fallback_reason="router_invalid_output")
    reason = fallback_reason(decision, confidence_threshold)
    logger.info("Routed to %s (confidence %.2f, fallback=%s)", decision.skills, decision.confidence, reason)
    return RouteResult(decision=decision, fallback_reason=reason)
