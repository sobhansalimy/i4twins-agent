"""Typed state shared by all graph nodes."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel

from agent.router import FallbackReason
from agent.schemas import RouterDecision, SkillName


class StepResult(BaseModel):
    """Output produced by one executed skill."""

    skill: SkillName
    output: str


class AgentState(TypedDict, total=False):
    """Graph state. Nodes return only the keys they update."""

    user_prompt: str
    decision: RouterDecision  # absent when routing failed or the input was rejected
    fallback_reason: FallbackReason  # present only when the fallback node must answer
    step_index: int  # index of the next step in decision.steps
    # Reducer appends: each skill node returns [its_result]; later steps read the last item.
    outputs: Annotated[list[StepResult], operator.add]
    final_answer: str
