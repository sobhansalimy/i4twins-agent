"""LangGraph assembly: router -> skill steps (chained or independent) -> finalize, with fallback.

Flow:
    START -> router --(plan ok)--> <skill of step 0> --> <skill of step 1>? --> finalize -> END
                  \\--(no plan)--> fallback -> END
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from langgraph.graph import END, START, StateGraph

from agent.combine import combine_outputs
from agent.config import Settings
from agent.llm import ChatModel
from agent.router import route_prompt
from agent.schemas import SkillName
from agent.skills.calculator import run_calculator
from agent.skills.chat import run_general_chat
from agent.skills.fallback import run_fallback
from agent.skills.request import SkillRequest, build_request
from agent.skills.summarizer import run_summarizer
from agent.skills.translator import run_translator
from agent.state import AgentState, StepResult

SkillRunner = Callable[[ChatModel, SkillRequest], str]
Node = Callable[[AgentState], dict]


class AgentGraph(Protocol):
    """The part of a compiled graph the application relies on."""

    def invoke(self, input: AgentState) -> AgentState:  # noqa: A002 - mirrors LangGraph
        ...


def _run_calculator(llm: ChatModel, request: SkillRequest) -> str:
    """Adapt the calculator to the common skill signature."""
    return run_calculator(llm, request.text, request.user_language)


SKILL_RUNNERS: dict[SkillName, SkillRunner] = {
    "summarizer": run_summarizer,
    "translator": run_translator,
    "calculator": _run_calculator,
    "general_chat": run_general_chat,
}


# --------------------------------------------------------------------------- routing functions

def route_after_router(state: AgentState) -> str:
    """Go to the fallback when routing produced no executable plan, else to step 0's skill."""
    if state.get("fallback_reason"):
        return "fallback"
    return state["decision"].steps[0].skill


def route_after_skill(state: AgentState) -> str:
    """Run the next planned step, or finish when all steps are done."""
    steps = state["decision"].steps
    index = state["step_index"]
    return steps[index].skill if index < len(steps) else "finalize"


# --------------------------------------------------------------------------- node factories

def _make_router_node(llm: ChatModel, settings: Settings) -> Node:
    def router_node(state: AgentState) -> dict:
        result = route_prompt(
            llm,
            state["user_prompt"],
            confidence_threshold=settings.confidence_threshold,
            max_input_chars=settings.max_input_chars,
        )
        update: dict = {}
        if result.decision is not None:
            update["decision"] = result.decision
        if result.fallback_reason is not None:
            update["fallback_reason"] = result.fallback_reason
        return update

    return router_node


def _make_skill_node(llm: ChatModel, skill: SkillName) -> Node:
    runner = SKILL_RUNNERS[skill]

    def skill_node(state: AgentState) -> dict:
        decision = state["decision"]
        index = state["step_index"]
        outputs = state.get("outputs", [])
        previous = outputs[-1].output if outputs else None
        request = build_request(
            decision.steps[index], state["user_prompt"], decision.user_language, previous
        )
        return {
            "outputs": [StepResult(skill=skill, output=runner(llm, request))],
            "step_index": index + 1,
        }

    return skill_node


def _make_fallback_node(llm: ChatModel) -> Node:
    def fallback_node(state: AgentState) -> dict:
        answer = run_fallback(
            llm, state["user_prompt"], state["fallback_reason"], state.get("decision")
        )
        return {"final_answer": answer}

    return fallback_node


def _finalize_node(state: AgentState) -> dict:
    return {"final_answer": combine_outputs(state["decision"], state["outputs"])}


# --------------------------------------------------------------------------- assembly

def build_graph(llm: ChatModel, settings: Settings) -> AgentGraph:
    """Assemble and compile the agent graph."""
    builder = StateGraph(AgentState)
    skills = list(SKILL_RUNNERS)

    builder.add_node("router", _make_router_node(llm, settings))
    for skill in skills:
        builder.add_node(skill, _make_skill_node(llm, skill))
    builder.add_node("fallback", _make_fallback_node(llm))
    builder.add_node("finalize", _finalize_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", route_after_router, ["fallback", *skills])
    for skill in skills:
        builder.add_conditional_edges(skill, route_after_skill, [*skills, "finalize"])
    builder.add_edge("finalize", END)
    builder.add_edge("fallback", END)
    return builder.compile()


def invoke_agent(graph: AgentGraph, prompt: str) -> AgentState:
    """Run one stateless request through the graph and return the final state."""
    return graph.invoke({"user_prompt": prompt, "step_index": 0, "outputs": []})
