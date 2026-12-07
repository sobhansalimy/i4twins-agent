"""UI-independent helpers for demos: step-by-step execution traces, LLM call counting, graph DOT.

Nothing here imports Streamlit, so the logic is unit-testable and reusable (notebooks, other UIs).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# Order matters: it is the order nodes are drawn in the graph.
SKILL_NODES = ("summarizer", "translator", "calculator", "general_chat")
ALL_NODES = ("router", *SKILL_NODES, "fallback", "finalize")

# node name -> (state key, how it merges). ``outputs`` is the only reducer in AgentState.
_APPEND_KEYS = frozenset({"outputs"})

EventCallback = Callable[[str, dict], None]


class CountingLLM:
    """Wrap a chat model and count ``invoke`` calls (free-tier quota is the scarce resource).

    ``bind`` returns a wrapper that shares the same counter, so calls made through the
    JSON-mode binding used by the router are counted too.
    """

    def __init__(self, inner: Any, counter: list[int] | None = None) -> None:
        self._inner = inner
        self._counter = counter if counter is not None else [0]

    @property
    def calls(self) -> int:
        return self._counter[0]

    def reset(self) -> None:
        self._counter[0] = 0

    def bind(self, **kwargs: Any) -> CountingLLM:
        return CountingLLM(self._inner.bind(**kwargs), self._counter)

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        self._counter[0] += 1
        return self._inner.invoke(*args, **kwargs)


@dataclass
class RunTrace:
    """Everything the UI needs to display one agent run."""

    prompt: str
    state: dict = field(default_factory=dict)
    visited: list[str] = field(default_factory=list)  # node names in execution order
    seconds: float = 0.0
    llm_calls: int | None = None

    @property
    def final_answer(self) -> str:
        return self.state.get("final_answer", "")

    @property
    def decision(self) -> Any | None:
        return self.state.get("decision")

    @property
    def fallback_reason(self) -> str | None:
        return self.state.get("fallback_reason")

    @property
    def outputs(self) -> list[Any]:
        return list(self.state.get("outputs", []))


def merge_update(state: dict, update: dict) -> None:
    """Apply one node update to ``state`` the way LangGraph would (append for reducer keys)."""
    for key, value in update.items():
        if key in _APPEND_KEYS:
            state[key] = [*state.get(key, []), *value]
        else:
            state[key] = value


def run_with_trace(
    graph: Any,
    prompt: str,
    *,
    on_event: EventCallback | None = None,
    llm: CountingLLM | None = None,
) -> RunTrace:
    """Run one stateless request and record which nodes ran.

    Uses the compiled graph's ``stream(..., stream_mode="updates")`` when available so the UI
    can show progress live; falls back to ``invoke`` for simple fakes (no per-node events).
    Provider errors propagate to the caller, which decides how to present them.
    """
    initial = {"user_prompt": prompt, "step_index": 0, "outputs": []}
    trace = RunTrace(prompt=prompt, state=dict(initial))
    if llm is not None:
        llm.reset()
    started = time.perf_counter()

    if hasattr(graph, "stream"):
        for chunk in graph.stream(initial, stream_mode="updates"):
            for node, update in chunk.items():
                update = update or {}
                trace.visited.append(node)
                merge_update(trace.state, update)
                if on_event is not None:
                    on_event(node, update)
    else:
        trace.state = dict(graph.invoke(initial))
        trace.visited = _infer_visited(trace.state)

    trace.seconds = time.perf_counter() - started
    if llm is not None:
        trace.llm_calls = llm.calls
    return trace


def _infer_visited(state: dict) -> list[str]:
    """Best-effort node order when only the final state is known."""
    visited = ["router"]
    if state.get("fallback_reason"):
        return [*visited, "fallback"]
    visited += [result.skill for result in state.get("outputs", [])]
    return [*visited, "finalize"]


FALLBACK_EXPLANATIONS = {
    "empty_input": "The message was empty, so no model was called.",
    "input_too_long": "The message exceeds MAX_INPUT_CHARS, so no model was called.",
    "router_invalid_output": "The router's JSON stayed invalid after one repair attempt; answered by General Chat.",
    "needs_clarification": "The request was too ambiguous; the router's clarifying question is the answer.",
    "no_skill": "No skill matched; answered by General Chat.",
    "low_confidence": "Router confidence was below the threshold; answered by General Chat.",
}


def build_dot(visited: list[str] | None = None, active: str | None = None) -> str:
    """Graphviz DOT source of the agent graph, highlighting visited nodes and edges."""
    visited = visited or []
    seen = set(visited)
    path_edges = set(zip(visited, visited[1:]))

    def node(name: str, label: str | None = None) -> str:
        label = label or name
        if name == active:
            style = 'style="filled,bold" fillcolor="#fde68a" color="#d97706"'
        elif name in seen:
            style = 'style="filled" fillcolor="#bbf7d0" color="#16a34a"'
        else:
            style = 'style="filled" fillcolor="#f3f4f6" color="#9ca3af"'
        return f'  "{name}" [label="{label}" {style}];'

    def edge(src: str, dst: str, label: str = "") -> str:
        hit = (src, dst) in path_edges
        attrs = [f'color="{"#16a34a" if hit else "#9ca3af"}"', f'penwidth={2.5 if hit else 1}']
        if label:
            attrs.append(f'label="{label}" fontsize=10')
        return f'  "{src}" -> "{dst}" [{" ".join(attrs)}];'

    lines = [
        "digraph agent {",
        '  rankdir=LR; bgcolor="transparent";',
        '  node [shape=box fontname="Helvetica" fontsize=12 margin="0.15,0.08"];',
        '  edge [fontname="Helvetica"];',
        '  "START" [shape=circle label="" width=0.2 style=filled fillcolor="#374151"];',
        '  "END" [shape=doublecircle label="" width=0.2 style=filled fillcolor="#374151"];',
        node("router"),
        *[node(skill) for skill in SKILL_NODES],
        node("fallback"),
        node("finalize"),
        '  "START" -> "router";',
    ]
    lines.append(edge("router", "fallback", "no plan"))
    for skill in SKILL_NODES:
        lines.append(edge("router", skill))
        lines.append(edge(skill, "finalize"))
    # skill -> skill (second step) edges, drawn only when actually taken to keep the graph readable
    for src, dst in sorted(path_edges):
        if src in SKILL_NODES and dst in SKILL_NODES:
            lines.append(edge(src, dst, "step 2"))
    lines += [edge("fallback", "END"), edge("finalize", "END"), "}"]
    return "\n".join(lines)
