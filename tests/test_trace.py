"""Tests for the UI-independent demo helpers (no Streamlit, no network)."""

from types import SimpleNamespace

from agent.trace import CountingLLM, build_dot, merge_update, run_with_trace


class FakeStreamingGraph:
    """Mimics ``graph.stream(..., stream_mode='updates')`` of a compiled LangGraph."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.seen_input = None

    def stream(self, initial, stream_mode):
        assert stream_mode == "updates"
        self.seen_input = initial
        yield from self.chunks


class FakeInvokeGraph:
    def invoke(self, initial):
        return {
            **initial,
            "outputs": [SimpleNamespace(skill="calculator", output="Result: 4")],
            "final_answer": "Result: 4",
        }


class FakeLLM:
    def __init__(self):
        self.invocations = 0

    def bind(self, **_kwargs):
        return self

    def invoke(self, _messages):
        self.invocations += 1
        return "ok"


def test_merge_update_appends_outputs_and_overwrites_other_keys():
    state = {"outputs": [1], "step_index": 0}
    merge_update(state, {"outputs": [2], "step_index": 1})
    assert state == {"outputs": [1, 2], "step_index": 1}


def test_run_with_trace_streams_nodes_and_merges_state():
    step = SimpleNamespace(skill="translator", output="صبح بخیر")
    graph = FakeStreamingGraph(
        [
            {"router": {"decision": "D"}},
            {"translator": {"outputs": [step], "step_index": 1}},
            {"finalize": {"final_answer": "صبح بخیر"}},
        ]
    )
    events: list[str] = []
    trace = run_with_trace(graph, "hi", on_event=lambda node, _u: events.append(node))

    assert graph.seen_input == {"user_prompt": "hi", "step_index": 0, "outputs": []}
    assert events == trace.visited == ["router", "translator", "finalize"]
    assert trace.final_answer == "صبح بخیر"
    assert trace.outputs == [step]
    assert trace.fallback_reason is None
    assert trace.seconds >= 0


def test_run_with_trace_handles_fallback_path():
    graph = FakeStreamingGraph(
        [
            {"router": {"fallback_reason": "needs_clarification"}},
            {"fallback": {"final_answer": "What should I do?"}},
        ]
    )
    trace = run_with_trace(graph, "do it")
    assert trace.visited == ["router", "fallback"]
    assert trace.fallback_reason == "needs_clarification"
    assert trace.outputs == []


def test_run_with_trace_without_stream_falls_back_to_invoke():
    trace = run_with_trace(FakeInvokeGraph(), "2+2")
    assert trace.visited == ["router", "calculator", "finalize"]
    assert trace.final_answer == "Result: 4"


def test_counting_llm_counts_calls_through_bind_and_resets():
    inner = FakeLLM()
    llm = CountingLLM(inner)
    llm.invoke([])
    llm.bind(response_format={"type": "json_object"}).invoke([])
    assert llm.calls == 2 == inner.invocations
    llm.reset()
    assert llm.calls == 0


def test_run_with_trace_reports_llm_calls():
    llm = CountingLLM(FakeLLM())

    class GraphThatCallsLLM(FakeStreamingGraph):
        def stream(self, initial, stream_mode):
            llm.invoke([])
            llm.invoke([])
            yield {"finalize": {"final_answer": "x"}}

    trace = run_with_trace(GraphThatCallsLLM([]), "hi", llm=llm)
    assert trace.llm_calls == 2


def test_build_dot_highlights_only_visited_nodes_and_second_step_edge():
    dot = build_dot(["router", "summarizer", "translator", "finalize"])
    assert dot.startswith("digraph agent {") and dot.rstrip().endswith("}")
    assert '"summarizer" -> "translator"' in dot  # taken second-step edge is drawn
    assert '"calculator" [label="calculator" style="filled" fillcolor="#f3f4f6"' in dot  # not visited
    assert '"translator" [label="translator" style="filled" fillcolor="#bbf7d0"' in dot  # visited


def test_build_dot_without_run_has_no_second_step_edges():
    dot = build_dot()
    assert "step 2" not in dot
