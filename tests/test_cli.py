"""CLI tests using a fake graph (no network, no LangGraph execution)."""

import io
import sys

import pytest

from agent.cli import (
    PROVIDER_ERROR_MESSAGE,
    UNEXPECTED_ERROR_MESSAGE,
    RLM,
    describe,
    format_output,
    main,
)
from agent.llm import LLMUnavailableError
from agent.state import StepResult


class FakeGraph:
    """Stands in for the compiled graph: records prompts and returns a canned state."""

    def __init__(self, answer="OK", error=None, **extra_state):
        self.answer, self.error, self.extra = answer, error, extra_state
        self.prompts = []

    def invoke(self, state):
        self.prompts.append(state["user_prompt"])
        if self.error:
            raise self.error
        return {"final_answer": self.answer, **self.extra}


def feed_input(monkeypatch, lines):
    """Make input() return ``lines`` in order, then raise EOFError."""
    iterator = iter(lines)

    def fake_input(prompt=""):
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)


# ------------------------------------------------------------------ single shot

def test_prompt_flag_prints_the_answer_and_exits_zero(capsys):
    graph = FakeGraph(answer="سلام!")
    assert main(["-p", "hello"], graph=graph) == 0
    assert capsys.readouterr().out.strip() == "سلام!"
    assert graph.prompts == ["hello"]


def test_file_flag_reads_utf8_text(tmp_path, capsys):
    path = tmp_path / "prompt.txt"
    path.write_text("این متن را خلاصه کن: ...", encoding="utf-8")
    graph = FakeGraph()
    assert main(["-f", str(path)], graph=graph) == 0
    assert graph.prompts == ["این متن را خلاصه کن: ..."]


def test_missing_file_returns_exit_code_one(tmp_path, capsys):
    assert main(["-f", str(tmp_path / "nope.txt")], graph=FakeGraph()) == 1
    assert "Cannot read input" in capsys.readouterr().err


def test_piped_stdin_is_used_as_the_prompt(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("piped prompt"))
    graph = FakeGraph()
    assert main([], graph=graph) == 0
    assert graph.prompts == ["piped prompt"]


def test_prompt_and_file_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        main(["-p", "a", "-f", "b.txt"], graph=FakeGraph())


# ------------------------------------------------------------------ interactive

def test_interactive_loop_answers_until_exit(monkeypatch, capsys):
    feed_input(monkeypatch, ["first", "second", "exit", "never reached"])
    graph = FakeGraph()
    assert main(["-i"], graph=graph) == 0
    assert graph.prompts == ["first", "second"]


def test_interactive_multiline_block_is_sent_as_one_prompt(monkeypatch):
    feed_input(monkeypatch, ['"""', "line one", "line two", '"""', "quit"])
    graph = FakeGraph()
    main(["-i"], graph=graph)
    assert graph.prompts == ["line one\nline two"]


def test_interactive_loop_ends_cleanly_on_end_of_input(monkeypatch):
    feed_input(monkeypatch, ["only"])
    graph = FakeGraph()
    assert main(["-i"], graph=graph) == 0
    assert graph.prompts == ["only"]


# ------------------------------------------------------------------ errors never crash the CLI

def test_provider_failure_prints_a_friendly_bilingual_message(capsys):
    graph = FakeGraph(error=LLMUnavailableError("429"))
    assert main(["-p", "hi"], graph=graph) == 0
    assert capsys.readouterr().out.strip() == PROVIDER_ERROR_MESSAGE


def test_unexpected_error_is_reported_without_a_traceback(capsys):
    graph = FakeGraph(error=RuntimeError("boom"))
    assert main(["-p", "hi"], graph=graph) == 0
    out = capsys.readouterr()
    assert out.out.strip() == UNEXPECTED_ERROR_MESSAGE
    assert "Traceback" not in out.out


# ------------------------------------------------------------------ output formatting

def test_rtl_flag_marks_only_persian_lines():
    formatted = format_output("سلام\nhello", rtl=True)
    assert formatted == f"{RLM}سلام\nhello"


def test_output_is_untouched_without_rtl_flag():
    assert format_output("سلام", rtl=False) == "سلام"


def test_verbose_prints_trace_to_stderr(capsys):
    graph = FakeGraph(
        answer="done",
        outputs=[StepResult(skill="summarizer", output="short")],
        fallback_reason="low_confidence",
    )
    main(["-p", "x", "-v"], graph=graph)
    captured = capsys.readouterr()
    assert captured.out.strip() == "done"
    assert "[fallback] reason=low_confidence" in captured.err
    assert "[summarizer] short" in captured.err


def test_describe_lists_route_and_outputs():
    state = {"outputs": [StepResult(skill="translator", output="سلام")]}
    assert describe(state) == "[translator] سلام"
