"""Command-line interface: single-shot (--prompt, --file, piped stdin) and an interactive loop."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from agent.config import ConfigError, load_settings
from agent.graph import AgentGraph, build_graph, invoke_agent
from agent.llm import LLMUnavailableError, build_llm
from agent.state import AgentState

logger = logging.getLogger(__name__)

PROVIDER_ERROR_MESSAGE = (
    "The language model is unavailable right now (rate limit or network issue). "
    "Please try again in a moment. / "
    "مدل زبانی در حال حاضر در دسترس نیست (محدودیت نرخ یا مشکل شبکه). "
    "لطفاً چند لحظه دیگر دوباره تلاش کنید."
)
UNEXPECTED_ERROR_MESSAGE = (
    "Something went wrong while processing your request. / "
    "هنگام پردازش درخواست شما مشکلی پیش آمد."
)
BANNER = (
    'Multi-skill agent (summarize, translate, calculate, chat). Type "exit" to quit; '
    'start and end a message with """ on its own line for multi-line input.'
)
MULTILINE_DELIMITER = '"""'
EXIT_COMMANDS = frozenset({"exit", "quit", ":q"})
RLM = "\u200f"  # right-to-left mark
_PERSIAN_LETTERS = re.compile(r"[\u0600-\u06FF]")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="agent",
        description="Multi-skill agent: summarize, translate, calculate or chat (English/Persian).",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("-p", "--prompt", help="run a single prompt and exit")
    source.add_argument("-f", "--file", type=Path, help="read the prompt from a UTF-8 file and exit")
    source.add_argument(
        "-i", "--interactive", action="store_true", help="force the interactive loop"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="print routing and step details to stderr"
    )
    parser.add_argument(
        "--rtl",
        action="store_true",
        help="prefix Persian lines with a right-to-left mark (for bidi-aware terminals)",
    )
    return parser


def configure_streams() -> None:
    """Force UTF-8 on standard streams (important for Persian on Windows consoles)."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):  # stream does not allow changing its encoding
            logger.debug("Could not switch %r to UTF-8", stream)


def format_output(text: str, rtl: bool) -> str:
    """Optionally mark Persian lines as right-to-left so bidi-aware terminals lay them out right."""
    if not rtl:
        return text
    return "\n".join(
        RLM + line if _PERSIAN_LETTERS.search(line) else line for line in text.splitlines()
    )


def describe(state: AgentState) -> str:
    """Human-readable trace of routing and step outputs, for --verbose."""
    lines: list[str] = []
    if "fallback_reason" in state:
        lines.append(f"[fallback] reason={state['fallback_reason']}")
    if "decision" in state:
        lines.append("[route] " + state["decision"].model_dump_json(exclude_none=True))
    lines += [f"[{result.skill}] {result.output}" for result in state.get("outputs", [])]
    return "\n".join(lines)


def answer(graph: AgentGraph, prompt: str, verbose: bool) -> str:
    """Run the agent and always return printable text, even when something fails."""
    try:
        state = invoke_agent(graph, prompt)
    except LLMUnavailableError as exc:
        logger.warning("Provider failure: %s", exc)
        return PROVIDER_ERROR_MESSAGE
    except Exception:  # noqa: BLE001 - keep the CLI alive; details go to the log
        logger.exception("Unexpected error while handling a request")
        return UNEXPECTED_ERROR_MESSAGE
    if verbose:
        print(describe(state), file=sys.stderr)
    return state["final_answer"]


def _read_interactive_prompt() -> str | None:
    """Read one prompt (single line, or a \"\"\"-delimited block). None means end of input."""
    try:
        line = input("> ")
    except EOFError:
        return None
    if line.strip() != MULTILINE_DELIMITER:
        return line
    lines: list[str] = []
    while True:
        try:
            next_line = input("... ")
        except EOFError:
            break
        if next_line.strip() == MULTILINE_DELIMITER:
            break
        lines.append(next_line)
    return "\n".join(lines)


def interactive_loop(graph: AgentGraph, verbose: bool, rtl: bool) -> None:
    """Prompt repeatedly until the user types an exit command or ends the input."""
    print(BANNER)
    while True:
        try:
            prompt = _read_interactive_prompt()
        except KeyboardInterrupt:
            print()
            return
        if prompt is None or prompt.strip().lower() in EXIT_COMMANDS:
            return
        print(format_output(answer(graph, prompt, verbose), rtl))


def _single_shot_prompt(args: argparse.Namespace) -> str | None:
    """Return the prompt for non-interactive use, or None to start the interactive loop."""
    if args.interactive:
        return None
    if args.prompt is not None:
        return args.prompt
    if args.file is not None:
        return args.file.read_text(encoding="utf-8")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    return None


def main(argv: Sequence[str] | None = None, *, graph: AgentGraph | None = None) -> int:
    """CLI entry point. ``graph`` can be injected for tests. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    configure_streams()
    if graph is None:
        try:
            settings = load_settings()
        except ConfigError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2
        logging.basicConfig(
            level=os.getenv("LOG_LEVEL", "WARNING").upper(),
            format="%(levelname)s %(name)s: %(message)s",
        )
        graph = build_graph(build_llm(settings), settings)

    try:
        prompt = _single_shot_prompt(args)
    except OSError as exc:
        print(f"Cannot read input: {exc}", file=sys.stderr)
        return 1
    if prompt is not None:
        print(format_output(answer(graph, prompt, args.verbose), args.rtl))
        return 0
    interactive_loop(graph, args.verbose, args.rtl)
    return 0
