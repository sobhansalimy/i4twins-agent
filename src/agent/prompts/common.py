"""Helpers shared by all prompts."""

from __future__ import annotations

import re

_USER_INPUT_TAG = re.compile(r"</?\s*user_input\s*>", re.IGNORECASE)


def wrap_user_input(text: str) -> str:
    """Wrap user text in <user_input> tags so prompts can treat it strictly as data.

    Any literal <user_input> tags inside the text are neutralized, so the user
    cannot close the wrapper early and smuggle in instructions.
    """
    sanitized = _USER_INPUT_TAG.sub("[user_input]", text)
    return f"<user_input>\n{sanitized}\n</user_input>"


def task_message(instruction: str, text: str, **fields: str) -> str:
    """Compose the user message for a skill: instruction, optional fields, then the wrapped text.

    Example output::

        <instruction>translate to Persian</instruction>
        <target_language>Persian</target_language>
        <user_input>
        ...text...
        </user_input>
    """
    parts = [f"<instruction>{instruction}</instruction>"]
    parts += [f"<{name}>{value}</{name}>" for name, value in fields.items()]
    parts.append(wrap_user_input(text))
    return "\n".join(parts)
