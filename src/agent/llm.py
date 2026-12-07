"""LLM client factory plus text and schema-validated JSON calls."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, TypeVar

import openai
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from agent.config import Settings

logger = logging.getLogger(__name__)

ChatModel = Runnable[Any, BaseMessage]
T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


class LLMUnavailableError(RuntimeError):
    """The provider failed (rate limit, timeout, outage) after all retries."""


class StructuredOutputError(RuntimeError):
    """The model never produced output that validates against the schema."""


def build_llm(settings: Settings) -> ChatOpenAI:
    """Create the OpenRouter-backed chat model.

    Transient errors (429, 5xx, timeouts) are retried with exponential backoff
    by the underlying OpenAI client, up to ``settings.max_retries`` times.
    """
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=settings.temperature,
        timeout=settings.timeout_s,
        max_retries=settings.max_retries,
    )


def invoke_text(llm: ChatModel, messages: list[BaseMessage]) -> str:
    """Call the model and return its text, mapping provider errors to LLMUnavailableError."""
    try:
        response = llm.invoke(messages)
    except openai.OpenAIError as exc:
        raise LLMUnavailableError(f"LLM call failed: {exc}") from exc
    return _as_text(response)


def invoke_structured(
    llm: ChatModel,
    schema: type[T],
    messages: list[BaseMessage],
    *,
    repair_attempts: int = 1,
) -> T:
    """Get a ``schema`` instance from the model, retrying with the validation error on failure.

    The free endpoint offers JSON mode but does not enforce JSON schemas, so the
    schema is described in the prompt and the reply is validated with Pydantic.
    On invalid output the model sees its own reply and the error, then retries.
    """
    json_llm = llm.bind(response_format={"type": "json_object"})
    conversation: list[BaseMessage] = [SystemMessage(content=_schema_instruction(schema)), *messages]

    last_error = "no attempt made"
    for attempt in range(repair_attempts + 1):
        raw = invoke_text(json_llm, conversation)
        try:
            return schema.model_validate_json(_strip_code_fence(raw))
        except ValidationError as exc:
            last_error = _summarize(exc)
            logger.warning("Invalid %s output (attempt %d): %s", schema.__name__, attempt + 1, last_error)
            conversation += [
                AIMessage(content=raw),
                HumanMessage(
                    content=f"Your previous reply was invalid:\n{last_error}\n"
                    "Return only the corrected JSON object."
                ),
            ]
    raise StructuredOutputError(f"{schema.__name__} validation failed: {last_error}")


def generate_text(llm: ChatModel, system: str, user: str, *, empty_retries: int = 1) -> str:
    """Run a system+user prompt and return stripped text, retrying when the reply is empty.

    Free-tier models occasionally return empty content; one retry usually fixes it.
    """
    messages: list[BaseMessage] = [SystemMessage(content=system), HumanMessage(content=user)]
    for _ in range(empty_retries + 1):
        text = invoke_text(llm, messages).strip()
        if text:
            return text
        logger.warning("Empty LLM reply; retrying")
    raise LLMUnavailableError("The model returned an empty response")


def _schema_instruction(schema: type[BaseModel]) -> str:
    """Instruction block that tells the model which JSON shape to return."""
    return (
        "Respond with exactly one JSON object that validates against this JSON Schema. "
        "No prose, no Markdown fences.\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
    )


def _strip_code_fence(raw: str) -> str:
    """Remove a surrounding ```json fence, which some models add despite instructions."""
    text = raw.strip()
    match = _FENCE.match(text)
    return match.group(1) if match else text


def _summarize(exc: ValidationError) -> str:
    """Compact one-line description of validation problems."""
    return "; ".join(
        f"{'.'.join(str(part) for part in err['loc']) or 'root'}: {err['msg']}"
        for err in exc.errors(include_url=False, include_context=False, include_input=False)
    )


def _as_text(message: BaseMessage) -> str:
    """Flatten message content (str or list of content blocks) to plain text."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else str(block.get("text", "")) for block in content
    )
