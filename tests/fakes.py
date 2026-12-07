"""Test doubles shared across test modules."""

from langchain_core.messages import AIMessage


class ScriptedLLM:
    """Minimal stand-in for a chat model that replays canned replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def bind(self, **_kwargs):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply)
