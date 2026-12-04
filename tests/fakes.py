"""Test doubles the suite shares (no I/O, no network, no models).

``FakeGateway`` scripts the LLM: a queue of replies (or exceptions)
popped one per ``chat`` call, and a record of every (messages, system)
pair it was asked — so the agentic-loop tests can assert on the exact
conversation the loop built.
"""

from __future__ import annotations

from lava.llm import LLMUnavailable


class FakeGateway:
    """A scripted LLM gateway: replies pop in order; record every call."""

    def __init__(self, replies=None, *, available: bool = True) -> None:
        self.replies = list(replies or [])
        self.available = available
        self.calls: list[tuple[list[dict], str]] = []
        self.last_model = "fake-model"

    def chat(self, messages, *, system: str = "", max_tokens: int = 1024,
             json_mode: bool = False):
        self.calls.append(([dict(m) for m in messages], system))
        if not self.replies:
            raise LLMUnavailable("fake gateway is out of replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def complete(self, prompt, *, system: str = "", max_tokens: int = 1024):
        return self.chat([{"role": "user", "text": prompt}],
                         system=system, max_tokens=max_tokens)

