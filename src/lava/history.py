"""The conversation history — what lava remembers across turns.

The notes scratchpad (tools/memory.py) holds FACTS the agent chose to
keep; this holds the CONVERSATION itself — the user's asks and lava's
answers, per chat, capped and persisted. It is what makes a follow-up
("what about the second one?", "now make it a pdf") resolve: the
agentic loop (lava.agent) reads the recent turns when it plans, so
"it" and "that file" point at the turn that established them.

Design notes:

* one JSON file per chat under ``<data>/history/`` (the browser's own
  localStorage copy dies with the tab; the server's copy is the truth
  the next turn — and the next server restart — reads);
* ``role`` is "user" | "assistant"; interrupted turns still record
  their ask plus an interruption marker, so "go back to what you were
  doing" has something to point at;
* capped at ``_MAX_TURNS`` entries (an old turn never grows the prompt
  without bound) and ``_MAX_CHARS`` per entry (a corpus dump in an
  answer is evidence, not dialogue);
* thread-safe: worker threads append while the web loop reads.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from lava.utils import get_logger

log = get_logger("lava.history")

_MAX_TURNS = 40              # turns kept per chat (recent wins)
_MAX_ENTRY_CHARS = 2000      # one dialogue turn's text cap
_SAFE_SCOPE = re.compile(r"[^A-Za-z0-9._-]+")   # chat ids become filenames


class ConversationHistory:
    """Per-chat dialogue history, persisted, capped, thread-safe."""

    def __init__(self, history_dir: Path, *, max_turns: int = _MAX_TURNS) -> None:
        self.dir = Path(history_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_turns = max_turns
        self._lock = threading.Lock()
        self._scopes: dict[str, list[dict]] = {}

    # ------------------------------------------------------------------ #
    # storage                                                             #
    # ------------------------------------------------------------------ #

    def _path(self, scope: str | None) -> Path:
        name = _SAFE_SCOPE.sub("_", scope or "default")[:80] or "default"
        return self.dir / f"{name}.json"

    def _load(self, scope: str | None) -> list[dict]:
        key = scope or ""
        with self._lock:
            if key in self._scopes:
                return self._scopes[key]
        try:
            data = json.loads(self._path(scope).read_text("utf-8"))
            turns = data if isinstance(data, list) else []
        except (OSError, ValueError):
            turns = []
        with self._lock:
            self._scopes.setdefault(key, turns)
        return turns

    def _persist(self, scope: str | None, turns: list[dict]) -> None:
        try:
            self._path(scope).write_text(
                json.dumps(turns, ensure_ascii=False, indent=1), "utf-8")
        except OSError as exc:               # history is best-effort
            log.warning("history persist failed: %s", exc)

    # ------------------------------------------------------------------ #
    # the API the agent uses                                              #
    # ------------------------------------------------------------------ #

    def add(self, role: str, text: str, scope: str | None = None,
            outcome: str | None = None) -> None:
        """Append one dialogue turn, capped. ``outcome`` records what
        the assistant turn WAS (ANSWERED / WEB_ANSWERED / REFUSED /
        INTERRUPTED / ERROR): the replay triage reads it back — only a
        real answer is worth replaying, and a refusal must never freeze
        over a chat that changed since it was given."""
        turns = self._load(scope)
        entry = {"role": role, "text": (text or "").strip()[:_MAX_ENTRY_CHARS]}
        if outcome:
            entry["outcome"] = outcome
        with self._lock:
            turns.append(entry)
            del turns[:max(0, len(turns) - self.max_turns)]
            snapshot = list(turns)
        self._persist(scope, snapshot)

    def add_user(self, text: str, scope: str | None = None) -> None:
        self.add("user", text, scope)

    def add_assistant(self, text: str, scope: str | None = None,
                      outcome: str | None = None) -> None:
        self.add("assistant", text, scope, outcome)

    def mark_interrupted(self, scope: str | None = None) -> None:
        """The turn was cut (barge-in / Stop): the next plan knows the
        previous ask started but never finished."""
        self.add("assistant", "(the previous turn was interrupted)",
                 scope, outcome="INTERRUPTED")

    def recent(self, scope: str | None = None, n: int = 12) -> list[dict]:
        """The last ``n`` turns, oldest first — what the agentic loop
        feeds its prompt (references and follow-ups resolve from it)."""
        turns = self._load(scope)
        with self._lock:
            snapshot = list(turns)
        return snapshot[-n:] if n > 0 else snapshot

    def purge(self, scope: str | None) -> int:
        """Drop a chat's whole history (the chat was deleted). Returns
        how many turns went."""
        key = scope or ""
        with self._lock:
            turns = self._scopes.pop(key, [])
        try:
            self._path(scope).unlink(missing_ok=True)
        except OSError:
            pass
        return len(turns)
