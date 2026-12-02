"""Thread-safe pub/sub bus between the voice loop and the web UI.

The voice agents run a *blocking* loop on the main thread (mic -> VAD ->
STT -> engine -> TTS). The web server runs asyncio in its own thread.
``EventBus`` bridges the two:

* ``publish()`` may be called from ANY thread (the voice loop, the web
  thread, worker threads, test code);
* if a loop is attached and the publisher is off-loop, the event is
  dispatched onto the loop via ``call_soon_threadsafe`` so subscriber
  callbacks always run on the web thread (safe for ``queue.put_nowait``);
* with no loop attached (web disabled, tests), callbacks run inline on
  the publishing thread — the bus degrades to a plain observer.

A bounded history (``deque``) lets a browser that connects mid-session
catch up on the recent conversation: the WS handler replays the
``REPLAYABLE`` event types after the ``hello`` frame.

Event vocabulary (all plain dicts, JSON-serialisable):

    {"type": "state",  "state": "listening"|"thinking"|"speaking"|"idle"}
    {"type": "user",   "text": "...", "via": "voice"|"chat"}  final transcript
    {"type": "agent_progress", "step": n, "text": "..."}   the agentic
                     loop's live narration — what it's doing now, in its
                     own words ("Checking the indexed documents…"); the
                     UI's status line, and the duplex session's spoken
                     progress while the turn still runs
    {"type": "answer", "text": "...", "outcome": "...",
                       "verdict": "SUPPORTED"|...,     judge verdict or None
                       "citations": ["prices.csv p.3", ...],
                       "via": "voice"|"chat"}           who asked
    {"type": "greeting", "text": "Hi, I'm Lava. ..."}
    {"type": "interrupted"}                            turn cut by barge-in
    {"type": "duplex", "mode": "full"}                 duplex mode confirmed
    {"type": "upload", "file": "exam.zip", "size": n}  zip stored, not indexed
    {"type": "ingest_start", "file": "exam.zip"}       indexing started
    {"type": "ingest_done", "file": ..., "chunks": n,  indexing finished
                            "files_ok": n, "files_placeholder": n,
                            "duration_s": x}
    {"type": "sources_removed", "file": ..., "chunks": n}  source deleted
    {"type": "chat_flushed", "chat_id": ...}           chat's sources purged
    {"type": "ingest_error", "file": ..., "message": "..."}
    {"type": "source_delete_error", "file": ..., "message": "..."}
    {"type": "chat_flush_error", "chat_id": ..., "message": "..."}
    {"type": "error", "message": "...", "ask": bool, "busy": bool}

Chat-scoped events (upload / ingest_start / ingest_done / ingest_error /
sources_removed / source_delete_error / chat_flushed / chat_flush_error /
answer / user) also carry ``chat_id``: None means the shared default
scope (pre-chat_id clients, the CLI demo path), otherwise the client
session id whose corpus the event concerns.

Client -> server messages (see server.py): ``{"type": "interrupt"}``,
``{"type": "ask", "question": "...", "chat_id": ...}``, ``{"type":
"duplex", "mode": "full"}``, ``{"type": "ingest", "file": "...",
"chat_id": ...}``, ``{"type": "delete_source", "file": "...",
"chat_id": ...}``, ``{"type": "flush_chat", "chat_id": ...}`` and
``{"type": "ping"}``.
"""

from __future__ import annotations

import asyncio
import threading
from collections import deque

# event types replayed to a client that connects mid-session
REPLAYABLE = frozenset({"greeting", "user", "answer", "interrupted",
                        "duplex", "ingest_done", "sources_removed",
                        "chat_flushed"})

# hard cap: nobody reads a 1000-field history, and it shares the WS thread
_MAX_HISTORY = 200


class EventBus:
    def __init__(self, history: int = 100) -> None:
        self._lock = threading.Lock()
        self._subs: list = []  # list[Callable[[dict], None]]
        self._loop: asyncio.AbstractEventLoop | None = None
        self._history: deque[dict] = deque(maxlen=min(history, _MAX_HISTORY))

    # ------------------------------------------------------------------ #
    # subscriber management (call before threads start, or hold the lock) #
    # ------------------------------------------------------------------ #

    def subscribe(self, callback) -> None:
        with self._lock:
            if callback not in self._subs:
                self._subs.append(callback)

    def unsubscribe(self, callback) -> None:
        with self._lock:
            try:
                self._subs.remove(callback)
            except ValueError:
                pass

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Called by the web server on its own loop thread."""
        with self._lock:
            self._loop = loop

    def detach_loop(self) -> None:
        with self._lock:
            self._loop = None

    # ------------------------------------------------------------------ #
    # publishing                                                           #
    # ------------------------------------------------------------------ #

    def publish(self, event: dict) -> None:
        event = dict(event)
        with self._lock:
            self._history.append(event)
            subs = list(self._subs)
            loop = self._loop
        if not subs:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is not None and loop.is_running() and running is not loop:
            # cross-thread: hop onto the web loop
            loop.call_soon_threadsafe(self._dispatch, subs, event)
        else:
            # no loop (web off, tests) or already on the web loop
            self._dispatch(subs, event)

    def recent(self) -> list[dict]:
        """Snapshot of recent REPLAYABLE events (for late joiners)."""
        with self._lock:
            return [dict(e) for e in self._history if e.get("type") in REPLAYABLE]

    @staticmethod
    def _dispatch(subs, event: dict) -> None:
        for cb in subs:
            try:
                cb(event)
            except Exception:  # a broken subscriber must not kill dispatch
                pass
