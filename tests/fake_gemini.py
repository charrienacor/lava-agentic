"""A fake Gemini ``generateContent`` endpoint (HTTP), for tests.

Stands in for ``https://generativelanguage.googleapis.com``: an
``http.server`` thread that answers ``POST .../models/{m}:generateContent``
with the next reply from a thread-safe queue — a plain string (a
completion) or an ``Exception`` to raise (an HTTP error, a broken
body). It records every request body, so tests can assert on the exact
``contents`` (roles, order) the gateway sent.
"""

from __future__ import annotations

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class ScriptedHTTPError(Exception):
    """A scripted failure with a specific HTTP status: the fake answers
    this code (a plain Exception still means 503). Lets tests exercise
    the gateway's per-status behavior — a 429's longer backoff, a 400's
    no-retry fallthrough — against the real wire."""

    def __init__(self, code: int, message: str = "scripted") -> None:
        super().__init__(f"{code} {message}")
        self.code = code


class FakeGemini:
    """Run on 127.0.0.1:<ephemeral>; ``url_template`` points the
    gateway's ``llm_api_url`` at it."""

    def __init__(self) -> None:
        self.replies: queue.Queue = queue.Queue()
        self.requests: list[dict] = []
        self.fail_all = False
        self._lock = threading.Lock()
        handler = self._make_handler()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self._server.serve_forever,
                                       daemon=True)
        self.thread.start()
        self.port = self._server.server_address[1]

    @property
    def url_template(self) -> str:
        return (f"http://127.0.0.1:{self.port}/v1beta/models/"
                f"{{model}}:generateContent")

    def reply(self, text: str) -> None:
        self.replies.put(text)

    def reset(self) -> None:
        """Drain scripted replies (between tests: leftovers from the
        previous test must not answer this one's)."""
        with self._lock:
            self.requests.clear()
        while True:
            try:
                self.replies.get_nowait()
            except queue.Empty:
                return

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    # ------------------------------------------------------------------ #

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):     # quiet under tests
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                with outer._lock:
                    outer.requests.append(body)
                try:
                    reply = outer.replies.get_nowait()
                    if callable(reply):
                        reply = reply(body)
                except queue.Empty:
                    reply = RuntimeError("no scripted reply")
                if outer.fail_all or isinstance(reply, Exception):
                    self.send_response(getattr(reply, "code", 503))
                    self.end_headers()
                    self.wfile.write(b'{"error": "fake is down"}')
                    return
                payload = {"candidates": [
                    {"content": {"parts": [{"text": str(reply)}]}}]}
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler
