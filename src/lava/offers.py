"""File offers: send_file's download cards, served at GET /files/<token>.

``send_file(mode="offer")`` hands a file to the connected browser: an
``offer`` registry mints a one-time-ish token (random, URL-safe, expiring),
the chat log renders a download card (see lava.js "file_offer"), and the
web server resolves the token back to a path when the browser clicks.

Why tokens instead of serving paths directly: the web server's static
handler is deliberately locked to flat filenames (see lava/web/server.py
— path traversal must never form); the agent may offer ANY file it
produced or found, so the mapping lives here, on the server side, and a
client only ever sees an unguessable token — never a path. TTL bounds
how long old offers resolve (the default is one day; the sweep drops
expired entries on add()).
"""

from __future__ import annotations

import re
import secrets
import threading
import time
from pathlib import Path

from lava.defaults import FILE_OFFER_TTL_S

_TOKEN_OK = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_MAX_OFFER_BYTES = 1 << 30          # 1 GiB: same ceiling as uploads


class FileOffers:
    """token -> (path, size, expires_at). Thread-safe (tools run on
    worker threads while the web loop resolves)."""

    def __init__(self, ttl_s: float = FILE_OFFER_TTL_S) -> None:
        self._lock = threading.Lock()
        self._offers: dict[str, tuple[Path, int, float]] = {}
        self._ttl = ttl_s

    def add(self, path: Path) -> tuple[str, str]:
        """Offer a file -> (url, note). Re-offering the same file reuses
        its token: one card per file, not a token per click."""
        path = Path(path)
        size = path.stat().st_size
        with self._lock:
            self._sweep()
            for token, (p, _s, _e) in self._offers.items():
                if p == path and path.exists():
                    return f"/files/{token}", "already offered"
            token = secrets.token_urlsafe(18).replace("-", "x").replace("_", "y")
            while token in self._offers:
                token = secrets.token_urlsafe(18).replace("-", "x").replace("_", "y")
            self._offers[token] = (path, size, time.time() + self._ttl)
        return f"/files/{token}", f"offered until expiry ({int(self._ttl / 3600)}h)"

    def resolve(self, token: str) -> Path | None:
        """token -> Path while the offer lives and the file exists."""
        if not _TOKEN_OK.match(token or ""):
            return None
        with self._lock:
            entry = self._offers.get(token)
            if entry is None:
                return None
            path, size, expires = entry
            if time.time() > expires:
                del self._offers[token]
                return None
        if not path.is_file() or path.stat().st_size > _MAX_OFFER_BYTES:
            return None
        return path

    def _sweep(self) -> None:            # caller holds the lock
        now = time.time()
        dead = [t for t, (_p, _s, e) in self._offers.items() if now > e]
        for t in dead:
            del self._offers[t]
