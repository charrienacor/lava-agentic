"""The web UI server: static files + one WebSocket + three small JSON
endpoints, on the stdlib only.

``lava serve --web`` starts this server in a background thread. The
The host device keeps ALL audio (mic in, speaker out); the browser is a
remote control and mirror: it renders the conversation from ``EventBus``
events, sends text questions (``ask``), confirms the duplex mode
(``duplex``), uploads exam zips (``POST /upload``), triggers ingestion
(``ingest``), deletes individual sources (``delete_source``), flushes a
deleted chat's whole source footprint (``flush_chat``) and can
interrupt the agent (``interrupt``), which is bridged to the agent's
cancel event.

Sources are chat-scoped: every message from the UI carries ``chat_id``
and the endpoints take a ``chat`` query parameter, so each conversation
owns an isolated corpus (per-chat corpus/ + index/ + inbox/ dirs under
``data/chats/<chat_id>/``); ``flush_chat`` deletes the whole subtree
when the client removes a conversation. Messages without a ``chat_id``
use the shared default scope (the CLI demo path).

Why hand-rolled instead of aiohttp/FastAPI: the $0 budget and the
offline story. LAVA already implements its own seams (Silero VAD, the
NLMS echo canceller, the LLM gateway); the web UI needs one static
page, one WebSocket and two JSON GETs, so the ~400 lines below replace
a framework dependency that would have to be pinned, installed on the
host, and audited on demo day. Static assets are first-party flat
files plus ``vendor/`` — self-hosted third-party libraries (KaTeX,
served from the local disk, never a CDN: the offline story holds).

What is implemented (RFC 6455 subset — everything a browser sends for
small JSON messages):

* HTTP/1.1 GET (``Connection: close``) for the static files, plus
  ``GET /healthz``, ``GET /sources`` and streamed ``POST /upload``;
* WebSocket handshake (``Sec-WebSocket-Accept`` = base64(SHA1(key + GUID)));
* client frames are unmasked, server frames unmasked, text opcode only,
  ping/pong, close, continuation frames, 1 MiB payload cap;
* no extensions, no compression, no TLS — the host is reached over the
  LAN. Bind 127.0.0.1 if that bothers you (``webui.host``).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import socket
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path

from lava.defaults import GREETING
from lava.utils import get_logger, split_sentences
from lava.web.auth import (
    AuthError,
    CLEAR_COOKIE,
    GoogleAuth,
    cookie_header,
    parse_cookies,
)
from lava.web.events import EventBus

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_WS_PAYLOAD = 1 << 20  # 1 MiB: JSON events are ~100 bytes
_MAX_HEADERS = 64
# upload guard rails: a 1 GB exam zip over the LAN is the design ceiling
_MAX_UPLOAD_BYTES = 1 << 30
_UPLOAD_TIMEOUT_S = 600.0
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
# what the ingest pipeline can index: a corpus archive or any single
# document the format router knows. Anything else gets a clear 415 instead
# of a surprise .zip rename it cannot be.
_UPLOAD_EXTS = {
    ".zip",                       # a corpus archive
    ".pdf", ".docx", ".pptx", ".epub", ".html", ".htm",
    ".xlsx", ".xlsm", ".csv", ".md", ".txt", ".png", ".jpg", ".jpeg",
}
# questions come from the same trust boundary as the mic; 4 k chars is
# far above anything spoken, and keeps the LLM prompt bounded
_MAX_QUESTION_CHARS = 4000
# chat ids are client-generated session keys (lava.js newSession);
# only a safe charset keeps them usable as corpus subdirectory names
_SAFE_CHAT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _valid_chat_id(msg: dict) -> str | None:
    """Chat id from an inbound WS message, or None when absent/invalid.

    A missing chat_id is not an error (older clients / the CLI demo path):
    such requests fall back to the shared default scope. An INVALID one
    (bad characters, too long) is rejected so it can never reach the
    filesystem as a path component."""
    cid = msg.get("chat_id")
    if cid is None or cid == "":
        return None
    cid = str(cid)
    if not _SAFE_CHAT_ID.match(cid):
        return False          # sentinel: malformed, caller errors out
    return cid

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
    ".woff2": "font/woff2",
}

# static/ is one flat directory of first-party assets. The single
# exception is vendor/ — self-hosted third-party libraries (KaTeX + its
# fonts) whose dist layout needs subdirectories. Its path segments are
# strictly whitelisted: plain filenames only, no leading dot, no
# separators, so a request can never traverse outside static/vendor/.
_VENDOR_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

_REASONS = {200: "OK", 302: "Found", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed",
            413: "Payload Too Large", 500: "Internal Server Error", 501: "Not Implemented",
            503: "Service Unavailable"}


def ws_accept(key: str) -> str:
    """Sec-WebSocket-Accept for the handshake (RFC 6455 s1.3)."""
    digest = hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


# interfaces that must never be advertised as the UI address: tunnels and
# virtual bridges own IPs a browser cannot reach (the classic "printed URL
# does not open" on a laptop behind a VPN: the route probe happily returns
# the utun address, which not even the laptop itself can connect to)
_TUNNEL_IF = (
    "lo", "utun", "tun", "tap", "gif", "stf", "awdl", "llw", "p2p",
    "bridge", "br-", "veth", "docker", "virbr", "vmnet", "wg", "zip",
)


def _ip_addr_ips() -> list[str]:
    """IPv4 addresses of real interfaces on Linux (``ip -o -4 addr``)."""
    try:
        out = subprocess.run(
            ["ip", "-o", "-4", "addr", "show"], capture_output=True,
            text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    ips: list[str] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4 or parts[2] != "inet" or "scope global" not in line:
            continue
        if parts[1].startswith(_TUNNEL_IF):
            continue
        ip = parts[3].split("/")[0]
        if not ip.startswith(("127.", "169.254.")):
            ips.append(ip)
    return ips


def _ifconfig_ips() -> list[str]:
    """IPv4 addresses of real interfaces on macOS/BSD (``ifconfig -a``)."""
    try:
        out = subprocess.run(
            ["ifconfig", "-a"], capture_output=True, text=True, timeout=5
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    ips: list[str] = []
    ifname = ""
    for line in out.splitlines():
        m = re.match(r"([A-Za-z0-9@._-]+):\s", line)
        if m:
            ifname = m.group(1)
            continue
        m = re.match(r"\s*inet (\d+\.\d+\.\d+\.\d+)", line)
        if not m or not ifname or ifname.startswith(_TUNNEL_IF):
            continue
        ip = m.group(1)
        if not ip.startswith(("127.", "169.254.")):
            ips.append(ip)
    return ips


def lan_ip() -> str:
    """Best-effort LAN address of this host, for printing the UI URL.

    Real interfaces (Wi-Fi / ethernet) win over tunnels: the UDP route
    probe below follows the default route, which behind a VPN points at
    the tunnel's own address — unreachable even from a browser on the
    same machine. The probe stays as the no-tools fallback (it is also
    what a plain Pi with one interface would have answered anyway).
    """
    for finder in (_ip_addr_ips, _ifconfig_ips):
        ips = finder()
        if ips:
            return ips[0]
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))  # never sent, just routes
            return s.getsockname()[0]
        finally:
            s.close()
    except OSError:
        return "127.0.0.1"


class AskBusyError(RuntimeError):
    """Raised by an ``ask`` handler when a previous turn is still running."""


# --------------------------------------------------------------------------- #
# WebSocket framing                                                             #
# --------------------------------------------------------------------------- #


async def send_frame(writer: asyncio.StreamWriter, opcode: int, payload: bytes) -> None:
    """One unmasked server frame. A single ``write`` per frame keeps
    concurrent tasks from interleaving bytes."""
    frame = bytearray([0x80 | opcode])  # FIN + opcode
    n = len(payload)
    if n < 126:
        frame.append(n)
    elif n < 1 << 16:
        frame.append(126)
        frame += n.to_bytes(2, "big")
    else:
        frame.append(127)
        frame += n.to_bytes(8, "big")
    frame += payload
    writer.write(bytes(frame))
    await writer.drain()


async def send_text(writer: asyncio.StreamWriter, text: str) -> None:
    await send_frame(writer, 0x1, text.encode("utf-8"))


async def read_frame(reader: asyncio.StreamReader) -> tuple[bool, int, bytes]:
    """Parse one frame -> (fin, opcode, unmasked payload)."""
    head = await reader.readexactly(2)
    b1, b2 = head[0], head[1]
    fin, opcode = bool(b1 & 0x80), b1 & 0x0F
    masked, length = bool(b2 & 0x80), b2 & 0x7F
    if length == 126:
        length = int.from_bytes(await reader.readexactly(2), "big")
    elif length == 127:
        length = int.from_bytes(await reader.readexactly(8), "big")
    if length > _MAX_WS_PAYLOAD:
        raise ConnectionError(f"websocket frame too large ({length} bytes)")
    mask = await reader.readexactly(4) if masked else b""
    data = await reader.readexactly(length) if length else b""
    if masked and data:
        data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
    return fin, opcode, data


# --------------------------------------------------------------------------- #
# Server                                                                        #
# --------------------------------------------------------------------------- #


class WebServer:
    """Serves the web UI. Lifecycle: ``start()`` -> ``stop()`` (idempotent).

    All callbacks are optional; the server degrades to a static mirror
    when they are absent (that is what ``?demo=1``-style previews use).

    ``hello``      optional callable -> dict merged into the first WS event
                   (duplex mode, llm description, stt model, corpus info...).
    ``interrupt``  optional no-arg callable invoked when a browser sends
                   ``{"type": "interrupt"}`` (runs on the web thread; set a
                   threading.Event, don't block).
    ``ask``        optional callable ``ask(question) -> dict`` answering a
                   typed question through the validated pipeline. Run on a
                   worker thread so a slow LLM never blocks the web loop;
                   the result is broadcast to every tab as an ``answer``
                   event. If the callable raises ``AskBusyError`` the error
                   event carries ``busy: true``.
    ``set_duplex`` optional callable ``set_duplex(mode)`` validating the
                   voice loop's turn-taking mode ("full"). Rejected
                   modes produce an error event.
``ingest``     optional callable ``ingest(name, chat_id) -> dict`` that
               indexes an uploaded zip into that CHAT's corpus (sources
               are chat-scoped: each conversation owns its documents,
               indexes and caches — see the ``chat_id`` threading below).
               Also runs on a worker thread (indexing takes minutes); the
               dict result is broadcast as an ``ingest_done`` event.
``delete_source`` optional callable ``delete_source(name, chat_id) -> dict``
               that removes one source file from that chat's corpus (panel
               delete button). Runs on a worker thread like ingest; the
               dict result is broadcast as a ``sources_removed`` event.
``flush_chat``  optional callable ``flush_chat(chat_id) -> dict`` that
               purges EVERY trace of a deleted chat's sources: corpus
               lines, indexes, embeddings, uploaded files and caches.
               Triggered by the WS ``flush_chat`` message when the client
               deletes a chat; the result is broadcast as
               ``chat_flushed``.
    ``sources``    optional callable ``sources(chat_id=None) -> list`` of
                   source-file summaries for the Sources panel (see ``GET
                   /sources?chat=...``). Chat-scoped like ingest.
    ``upload_dir`` directory uploaded zips are streamed into (default:
                   ``<data_root>/inbox``). Created on demand.
    ``file_offers`` optional ``lava.offers.FileOffers``: send_file's
                   download cards resolve at ``GET /files/<token>``
                   (tokens, never paths — the static handler's no-traversal
                   rule stays intact; see lava.offers).
    ``auth``       optional ``GoogleAuth`` enabling Google Sign-In
                   (``GET /auth/google`` + callback + ``/auth/me`` +
                   ``/auth/logout``): an OAuth 2.0 authorization-code
                   flow with PKCE and server-side ID-token verification.
                   Sessions are cookie-based and in-memory; when
                   unconfigured the flow is refused with setup
                   instructions (see lava.web.auth).

Chat scoping: every WS message from lava.js carries ``chat_id`` (the
client session id), and GET/POST endpoints take ``chat`` as a query
parameter or multipart field. A message without one uses the shared
default scope, which keeps old clients and the CLI demo path working.
"""

    def __init__(
        self,
        bus: EventBus,
        *,
        host: str = "0.0.0.0",
        port: int = 8000,
        hello=None,
        interrupt=None,
        ask=None,
        set_duplex=None,
        ingest=None,
        delete_source=None,
        flush_chat=None,
        sources=None,
        upload_dir: Path | None = None,
        static_dir: Path | None = None,
        file_offers=None,
        tts_synth=None,
        duplex=None,
        auth: GoogleAuth | None = None,
    ) -> None:
        self.bus = bus
        self.host = host
        self.port = port
        self.hello = hello
        self.interrupt = interrupt
        self.ask = ask
        self.set_duplex = set_duplex
        self.ingest = ingest
        self.delete_source = delete_source
        self.flush_chat = flush_chat
        self.sources = sources
        self.upload_dir = Path(upload_dir) if upload_dir else None
        self.static_dir = Path(static_dir) if static_dir else Path(__file__).parent / "static"
        self.file_offers = file_offers
        # per-sentence synth(text) -> wav bytes (Piper, wired by the CLI
        # when the binary + voice pair exist) — None means the browser
        # speaks with its own system voice (GET /tts answers 503)
        self.tts_synth = tts_synth
        # lava.web.duplex.DuplexServer | None — the browser's streaming
        # full-duplex (mic PCM in over binary WS frames, streaming ASR
        # events + TTS chunks back). None / unavailable: the browser
        # keeps its Web Speech duplex, nothing changes for it.
        self.duplex = duplex
        self.auth = auth
        self.log = get_logger("lava.web")
        self._thread: threading.Thread | None = None
        self._clients: set[asyncio.Queue] = set()
        self._ready = threading.Event()
        self._stop_flag = threading.Event()
        self._error: Exception | None = None
        # serialises long jobs (ask / ingest): one at a time, on purpose —
        # small boards have little RAM and one pipeline resident
        self._jobs: dict[str, asyncio.Queue] = {}

    # ------------------------------------------------------------------ #
    # lifecycle (called from the main / voice-loop thread)                #
    # ------------------------------------------------------------------ #

    def start(self, timeout: float = 5.0) -> int:
        """Start the server thread; returns the bound port."""
        self._thread = threading.Thread(target=self._run, name="lava-web", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            self.stop()
            raise RuntimeError(f"web UI did not start within {timeout}s")
        if self._error is not None:
            self.stop()
            raise RuntimeError(f"web UI failed to bind {self.host}:{self.port}: {self._error}")
        return self.port

    def stop(self) -> None:
        self._stop_flag.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.bus.unsubscribe(self._broadcast)
        self.bus.detach_loop()

    @property
    def url(self) -> str:
        return f"http://{lan_ip()}:{self.port}/"

    # ------------------------------------------------------------------ #
    # internals (web thread)                                              #
    # ------------------------------------------------------------------ #

    def _run(self) -> None:
        try:
            asyncio.run(self._serve())
        except Exception as exc:  # defensive: never kill the process
            self._error = exc
        finally:
            self._ready.set()

    async def _serve(self) -> None:
        loop = asyncio.get_running_loop()
        self.bus.attach_loop(loop)
        self.bus.subscribe(self._broadcast)
        try:
            server = await asyncio.start_server(self._handle_conn, self.host, self.port)
        except OSError as exc:
            self._error = exc
            return
        self.port = server.sockets[0].getsockname()[1]
        self._ready.set()
        self.log.info("web UI on http://%s:%d/", self.host, self.port)
        try:
            while not self._stop_flag.is_set():
                await asyncio.sleep(0.2)
        finally:
            server.close()
            await server.wait_closed()

    def _broadcast(self, event: dict) -> None:
        """Bus subscriber: fan an event out to every connected browser."""
        for q in list(self._clients):
            q.put_nowait(event)

    # ------------------------------------------------------------------ #
    # HTTP side                                                            #
    # ------------------------------------------------------------------ #

    async def _handle_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, target, headers = await self._read_request(reader)
        except Exception:
            writer.close()
            return
        split = urllib.parse.urlsplit(target)
        path = urllib.parse.unquote(split.path)
        try:
            if path == "/ws":
                if "websocket" not in headers.get("upgrade", "").lower():
                    await self._respond(writer, 400, b"expected a websocket upgrade")
                else:
                    try:
                        await self._ws_session(reader, writer, headers)
                        return  # session already closed the transport
                    except (ConnectionError, asyncio.IncompleteReadError):
                        pass  # browser dropped / mid-frame disconnect
                    except Exception as exc:
                        self.log.debug("ws session error: %s", exc)
            elif path == "/healthz":
                await self._respond(writer, 200, b'{"ok": true}', "application/json")
            elif path == "/tts" and method == "GET":
                await self._tts_wav(writer, split)
            elif path == "/sources":
                q = urllib.parse.parse_qs(split.query)
                chat = (q.get("chat") or [None])[0]
                if chat is not None and not _SAFE_CHAT_ID.match(str(chat)):
                    await self._respond(writer, 400,
                                        b'{"error": "invalid chat id"}',
                                        "application/json")
                    return
                body = await self._sources_json(chat)
                await self._respond(writer, 200, body, "application/json")
            elif path.startswith("/files/"):
                # send_file's download cards: token -> offered file (see
                # lava.offers — tokens, never paths, so the static
                # handler's no-traversal rule stays intact)
                await self._file_download(writer, path[len("/files/"):])
            elif path == "/auth/me":
                await self._auth_me(writer, headers)
            elif path == "/auth/logout":
                await self._auth_logout(writer, headers)
            elif path == "/auth/google" and method == "GET":
                await self._auth_begin(writer, headers)
            elif path == "/auth/google/callback" and method == "GET":
                await self._auth_callback(writer, split, headers)
            elif path.startswith("/auth/"):
                await self._respond(writer, 404, b"not found")
            elif path == "/upload":
                if method != "POST":
                    await self._respond(writer, 405, b"POST only")
                else:
                    q = urllib.parse.parse_qs(split.query)
                    chat = (q.get("chat") or [None])[0]
                    if chat is not None and not _SAFE_CHAT_ID.match(str(chat)):
                        await self._respond(writer, 400,
                                            b'{"error": "invalid chat id"}',
                                            "application/json")
                        return
                    await self._upload(reader, writer, headers, chat)
            elif method != "GET":
                await self._respond(writer, 405, b"GET only")
            else:
                await self._static(writer, path)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _read_request(self, reader: asyncio.StreamReader) -> tuple[str, str, dict[str, str]]:
        line = await reader.readline()
        parts = line.decode("latin-1").split()
        if len(parts) != 3:
            raise ValueError("malformed request line")
        method, target = parts[0], parts[1]
        headers: dict[str, str] = {}
        while len(headers) < _MAX_HEADERS:
            raw = await reader.readline()
            if raw in (b"\r\n", b"\n", b""):
                break
            key, sep, value = raw.decode("latin-1").partition(":")
            if sep:
                headers[key.strip().lower()] = value.strip()
        else:
            raise ValueError("too many headers")
        return method, target, headers

    async def _respond(self, writer, status: int, body: bytes,
                       ctype: str = "text/plain; charset=utf-8",
                       extra_headers: list[tuple[str, str]] | None = None) -> None:
        reason = _REASONS.get(status, "Error")
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {ctype}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Cache-Control: no-store\r\n"
            "Connection: close\r\n"
        )
        for name, value in (extra_headers or []):
            head += f"{name}: {value}\r\n"
        head += "\r\n"
        writer.write(head.encode("latin-1") + body)
        await writer.drain()

    async def _redirect(self, writer, location: str,
                        set_cookies: list[str] | None = None) -> None:
        """302 with optional Set-Cookie headers (auth flows)."""
        extra = [("Set-Cookie", c) for c in (set_cookies or [])]
        extra.append(("Location", location))
        await self._respond(writer, 302, b"", "text/plain; charset=utf-8", extra)

    async def _static(self, writer, path: str) -> None:
        rel = "index.html" if path == "/" else path.lstrip("/")
        f = None
        if rel.startswith("vendor/"):
            # vendored libraries live in subdirectories (vendor/katex/...):
            # every segment must be a plain whitelisted filename, so
            # traversal ("..", "..%2f") can never form — a segment cannot
            # contain a separator and cannot start with a dot
            segs = rel.split("/")
            if (len(segs) >= 2
                    and all(_VENDOR_SEGMENT.fullmatch(s) for s in segs)):
                f = self.static_dir.joinpath(*segs)
        elif ("/" not in rel and "\\" not in rel and ".." not in rel
                and "\x00" not in rel):
            # everything else: static/ is one flat directory — anything
            # nested or relative is a 404
            f = self.static_dir / rel
        if f is None or not f.is_file():
            await self._respond(writer, 404, b"not found")
            return
        ctype = _CONTENT_TYPES.get(f.suffix.lower(), "application/octet-stream")
        await self._respond(writer, 200, f.read_bytes(), ctype)

    # ------------------------------------------------------------------ #
    # sources + upload                                                     #
    # ------------------------------------------------------------------ #

    async def _sources_json(self, chat: str | None = None) -> bytes:
        """Corpus summary for the Sources panel: files, chunk counts,
        upload/ingest state. Degrades to an empty list without a callback.
        ``chat`` scopes the listing to one conversation's documents (a
        chat only ever sees its own sources)."""
        sources: list = []
        if callable(self.sources):
            try:
                sources = self.sources(chat) or []
            except Exception as exc:
                self.log.warning("sources callback failed: %s", exc)
                sources = []
        return json.dumps({"sources": sources}, ensure_ascii=False).encode("utf-8")

    async def _file_download(self, writer, token: str) -> None:
        """GET /files/<token> -> one offered file (send_file's cards).

        The token, not a path, rides in the url: the offer registry
        (lava.offers) resolved it server-side, so the static handler's
        flat-filename rule never sees a traversal candidate. Expired or
        unknown tokens 404 with a plain explanation (the card in the
        chat log says as much when clicked).
        """
        offers = getattr(self, "file_offers", None)
        resolved = offers.resolve(token) if offers is not None else None
        if resolved is None:
            await self._respond(
                writer, 404,
                b'{"error": "no such file offer (it may have expired)"}',
                "application/json")
            return
        try:
            data = resolved.read_bytes()
        except OSError as exc:
            self.log.warning("file offer read failed: %s", exc)
            await self._respond(writer, 500, b'{"error": "file gone"}',
                                "application/json")
            return
        safe_name = _SAFE_NAME.sub("_", resolved.name) or "download"
        self.log.info("file offer served: %s (%d KB)", safe_name, len(data) // 1024)
        await self._respond(writer, 200, data, "application/octet-stream",
                            [("Content-Disposition",
                              f'attachment; filename="{safe_name}"')])

    # ------------------------------------------------------------------ #
    # Google Sign-In (see lava.web.auth)                                   #
    # ------------------------------------------------------------------ #

    def _session_user(self, headers: dict[str, str]):
        if self.auth is None:
            return None
        sid = parse_cookies(headers.get("cookie", "")).get("lava_sid")
        return self.auth.sessions.get(sid)

    async def _auth_me(self, writer, headers: dict[str, str]) -> None:
        user = self._session_user(headers)
        body = json.dumps({
            "user": user.as_dict() if user else None,
            "google_configured": bool(self.auth and self.auth.configured),
        }, ensure_ascii=False).encode("utf-8")
        await self._respond(writer, 200, body, "application/json")

    async def _auth_begin(self, writer, headers: dict[str, str]) -> None:
        """GET /auth/google — bounce to Google's consent screen. Without
        credentials the flow is refused with setup instructions: the
        server never fakes a Google session."""
        if self.auth is None:
            await self._respond(writer, 501, b"sign-in not enabled on this instance")
            return
        if not self.auth.configured:
            await self._respond(
                writer, 503,
                b"Google Sign-In is not configured: set webui.oauth_client_id + "
                b"webui.oauth_client_secret (lava.toml, settings.yaml, or the "
                b"GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET environment), and "
                b"register <base>/auth/google/callback in the Google Cloud console.")
            return
        redirect_uri = self.auth.redirect_uri(headers.get("host", ""))
        if redirect_uri is None:
            await self._respond(
                writer, 400,
                b"Google only accepts plain-http redirect URIs on localhost. "
                b"Browsing from the LAN? set webui.oauth_redirect_base to your "
                b"https base URL and register it in the Google Cloud console.")
            return
        await self._redirect(writer, self.auth.begin(redirect_uri))

    async def _auth_callback(self, writer, split, headers: dict[str, str]) -> None:
        """GET /auth/google/callback?code&state — the consent round trip.

        The exchange (token POST + JWKS fetch + RS256 verification, ~1 s
        of blocking network work) runs on a worker thread to keep the
        web loop responsive."""
        if self.auth is None or not self.auth.configured:
            await self._respond(writer, 404, b"sign-in not configured")
            return
        q = urllib.parse.parse_qs(split.query)
        code = (q.get("code") or [""])[0]
        state = (q.get("state") or [""])[0]
        if "error" in q or not code:
            # user backed out of consent, or Google refused
            await self._redirect(writer, "/?auth=cancelled")
            return
        try:
            user = await asyncio.to_thread(self.auth.exchange, code, state)
        except AuthError as exc:
            self.log.warning("google sign-in failed: %s", exc)
            await self._redirect(writer, "/?auth=error")
            return
        sid, ttl = self.auth.sessions.create(user)
        self.log.info("google sign-in: %s", user.email)
        await self._redirect(writer, "/", [cookie_header(sid, ttl)])

    async def _auth_logout(self, writer, headers: dict[str, str]) -> None:
        if self.auth is not None:
            sid = parse_cookies(headers.get("cookie", "")).get("lava_sid")
            self.auth.sessions.drop(sid)
        await self._redirect(writer, "/", [CLEAR_COOKIE])

    async def _upload(self, reader, writer, headers, chat: str | None = None) -> None:
        """Stream one multipart/form-data body to ``upload_dir``.

        ``chat`` (from the ``chat`` query parameter) scopes the upload to
        one conversation: the stored file lives in a per-chat inbox and
        the ``upload`` event carries the chat id, so the ingesting hook
        and every connected tab know whose corpus it belongs to.

        Hand-rolled multipart: browsers send exactly one file part from a
        File input / DataTransfer, so a single forward scan for the first
        file part + its trailing boundary is enough — no regex over the
        whole body, no temp copy beyond the one destination file. The body
        is streamed in chunks so a 1 GB zip never sits in RAM (the same
        discipline as the ingest pipeline: peak memory is one buffer).
        """
        ctype = headers.get("content-type", "")
        if "multipart/form-data" not in ctype:
            await self._respond(writer, 400, b'{"error": "multipart/form-data expected"}',
                                "application/json")
            return
        if self.upload_dir is None:
            await self._respond(writer, 404, b'{"error": "uploads disabled"}',
                                "application/json")
            return

        m = re.search(r'boundary="?([^";]+)"?', ctype)
        if not m:
            await self._respond(writer, 400, b'{"error": "missing multipart boundary"}',
                                "application/json")
            return
        boundary = b"--" + m.group(1).encode("latin-1")

        try:
            length = int(headers.get("content-length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            await self._respond(writer, 400, b'{"error": "missing content-length"}',
                                "application/json")
            return
        if length > _MAX_UPLOAD_BYTES:
            await self._respond(writer, 413, b'{"error": "file too large (max 1 GB)"}',
                                "application/json")
            return

        deadline = time.monotonic() + _UPLOAD_TIMEOUT_S
        remaining = length
        buf = bytearray()
        dest: Path | None = None
        fh = None
        filename = ""
        try:
            # ---- phase 1: read (buffered) until the first file part header
            while remaining > 0 and b"filename=" not in buf:
                if time.monotonic() > deadline:
                    raise TimeoutError("upload header timeout")
                chunk = await asyncio.wait_for(reader.read(64 * 1024), timeout=_UPLOAD_TIMEOUT_S)
                if not chunk:
                    raise ConnectionError("client vanished mid-upload")
                remaining -= len(chunk)
                buf += chunk
                if len(buf) > 1 << 20:
                    raise ValueError("file part header not found in first 1 MiB")

            head_end = buf.find(b"\r\n\r\n")
            if head_end < 0:
                raise ValueError("malformed part header")
            part_head = bytes(buf[:head_end])
            # payload starts after the blank line; drop the CRLF preceding
            # the closing boundary later
            body = bytearray(buf[head_end + 4:])

            fn = re.search(rb'filename="([^"]*)"', part_head)
            raw_name = fn.group(1).decode("utf-8", "replace") if fn else ""
            filename = _SAFE_NAME.sub("_", raw_name.strip())
            ext = Path(filename).suffix.lower()
            if not filename or ext not in _UPLOAD_EXTS:
                # keep the file's REAL name: a pdf stays "notes.pdf" (the
                # pipeline indexes loose documents directly); refuse types
                # the ingest router cannot handle instead of wrapping them
                # in a .zip they can never be
                allowed = ", ".join(sorted(_UPLOAD_EXTS))
                raise ValueError(
                    f"unsupported file type: {raw_name or '(none)'} — "
                    f"accepted: {allowed}"
                )

            # a chat-scoped upload lives in that chat's inbox subdir; the
            # shared inbox keeps serving chat-less clients unchanged
            inbox = self.upload_dir / chat if chat else self.upload_dir
            inbox.mkdir(parents=True, exist_ok=True)
            dest = inbox / filename
            # never overwrite: a second drop of exam.zip becomes exam-2.zip
            n = 2
            base = Path(filename)
            while dest.exists():
                dest = inbox / f"{base.stem}-{n}{base.suffix}"
                n += 1

            fh = open(dest, "wb")
            # ---- phase 2: stream the rest, scanning for the closing boundary
            closing = b"\r\n" + boundary
            done = False
            while not done and (remaining > 0 or body):
                if time.monotonic() > deadline:
                    raise TimeoutError("upload timeout")
                if remaining > 0:
                    chunk = await asyncio.wait_for(reader.read(64 * 1024), timeout=_UPLOAD_TIMEOUT_S)
                    if not chunk:
                        raise ConnectionError("client vanished mid-upload")
                    remaining -= len(chunk)
                    body += chunk
                # keep a tail guard: the boundary marker may straddle chunks
                idx = body.find(closing)
                if idx >= 0:
                    payload, body, done = bytes(body[:idx]), bytearray(), True
                elif len(body) > len(closing) + 4:
                    # safe prefix: everything except a boundary-straddling tail
                    keep = len(closing) + 4
                    payload, body = bytes(body[:-keep]), bytearray(body[-keep:])
                    if len(payload) + fh.tell() > _MAX_UPLOAD_BYTES:
                        raise ValueError("file exceeds 1 GB cap")
                else:
                    continue  # need more bytes before we can decide
                if payload:
                    fh.write(payload)
            if not done:
                raise ValueError("truncated multipart body")
            if fh.tell() == 0:
                raise ValueError("empty file")
            if fh.tell() > _MAX_UPLOAD_BYTES:
                raise ValueError("file exceeds 1 GB cap")
            size = fh.tell()
        except (ValueError, TimeoutError, ConnectionError) as exc:
            if fh is not None:
                fh.close()
            if dest is not None:
                dest.unlink(missing_ok=True)  # a partial file must never ingest
            self.log.warning("upload rejected: %s", exc)
            msg = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
            await self._respond(writer, 400, msg, "application/json")
            return
        finally:
            if fh is not None and not fh.closed:
                fh.close()

        self.log.info("upload stored: %s (%d KB)", dest.name, size // 1024)
        self.bus.publish({"type": "upload", "file": dest.name, "size": size,
                          "chat_id": chat})
        msg = json.dumps({"ok": True, "file": dest.name, "size": size,
                          "chat_id": chat},
                         ensure_ascii=False).encode("utf-8")
        await self._respond(writer, 200, msg, "application/json")

    async def _tts_wav(self, writer, split) -> None:
        """GET /tts?text=... -> WAV bytes from the server's Piper voice.

        The browser prefers this over its own speechSynthesis: system
        voices are the robotic ones people complain about, and the
        server's neural voice is the same one the Pi speaks with. Fails
        with 503 (the browser falls back to the system voice) when no
        synth is wired or Piper is unavailable.

        The WHOLE text is spoken — no length cap. Piper is invoked per
        sentence and the resulting WAVs are concatenated into one stream
        (see utils.concat_wav), so an answer of any length is read out
        completely.
        """
        synth = getattr(self, "tts_synth", None)
        if not callable(synth):
            await self._respond(writer, 503, b'{"error": "no tts on this host"}',
                                "application/json")
            return
        q = urllib.parse.parse_qs(split.query)
        # spoken, not read: citation markers and bracket noise stay out
        text = re.sub(r"\s*\[\d+\]", "",
                      (q.get("text") or [""])[0]).strip()
        if not text:
            await self._respond(writer, 400, b'{"error": "text required"}',
                                "application/json")
            return
        try:
            # piper is a subprocess (~1 s per sentence): never block the
            # web loop on it
            wavs = await asyncio.to_thread(self._synth_all, synth, text)
        except Exception as exc:
            self.log.warning("tts synth failed: %s", exc)
            wavs = None
        if not wavs:
            await self._respond(writer, 503, b'{"error": "tts unavailable"}',
                                "application/json")
            return
        await self._respond(writer, 200, wavs, "audio/wav")

    @staticmethod
    def _synth_all(synth, text: str) -> bytes:
        """Synthesize every sentence, concatenate the WAVs.

        Runs in a worker thread (piper is a subprocess). One sentence
        failing to synthesize must not clip the rest: the failed one is
        skipped and the answer continues — partial is better than
        truncated. Returns None only when NOTHING could be synthesized.
        """
        from lava.utils import concat_wav
        parts = []
        for sentence in split_sentences(text):
            try:
                wav = synth(sentence)
            except Exception:   # one bad sentence skips, not clips
                continue
            if wav:
                parts.append(wav)
        return concat_wav(parts) if parts else None

    # ------------------------------------------------------------------ #
    # WebSocket side                                                       #
    # ------------------------------------------------------------------ #

    async def _ws_session(self, reader, writer, headers: dict[str, str]) -> None:
        key = headers.get("sec-websocket-key")
        if not key:
            await self._respond(writer, 400, b"missing sec-websocket-key")
            return
        writer.write(
            b"HTTP/1.1 101 Switching Protocols\r\n"
            b"Upgrade: websocket\r\n"
            b"Connection: Upgrade\r\n"
            b"Sec-WebSocket-Accept: " + ws_accept(key).encode("ascii") + b"\r\n\r\n"
        )
        await writer.drain()

        out: asyncio.Queue = asyncio.Queue()
        hello = {"type": "hello", "greeting": GREETING}
        if callable(self.hello):
            extra = self.hello() or {}
            if isinstance(extra, dict):
                hello.update(extra)
        # the streaming-duplex announcement comes AFTER the callback
        # merge — it is the SERVER's capability, and the mic button picks
        # its engine by it (server streaming when offered, Web Speech
        # otherwise); no hello extra may shadow it
        if self.duplex is not None and self.duplex.available:
            hello["duplex"] = "server"
        await send_text(writer, json.dumps(hello, ensure_ascii=False))
        for event in self.bus.recent():  # late joiner catch-up
            await send_text(writer, json.dumps(event, ensure_ascii=False))
        self._clients.add(out)

        # this connection's duplex session (created on duplex_start):
        # the state machine the mic's binary frames feed
        conn = {"session": None}
        sender = asyncio.create_task(self._ws_sender(writer, out))
        inbound = asyncio.create_task(self._ws_reader(reader, writer, out,
                                                      conn))
        try:
            await asyncio.wait({sender, inbound}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            sender.cancel()
            inbound.cancel()
            self._clients.discard(out)
            if conn["session"] is not None:   # the connection dies with
                conn["session"].stop()        # its turn and its TTS stream
                conn["session"] = None
            try:
                await send_frame(writer, 0x8, b"")  # best-effort close frame
            except Exception:
                pass
            try:
                writer.close()
            except Exception:
                pass

    async def _ws_sender(self, writer, out: asyncio.Queue) -> None:
        while True:
            event = await out.get()
            if isinstance(event, (bytes, bytearray)):
                # a TTS audio chunk (a duplex session's tts_chunk event
                # said a seq; the bytes right after it are that chunk)
                await send_frame(writer, 0x2, bytes(event))
            else:
                await send_text(writer, json.dumps(event, ensure_ascii=False))

    async def _ws_reader(self, reader, writer, out: asyncio.Queue,
                         conn: dict) -> None:
        buf = bytearray()
        msg_opcode: int | None = None
        while True:
            fin, opcode, data = await read_frame(reader)
            if opcode == 0x8:  # close -> echo code, end session
                try:
                    await send_frame(writer, 0x8, data[:2])
                except Exception:
                    pass
                return
            if opcode == 0x9:  # ping -> pong
                await send_frame(writer, 0xA, data)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode in (0x1, 0x2):  # start of a message
                msg_opcode, buf = opcode, bytearray(data)
            elif opcode == 0x0 and msg_opcode is not None:  # continuation
                buf += data
            else:
                continue
            if fin and msg_opcode is not None:
                if msg_opcode == 0x1:
                    self._on_text(bytes(buf).decode("utf-8", "replace"),
                                  out, conn)
                elif msg_opcode == 0x2:
                    # mic PCM (16 kHz mono 16-bit): the duplex session's
                    # audio in. VAD/endpointing is CPU-bound — off the web
                    # loop, but ORDERED (audio windows may never race)
                    session = conn["session"]
                    if session is not None:
                        await asyncio.to_thread(session.feed, bytes(buf))
                msg_opcode, buf = None, bytearray()

    def _on_text(self, text: str, out: asyncio.Queue, conn: dict) -> None:
        try:
            msg = json.loads(text)
        except ValueError:
            return
        if not isinstance(msg, dict):
            return
        kind = msg.get("type")
        # chat scoping: absent/empty -> None (the shared default scope,
        # which keeps old clients and the CLI demo path working);
        # malformed -> False (rejected below, never a path component)
        chat = _valid_chat_id(msg)
        if chat is False:
            out.put_nowait({"type": "error", "message": "invalid chat id"})
            return
        if kind == "interrupt" and callable(self.interrupt):
            try:
                self.interrupt()
            except Exception as exc:
                self.log.warning("interrupt handler failed: %s", exc)
            # the streaming duplex session's TTS stream stops with the
            # turn it was speaking (the client already cut its playback)
            if conn["session"] is not None:
                conn["session"].stop_tts()
        elif kind == "duplex_start":
            # the browser wants the SERVER's streaming full duplex (mic
            # PCM over binary frames, streaming ASR back). No stack on
            # this host -> an explicit event, and the browser falls back
            # to its own Web Speech duplex; nothing here runs.
            self._duplex_start(msg, out, conn)
        elif kind == "duplex_stop":
            if conn["session"] is not None:
                conn["session"].stop()
                conn["session"] = None
        elif kind == "ask":
            if not callable(self.ask):
                out.put_nowait({"type": "error",
                                "message": "chat is disabled (no ask handler)",
                                "ask": True})
                return
            question = str(msg.get("question", "")).strip()
            if not question or len(question) > _MAX_QUESTION_CHARS:
                out.put_nowait({"type": "error", "message": "invalid question",
                                "ask": True, "busy": False})
                return
            tag = f"ask-{time.monotonic():.6f}"
            if tag in self._jobs:
                return
            q: asyncio.Queue = asyncio.Queue(maxsize=1)
            self._jobs[tag] = q
            asyncio.get_running_loop().run_in_executor(
                None, self._run_ask, tag, question, chat)
        elif kind == "duplex":
            if not callable(self.set_duplex):
                out.put_nowait({"type": "error",
                                "message": "duplex switching is disabled",
                                "duplex": True})
            else:
                mode = str(msg.get("mode", ""))
                try:
                    self.set_duplex(mode)
                    self.bus.publish({"type": "duplex", "mode": mode})
                except ValueError as exc:
                    out.put_nowait({"type": "error", "message": str(exc), "duplex": True})
                except Exception as exc:
                    self.log.warning("duplex handler failed: %s", exc)
        elif kind == "ingest":
            if not callable(self.ingest):
                out.put_nowait({"type": "error",
                                "message": "ingest is disabled (no handler)",
                                "ingest": True})
                return
            name = str(msg.get("file", "")).strip()
            if not name or "/" in name or "\\" in name or ".." in name or "\x00" in name:
                out.put_nowait({"type": "error", "message": "invalid file name",
                                "ingest": True})
                return
            tag = f"ingest-{time.monotonic():.6f}"
            if tag in self._jobs:
                return
            q: asyncio.Queue = asyncio.Queue(maxsize=1)
            self._jobs[tag] = q
            asyncio.get_running_loop().run_in_executor(
                None, self._run_ingest, tag, name, chat)
        elif kind == "delete_source":
            if not callable(self.delete_source):
                out.put_nowait({"type": "error",
                                "message": "source deletion is disabled (no handler)",
                                "delete_source": True})
                return
            name = str(msg.get("file", "")).strip()
            if not name or "/" in name or "\\" in name or ".." in name or "\x00" in name:
                out.put_nowait({"type": "error", "message": "invalid source name",
                                "delete_source": True})
                return
            tag = f"delete-{time.monotonic():.6f}"
            if tag in self._jobs:
                return
            q: asyncio.Queue = asyncio.Queue(maxsize=1)
            self._jobs[tag] = q
            asyncio.get_running_loop().run_in_executor(
                None, self._run_delete, tag, name, chat)
        elif kind == "flush_chat":
            # a chat was deleted client-side: purge every trace of its
            # sources (corpus, indexes, embeddings, uploads, caches)
            if not callable(self.flush_chat):
                out.put_nowait({"type": "error",
                                "message": "chat flushing is disabled (no handler)"})
                return
            if not chat:
                out.put_nowait({"type": "error",
                                "message": "flush_chat needs a valid chat_id"})
                return
            tag = f"flush-{time.monotonic():.6f}"
            if tag in self._jobs:
                return
            q: asyncio.Queue = asyncio.Queue(maxsize=1)
            self._jobs[tag] = q
            asyncio.get_running_loop().run_in_executor(
                None, self._run_flush_chat, tag, chat)
        elif kind == "ping":
            out.put_nowait({"type": "pong"})

    # ------------------------------------------------------------------ #
    # long jobs (worker threads; results broadcast to every tab)           #
    # ------------------------------------------------------------------ #

    def _finish_job(self, tag: str) -> None:
        self._jobs.pop(tag, None)

    def _duplex_start(self, msg: dict, out: asyncio.Queue, conn: dict) -> None:
        """duplex_start: this connection's streaming duplex session (mic
        PCM in over binary frames, streaming ASR + TTS chunks back), or an
        explicit unavailable event so the browser falls back to its own
        Web Speech duplex — never a silent dead mic."""
        if self.duplex is None or not self.duplex.available:
            out.put_nowait({"type": "duplex_unavailable",
                            "reason": "no voice stack on this host "
                                      "(Silero VAD / cloud ASR key)"})
            return
        if conn["session"] is not None:
            return                # one session per socket, already streaming
        chat = _valid_chat_id(msg)
        if chat is False:
            out.put_nowait({"type": "error", "message": "invalid chat id"})
            return
        session = self.duplex.session(out, asyncio.get_running_loop(), chat)
        if session is None:            # the probe says no: say so, cleanly
            out.put_nowait({"type": "duplex_unavailable",
                            "reason": "the voice stack is unavailable"})
            return
        conn["session"] = session
        session.start()
        self.log.info("duplex session started (chat %s)", chat)

    def _run_ask(self, tag: str, question: str, chat: str | None) -> None:
        """Worker thread: one typed question through the validated pipeline."""
        try:
            self.bus.publish({"type": "user", "text": question, "via": "chat",
                              "chat_id": chat})
            self.bus.publish({"type": "state", "state": "thinking"})
            result = self.ask(question, chat) if chat else self.ask(question)
            if isinstance(result, dict):
                result.setdefault("chat_id", chat)
            self.bus.publish(result)
        except AskBusyError:
            self.bus.publish({"type": "error", "message": "a turn is already running",
                              "ask": True, "busy": True})
        except Exception as exc:
            self.log.warning("ask failed: %s", exc)
            self.bus.publish({"type": "error", "message": f"ask failed: {exc}", "ask": True})
        finally:
            self._finish_job(tag)

    def _run_ingest(self, tag: str, name: str, chat: str | None) -> None:
        """Worker thread: index an uploaded file into that chat's corpus."""
        try:
            self.bus.publish({"type": "ingest_start", "file": name, "chat_id": chat})
            result = self.ingest(name, chat) if chat else self.ingest(name)
            if isinstance(result, dict):
                result.setdefault("chat_id", chat)
            self.bus.publish(result)
        except Exception as exc:
            self.log.warning("ingest failed: %s", exc)
            self.bus.publish({"type": "ingest_error", "file": name, "message": str(exc),
                              "chat_id": chat})
        finally:
            self._finish_job(tag)

    def _run_delete(self, tag: str, name: str, chat: str | None) -> None:
        """Worker thread: remove one source file from that chat's corpus."""
        try:
            result = self.delete_source(name, chat) if chat else self.delete_source(name)
            if isinstance(result, dict):
                result.setdefault("chat_id", chat)
            self.bus.publish(result)
        except Exception as exc:
            self.log.warning("delete_source failed: %s", exc)
            self.bus.publish({"type": "source_delete_error", "file": name,
                              "message": str(exc), "chat_id": chat})
        finally:
            self._finish_job(tag)

    def _run_flush_chat(self, tag: str, chat: str) -> None:
        """Worker thread: purge a deleted chat's whole source footprint."""
        try:
            result = self.flush_chat(chat)
            if isinstance(result, dict):
                result.setdefault("chat_id", chat)
                result.setdefault("type", "chat_flushed")
            self.bus.publish(result)
        except Exception as exc:
            self.log.warning("flush_chat failed: %s", exc)
            self.bus.publish({"type": "chat_flush_error", "chat_id": chat,
                              "message": str(exc)})
        finally:
            self._finish_job(tag)
