"""The LLM gateway: a model CHAIN (see llm.models in settings.yaml),
tried in order until one answers.

Why a gateway instead of calling the API inline: the fallback chain,
the temperature and the request shape live in ONE place, so the agent's
planner stays a pure "prompt in, text out" consumer (and the tests fake
the endpoint, not the agent).

Protocol notes (Gemini ``generateContent``):

* ``POST {url}/v1beta/models/{model}:generateContent`` with the key in
  the ``x-goog-api-key`` header (never the query string — urls land in
  logs); the URL template comes from config so tests can point it at a
  local fake;
* temperature 0.02 (config): the planner emits tool calls, and tool
  calls must be reproducible — the near-zero temperature keeps planning
  deterministic where it matters;
* ``maxOutputTokens`` has a FLOOR (``_MIN_OUTPUT_TOKENS``): the 3.x/4.x
  models THINK first and thinking counts against the same budget — a
  small cap returns a candidate with NO parts (finishReason MAX_TOKENS,
  zero visible text). A caller asking for 2048 output tokens still gets
  4096 for exactly this reason;
* a model that fails (network error, HTTP error, quota, safety block,
  empty candidates) → the next model in the chain; a 5xx/429 and a
  dropped connection get ONE retry first (transient by nature). An
  empty or malformed candidate gets no IDENTICAL retry — temperature
  0.02 would reproduce the garble — but when the request carried the
  optional fields (json mode, the thinking cap) it gets ONE plain
  retry with them dropped: they are the known triggers of the
  MALFORMED_FUNCTION_CALL garble, and dropping them is a different
  ask, not a repeat. If EVERY model fails the gateway
  raises ``LLMUnavailable`` and the agent falls back to its
  deterministic planner — a degraded-but-working answer beats a 500.

Everything is stdlib: http.client carries the request over ONE
persistent connection per thread (no TLS handshake per call — on a
small CPU that is seconds per turn); no SDK dependency to pin, audit
or break (the whole-app story).
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import threading
import time
import urllib.error
from urllib.parse import urlsplit

from lava.config import Config
from lava.utils import get_logger

log = get_logger("lava.llm")

_TIMEOUT_S = 60
_MAX_INLINE_CHARS = 20_000          # prompts are bounded; answers too
_MIN_OUTPUT_TOKENS = 4096           # thinking shares the budget — see
                                    # the module docstring; a smaller
                                    # cap yields EMPTY completions
_RETRY_HTTP = {429, 500, 502, 503, 504}   # transient; ONE retry each (the
                                          # documented contract), then the
                                          # next model — and a full-chain
                                          # rescue pass before the turn dies
_RETRY_MAX = 2                            # attempts per model (1 + 1 retry)
_RETRY_BACKOFF_S = 1.5                    # 5xx / dropped connection: short
_RATE_BACKOFF_S = 6.0                     # 429 and 503 are capacity/quota:
                                          # a 1.5s retry lands in the same
                                          # window and fails again — the
                                          # observed chain-death (503 is
                                          # "overloaded", not "broken")
_RATE_CODES = frozenset({429, 503})
_CHAIN_RESCUE_S = 8.0                     # every model failed on transient
                                          # errors: one whole-chain pass
                                          # after this sleep, then give up
_MAX_RESPONSE_BYTES = 4 << 20       # response cap (bounded read); answers
                                    # are tens of KB, not megabytes
_CONN_LOCAL = threading.local()     # ONE persistent connection per thread,
                                    # keyed by endpoint — see _request; a
                                    # fresh TLS handshake per call is pure
                                    # overhead, real seconds per turn on
                                    # a small CPU


class LLMUnavailable(RuntimeError):
    """Every model in the chain tried, none answered — the caller
    degrades gracefully."""


def _request(url: str, body: bytes, headers: dict,
             timeout: float) -> bytes:
    """POST and return the response body, over ONE persistent
    connection per thread (thread-local, keyed by endpoint — concurrent
    callers never share a socket). urllib opened a fresh TLS handshake
    per call; on a small CPU that is real seconds per turn of pure
    overhead. The connection pools only after a CLEAN response (fully
    read, keep-alive alive); a pooled socket that died between calls
    gets ONE fresh-connection retry before the failure counts — the
    request may not have arrived, and a retried generation is harmless.
    4xx/5xx surface as ``urllib.error.HTTPError`` exactly as urllib
    raised them, so ``_chain``'s per-status contract (the 400 plain
    retry, 429/5xx one retry, the rest fall through) is untouched."""
    parts = urlsplit(url)
    scheme, host = parts.scheme, parts.hostname
    port = parts.port or (443 if scheme == "https" else 80)
    path = parts.path + (("?" + parts.query) if parts.query else "")
    key = (scheme, host, port)
    for _attempt in (1, 2):
        conn = getattr(_CONN_LOCAL, "conn", None)
        reused = conn is not None and \
            getattr(_CONN_LOCAL, "key", None) == key
        if not reused:
            if conn is not None:            # a DIFFERENT endpoint (a
                try:                        # test's next fake): drop it
                    conn.close()
                except OSError:
                    pass
            cls = (http.client.HTTPSConnection if scheme == "https"
                   else http.client.HTTPConnection)
            conn = cls(host, port, timeout=timeout)
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read(_MAX_RESPONSE_BYTES) or b""
        except (http.client.HTTPException, OSError):
            _CONN_LOCAL.conn = None         # a stale pooled socket: the
            try:                            # request may not have
                conn.close()                # arrived — ONE fresh retry,
            except OSError:                 # then the failure is real
                pass                        # (OSError is _chain's
            if reused:                      # "dropped connection" and
                continue                    # its own retry contract
            raise                           # takes over from here)
        if resp.status >= 400 or resp.will_close or resp.chunked \
                or resp.length:             # an error, a server-side
            _CONN_LOCAL.conn = None         # close, or an unfinished
            try:                            # body: no clean pooling
                conn.close()
            except OSError:
                pass
        else:                               # fully read keep-alive:
            _CONN_LOCAL.conn = conn         # pooled for the next call
            _CONN_LOCAL.key = key
        if resp.status >= 400:
            raise urllib.error.HTTPError(url, resp.status, resp.reason,
                                         resp.headers, io.BytesIO(data))
        return data
    raise OSError("request loop fell through")


class LLMGateway:
    """One ``complete()`` -> text, the model chain in try-order (see
    lava/config.py: Config.llm_models)."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.last_model: str | None = None    # what actually answered

    @property
    def available(self) -> bool:
        return bool(self.config.llm_api_key)

    # ------------------------------------------------------------------ #

    def chat(self, messages: list[dict], *, system: str = "",
             max_tokens: int = 2048, json_mode: bool = False) -> str:
        """A multi-turn conversation -> the next assistant message.

        ``messages`` is a list of ``{"role": "user"|"assistant",
        "text": ...}`` — the agentic loop's running conversation (the
        user's ask, each tool observation, its own prior replies).
        Maps onto Gemini's ``contents`` (``assistant`` -> ``model``),
        with the same primary-then-fallback chain and the same
        "no completion is a failure" extraction as ``complete``.
        ``json`` asks the API to constrain the candidate to JSON
        (``responseMimeType``) — the loop's decision protocol is one
        JSON object, and the observed ``MALFORMED_RESPONSE`` deaths are
        the model garbling exactly that: constrained, they mostly stop.
        """
        contents = []
        for m in messages:
            role = "model" if m.get("role") == "assistant" else "user"
            text = str(m.get("text", ""))[:_MAX_INLINE_CHARS]
            if text:
                contents.append({"role": role,
                                 "parts": [{"text": text}]})
        return self._chain(contents, system, max_tokens, json_mode=json_mode)

    def complete(self, prompt: str, *, system: str = "",
                 max_tokens: int = 1024) -> str:
        """Prompt -> completion text. Raises LLMUnavailable when both
        models fail (the agent's planner catches that and degrades)."""
        if not self.available:
            raise LLMUnavailable("no LLM API key configured")
        contents = [{"role": "user",
                     "parts": [{"text": prompt[:_MAX_INLINE_CHARS]}]}]
        return self._chain(contents, system, max_tokens)

    def vision(self, prompt: str, images: list[tuple[str, bytes]], *,
               system: str = "", max_tokens: int = 2048) -> str:
        """One ask about IMAGES -> text, the vision counterpart of
        ``complete``: same chain mechanics (retry, fallback, "no
        completion is a failure"), on the VISION chain —
        ``llm.vlm_models`` in settings.yaml (``LAVA_VLM_MODELS``
        overrides; empty rides ``llm.models`` — see lava/config.py).
        ``images`` are ``(mime_type, bytes)`` pairs, sent as Gemini's
        inline parts (base64 ``inlineData``). Callers bound the bytes
        before here: an oversized image is the caller's error to name
        (the tool that ships a huge file to the API has a bug, and the
        API would reject it anyway).
        """
        if not self.available:
            raise LLMUnavailable("no LLM API key configured")
        if not images:
            raise ValueError("vision needs at least one image")
        parts = [{"text": prompt[:_MAX_INLINE_CHARS]}]
        for mime, data in images:
            parts.append({"inlineData": {
                "mimeType": mime,
                "data": base64.b64encode(data).decode("ascii")}})
        contents = [{"role": "user", "parts": parts}]
        return self._chain(contents, system, max_tokens,
                           models=self.config.llm_vlm_models)

    def _chain(self, contents: list[dict], system: str,
               max_tokens: int, models: tuple[str, ...] | None = None,
               json_mode: bool = False) -> str:
        """The model chain around one request body: each model in turn,
        transient errors (5xx, 429, a dropped connection) retried once
        before the next model, until one answers. An empty or malformed
        completion is never retried IDENTICALLY (temperature 0.02 would
        reproduce it) — but a request that carried the optional fields
        gets one PLAIN retry, them dropped (see the ValueError clause);
        with nothing to drop the chain moves on at once. When EVERY
        model died on transient errors — the
        observed chain-death: one model's malformed candidate, the rest
        rate-limited — ONE rescue pass walks the chain again after a
        quota window's sleep; a second would just be slow. ``models``
        overrides the configured chain (the vision chain rides the same
        mechanics)."""
        if not self.available:
            raise LLMUnavailable("no LLM API key configured")
        chain = models if models else self.config.llm_models
        errors: list[str] = []
        transient = False                     # any retryable cause seen?
        no_extras: set[str] = set()           # models that rejected the
                                              # optional generation fields
        for pass_no in (1, 2):
            if pass_no == 2:
                if not transient:
                    break      # every model said NO decisively; more
                               # passes would repeat the same refusals
                log.warning("LLM chain exhausted on transient errors; "
                            "one rescue pass in %.0fs", _CHAIN_RESCUE_S)
                time.sleep(_CHAIN_RESCUE_S)
                errors = []
            for model in chain:
                for attempt in range(1, _RETRY_MAX + 1):
                    try:
                        text = self._call(model, contents, system,
                                          max_tokens, json_mode=json_mode,
                                          plain=model in no_extras)
                    except urllib.error.HTTPError as exc:
                        if exc.code == 400 and model not in no_extras and \
                                (json_mode or
                                 getattr(self.config,
                                         "llm_thinking_budget", None)
                                 is not None):
                            # this model rejects an optional field: one
                            # plain retry (no responseMimeType, no
                            # thinking cap) before the chain moves on
                            no_extras.add(model)
                            log.warning("LLM %s rejected the optional "
                                        "generation fields (HTTP 400); "
                                        "retrying without them", model)
                            continue
                        if exc.code in _RETRY_HTTP:
                            transient = True    # a quota window or a
                                                # provider hiccup — the
                                                # chain may clear it
                        if exc.code in _RETRY_HTTP and \
                                attempt < _RETRY_MAX:
                            wait = (_RATE_BACKOFF_S
                                    if exc.code in _RATE_CODES
                                    else _RETRY_BACKOFF_S)
                            log.warning("LLM %s failed (HTTP %d); "
                                        "retrying in %.1fs",
                                        model, exc.code, wait)
                            time.sleep(wait)
                            continue
                        errors.append(f"{model}: {exc}")
                        log.warning("LLM %s failed (%s); trying fallback",
                                    model, exc)
                        break                   # next model
                    except ValueError as exc:
                        # a malformed/empty candidate (finishReason
                        # MALFORMED_FUNCTION_CALL, MAX_TOKENS, a block)
                        # is the model's verdict on THIS request shape,
                        # not necessarily on the model: temperature 0.02
                        # makes the IDENTICAL retry reproduce the same
                        # garble, but the optional fields —
                        # responseMimeType, the thinking cap — are the
                        # known triggers of a garbled function call, so
                        # ONE plain retry (them dropped) is a different
                        # ask, not a repeat. Nothing to drop → the chain
                        # moves on at once. Either way it counts as
                        # transient: a garble-then-rate-limit chain
                        # death is what the rescue pass exists for.
                        transient = True
                        if model not in no_extras and \
                                (json_mode or
                                 getattr(self.config,
                                         "llm_thinking_budget", None)
                                 is not None):
                            no_extras.add(model)
                            log.warning("LLM %s failed (%s); retrying "
                                        "without the optional fields",
                                        model, exc)
                            continue
                        errors.append(f"{model}: {exc}")
                        log.warning("LLM %s failed (%s); trying fallback",
                                    model, exc)
                        break                   # next model
                    except OSError as exc:
                        transient = True        # a dropped connection is
                                                # the model's bad second,
                                                # not its verdict — the
                                                # request may simply not
                                                # have arrived; one retry
                        if attempt < _RETRY_MAX:
                            log.warning("LLM %s failed (%s); retrying",
                                        model, exc)
                            time.sleep(_RETRY_BACKOFF_S)
                            continue
                        errors.append(f"{model}: {exc}")
                        log.warning("LLM %s failed (%s); trying fallback",
                                    model, exc)
                        break                   # next model
                    self.last_model = model
                    return text
        raise LLMUnavailable("; ".join(errors) or "no model answered")

    def _call(self, model: str, contents: list[dict], system: str,
              max_tokens: int, json_mode: bool = False,
              plain: bool = False) -> str:
        url = self.config.llm_api_url.format(model=model)
        # the floor is load-bearing: thinking tokens count against
        # maxOutputTokens, so a tight cap returns an EMPTY completion
        # (finishReason MAX_TOKENS, no parts) — never a cheap win
        budget = max(int(max_tokens), _MIN_OUTPUT_TOKENS)
        generation: dict = {
            "temperature": self.config.llm_temperature,
            "maxOutputTokens": budget,
        }
        if not plain:
            # OPTIONAL fields, each with a plain-retry safety in _chain:
            # a model that rejects one (HTTP 400) is retried without the
            # extras rather than dropped from the chain
            if json_mode:
                generation["responseMimeType"] = "application/json"
            cap = getattr(self.config, "llm_thinking_budget", None)
            if cap is not None:
                # thinking is bounded, never disabled (a 0 budget is an
                # INVALID_ARGUMENT on these models)
                generation["thinkingConfig"] = {
                    "thinkingBudget": max(1, int(cap))}
        body: dict = {
            "contents": contents,
            "generationConfig": generation,
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        t0 = time.monotonic()
        data = _request(url, json.dumps(body).encode("utf-8"),
                        {"Content-Type": "application/json",
                         "x-goog-api-key": self.config.llm_api_key},
                        _TIMEOUT_S)
        payload = json.loads(data or b"{}")
        text = self._extract(payload)
        log.debug("LLM %s answered in %.1fs (%d chars)", model,
                  time.monotonic() - t0, len(text))
        return text

    @staticmethod
    def _extract(payload: dict) -> str:
        """candidates[0].content.parts[].text joined; a blocked/empty
        response is a FAILURE (raise), not an empty string — an empty
        answer must trigger the fallback model, not pass silently.
        The error names WHY (finishReason, thinking spend), so the log
        explains the failure instead of just dating it."""
        try:
            candidates = payload["candidates"]
            parts = candidates[0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"no completion in response: {exc}"
                             f"{_why(payload)}") from exc
        if not text:
            block = payload.get("promptFeedback", {}).get("blockReason")
            raise ValueError(f"empty completion"
                            + (f" (blocked: {block})" if block else "")
                            + _why(payload))
        return text


def _why(payload: dict) -> str:
    """The diagnosis suffix for a failed extraction: what the candidate
    says it finished with, and whether thinking spent the budget."""
    bits: list[str] = []
    try:
        finish = (payload.get("candidates") or [{}])[0].get("finishReason")
        if finish:
            bits.append(f"finishReason {finish}")
    except (AttributeError, IndexError):
        pass
    usage = payload.get("usageMetadata") or {}
    thoughts = usage.get("thoughtsTokenCount")
    if thoughts:
        bits.append(f"thinking used {thoughts} tokens")
    if bits:
        return f" ({'; '.join(bits)})"
    return ""
