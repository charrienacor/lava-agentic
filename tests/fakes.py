"""Test doubles the suite shares (no I/O, no network, no models).

``FakeGateway`` scripts the LLM: a queue of replies (or exceptions)
popped one per ``chat`` call, and a record of every (messages, system)
pair it was asked — so the agentic-loop tests can assert on the exact
conversation the loop built.

The audio fakes (``FakeVAD`` / ``FakeASR`` / ``FakeTTS``) script the
duplex session's pipeline the same way.
"""

from __future__ import annotations

import io
import time
import wave

from lava.llm import LLMUnavailable


class FakeGateway:
    """A scripted LLM gateway: replies pop in order; record every call."""

    def __init__(self, replies=None, *, available: bool = True) -> None:
        self.replies = list(replies or [])
        self.available = available
        self.calls: list[tuple[list[dict], str]] = []
        self.last_model = "fake-model"

    def chat(self, messages, *, system: str = "", max_tokens: int = 1024):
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


class FakeVAD:
    """VAD from a script: a list of verdicts popped per window (the
    last one sticks — trailing True models a mic that never goes
    quiet, trailing False a room that does). ``speech_windows`` is the
    convenience: that much speech, then silence forever. Also records
    the thresholds it was asked about."""

    available = True

    def __init__(self, speech_windows: int = 0,
                 script: list[bool] | None = None) -> None:
        if script is None:
            script = [True] * speech_windows + [False]
        self._script = list(script)
        self.thresholds: list[float | None] = []

    def is_speech(self, frame: bytes, threshold: float | None = None) -> bool:
        self.thresholds.append(threshold)
        if not self._script:
            return False
        if len(self._script) > 1:
            return self._script.pop(0)
        return self._script[0]


class FakeASR:
    """ASR with one canned transcript (or '' to swallow an utterance)."""

    available = True

    def __init__(self, transcript: str = "hello lava") -> None:
        self.transcript = transcript
        self.transcribed: list[bytes] = []

    def transcribe(self, wav_bytes: bytes) -> str:
        self.transcribed.append(wav_bytes)
        return self.transcript


def wav_bytes(text: bytes = b"\x00\x01\x02\x03") -> bytes:
    """A tiny valid WAV (one frame) — the session only ships it along."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(text)
    return buf.getvalue()


class FakeTTS:
    """TTS that 'synthesizes' a marker WAV per sentence, recording
    texts. ``delay`` (seconds per sentence) models Piper's real cost —
    a Stop mid-answer lands mid-stream, deterministically."""

    available = True

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.synthesized: list[str] = []

    def synthesize(self, text: str):
        self.synthesized.append(text)
        if self.delay:
            time.sleep(self.delay)
        return wav_bytes(("TTS:" + text).encode("utf-8", "replace")[:60])
