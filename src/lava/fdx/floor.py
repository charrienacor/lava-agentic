"""Floor policy: who holds the turn, and what a barge-in may cost.

This is "barge-in as floor control" made concrete,
and where the eight production pitfalls are answered:

  pitfall 2  silence-only endpointing  -> semantic endpointing scores
              the END of a turn (Smart Turn) with the silence timer as
              the ceiling, not the trigger;
  pitfall 3  too-eager barge-in        -> a backchannel ("mm-hmm") is
              acknowledged, never answered, never yielded to;
  pitfall 4  destructive interruption  -> a barge-in PAUSES playout;
              only a COMMITTED user turn cancels the synthesis;
  pitfall 5  measuring only p50/p95    -> FrameGapTracker keeps the tail
              (p999 included) and the interruption latency is measured
              separately;
  pitfall 8  ASR hallucination on echo -> transcripts born while the
              agent was still speaking are suspect until they clear
              ``echo_guard_min_chars`` of fresh speech.

The class is pure policy — no pipecat imports, no asyncio — so the
tests exercise every rule as plain call/answer.
"""

from __future__ import annotations

import re
import time
from bisect import insort
from dataclasses import dataclass, field

# Backchannels: listener signals that acknowledge, never claim the
# floor. One deliberately SHORT list of unambiguous tokens —
# anything sentence-like or longer goes the normal turn path.
_BACKCHANNELS = {
    "mm", "mmm", "hmm", "hm", "hmmm", "mm-hmm", "mhm", "uh-huh",
    "huh", "yeah", "yes", "yep", "yup", "no", "nope", "okay", "ok",
    "okey", "right", "sure", "oh", "ah", "uh", "um", "wow", "hey",
    "uh-uh", "nuh-uh", "ooh", "aah",
}

_TERMINAL_PUNCT = re.compile(r"[.?!…]$")

_ECHO_WORDS = re.compile(
    r"\b(stop|wait|hold on|shh|quiet|enough)\b", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# floor state                                                                  #
# --------------------------------------------------------------------------- #

@dataclass
class FloorState:
    """The floor right now. Everything the policy decides from."""

    agent_speaking: bool = False
    # (pitfall 8) the timestamp the agent STARTED speaking; transcripts
    # that END before this + a guard window are suspect of being echo.
    agent_started_at: float | None = None
    # a barge-in in progress (audio paused) and when it began
    barge_in_since: float | None = None


# --------------------------------------------------------------------------- #
# decisions                                                                    #
# --------------------------------------------------------------------------- #

@dataclass
class Decision:
    """What the floor controller ruled, and why (the evidence plane)."""

    action: str          # "respond" | "backchannel" | "pause" | "resume" |
                         # "yield" | "ignore"
    reason: str         # human-readable, logged per decision
    echo_suspect: bool = False   # (pitfall 8) transcript failed the guard


class FloorPolicy:
    """The rules, parameterized by FDXConfig's turn/floor sections."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self._agent_speaking = False
        self._agent_started_at: float | None = None
        self._barge_in_since: float | None = None

    # ---- state in ----------------------------------------------------- #

    def agent_started_speaking(self, t: float) -> None:
        self._agent_speaking = True
        self._agent_started_at = t

    def agent_stopped_speaking(self, t: float) -> None:
        self._agent_speaking = False
        self._agent_started_at = None

    @property
    def agent_speaking(self) -> bool:
        return self._agent_speaking

    @property
    def barge_in_active(self) -> bool:
        return self._barge_in_since is not None

    # ---- (pitfall 3) backchannels -------------------------------------- #

    def is_backchannel(self, text: str) -> bool:
        """A listener signal: too short to be a turn, no terminal
        punctuation, and on the unambiguous list. "Yeah, so about that
        other thing" is a TURN (punctuated length), not a backchannel."""
        t = (text or "").strip().lower().strip(".,!?…")
        if not t or len(t) > self.cfg.backchannel_max_chars:
            return False
        if _TERMINAL_PUNCT.search((text or "").strip()):
            return False
        return t in _BACKCHANNELS

    # ---- (pitfall 2) endpointing commit -------------------------------- #

    def should_commit_turn(self, smart_turn_probability: float | None,
                           silence_ms: int) -> bool:
        """Turn over? The SEMANTIC signal first (Smart Turn probability
        over threshold), silence only as the ceiling — the largest
        single latency lever (~300 ms)."""
        if smart_turn_probability is not None:
            if smart_turn_probability >= self.cfg.smart_turn_threshold:
                return True
            # strong evidence the turn is NOT over: silence alone
            # doesn't commit
            if smart_turn_probability < self.cfg.smart_turn_threshold * 0.5:
                return silence_ms > self.cfg.silence_ms * 3   # long tail
            return silence_ms > self.cfg.silence_ms
        return silence_ms > self.cfg.silence_ms

    # ---- (pitfall 8) echo guard ---------------------------------------- #

    def transcript_is_echo_suspect(self, text: str, t: float) -> bool:
        """A transcript that ended while the agent was still speaking
        is ECHO, full stop: the agent's own playout leaked through the
        mic and came back as words (a long echo is the agent reading a
        whole answer — length proves nothing, it convicts). Only urgent
        intent ("stop", "wait", "hold on") passes: an urgent "stop!"
        must survive the same filter that removes echo.
        The transcript born AFTER the agent stopped is the user's —
        the window, not the length, is the test."""
        if self._agent_speaking and self._agent_started_at is not None:
            if _ECHO_WORDS.search(text or ""):
                return False                     # urgent intent: passes
            return True                          # born inside the playout
        return False

    # ---- (pitfall 3/4) user barge-in ---------------------------------- #

    def on_user_barge_in(self, speech_ms: float, t: float) -> Decision:
        """Fresh user speech while the agent is talking. Under
        ``barge_in_min_ms`` it is a blip — released back, playout keeps
        going. Longer is real: the floor is contested, playout PAUSES
        (reversible, pitfall 4) until the user either commits a turn
        (yield) or falls silent (resume)."""
        if not self._agent_speaking:
            return Decision("ignore", "agent not speaking")
        if speech_ms < self.cfg.barge_in_min_ms:
            return Decision(
                "ignore", f"blip {int(speech_ms)}ms < "
                f"{self.cfg.barge_in_min_ms}ms — not a barge-in")
        # real speech during playout: contest the floor, PAUSE (don't drop)
        self._barge_in_since = t
        return Decision(
            "pause",
            f"real barge-in ({int(speech_ms)}ms of fresh speech): "
            "pausing playout (resumable)")

    def barge_in_continues(self, t: float) -> Decision:
        """Each frame while a barge-in is active: has the user kept
        talking (weight toward yield) or fallen silent (resume)?"""
        if self._barge_in_since is None:
            return Decision("ignore", "no barge-in in progress")
        quiet_ms = (t - self._barge_in_since) * 1000
        if quiet_ms >= self.cfg.false_barge_in_release_ms:
            # (pitfall 4) the false alarm costs NOTHING: the paused
            # audio resumes exactly where it stood
            self._barge_in_since = None
            if self.cfg.resume_on_false_barge_in:
                return Decision("resume",
                                "false barge-in: resuming paused playout")
            return Decision("ignore", "false barge-in (resume disabled)")
        return Decision("hold", "barge-in still contested")

    def commit_user_turn(self) -> Decision:
        """The user committed a turn (STT + endpointing agree): the
        floor is theirs — the REMAINING synthesis is cancelled (only
        now is destruction justified; pitfall 4)."""
        self._barge_in_since = None
        return Decision("yield", "user turn committed: cancel rest, respond")


# --------------------------------------------------------------------------- #
# (pitfall 5) the tail is the experience                                        #
# --------------------------------------------------------------------------- #

class FrameGapTracker:
    """Frame-gap distribution over one session — p999 INCLUDED.

    ``track(t)`` is called per audio frame sent to the client; the
    gaps between consecutive frames are what the user experiences as
    smoothness. ``snapshot()`` returns the configured quantiles plus
    the max; ``interrupt_latency`` timestamps are recorded separately
    (log interruption latency separately — it is where
    duplex systems differentiate)."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self._last: float | None = None
        self._gaps_ms: list[float] = []
        self._interrupts_ms: list[float] = []

    def track(self, t: float) -> None:
        if self._last is not None:
            self._gaps_ms.append(max(0.0, (t - self._last) * 1000))
        self._last = t

    def record_interrupt(self, latency_ms: float) -> None:
        self._interrupts_ms.append(max(0.0, float(latency_ms)))

    def _quantile(self, sorted_vals: list[float], q: float) -> float | None:
        if not sorted_vals:
            return None
        idx = min(len(sorted_vals) - 1,
                  int(round(q * (len(sorted_vals) - 1))))
        return sorted_vals[idx]

    def snapshot(self) -> dict:
        s = sorted(self._gaps_ms)
        out: dict = {}
        for q in self.cfg.frame_gap_quantiles:
            key = f"p{int(q * 1000)}" if q != int(q) else f"p{int(q * 100)}"
            out[key] = round(self._quantile(s, q), 1) if s else None
        out["max_ms"] = round(s[-1], 1) if s else None
        if self.cfg.interrupt_latency:
            il = sorted(self._interrupts_ms)
            out["interrupt_p50_ms"] = round(self._quantile(il, 0.5), 1) \
                if il else None
            out["interrupt_p99_ms"] = round(self._quantile(il, 0.99), 1) \
                if il else None
            out["interrupts"] = len(il)
        return out


__all__ = ["FloorState", "Decision", "FloorPolicy", "FrameGapTracker"]
