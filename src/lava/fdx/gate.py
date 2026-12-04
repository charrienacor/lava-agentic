"""The FDX floor gate: the in-pipeline half of the floor policy.

Sits between the STT and the LLM's user aggregator. On the frames
Pipecat sends through the pipeline it makes the floor decisions the
framework does not make for us:

  * ECHO GUARD (pitfall 8): a FINAL transcript that was born while the
    agent was still speaking is suspect (it may be the agent's own
    playout leaking through the mic — phantom words steering the LLM).
    It is dropped unless it clears ``echo_guard_min_chars`` of fresh
    speech after the barge-in began, or carries urgent intent
    ("stop", "wait"...) — an urgent "stop!" must survive the same
    filter that removes echo.
  * BACKCHANNELS (pitfall 3): "mm-hmm" acknowledges, never answers —
    swallowed here so it never becomes a turn (which would make the
    agent SEIZE the floor from its own listener).
  * THE TAIL (pitfall 5): every outbound audio frame is timestamped
    into the FrameGapTracker — p999 included, interruption latency
    separately (log per-interruption latency; interruption handling
    is where duplex systems differentiate).

The agent-speak window comes from BotStarted/BotStoppedSpeakingFrame,
which the output transport emits around the playout.

The pipecat import is LAZY: without pipecat the module still imports
(plain-object tests exercise FDXGate.process_frame directly); with it,
:func:`make_gate_processor` returns the real FrameProcessor that rides
the pipeline.
"""

from __future__ import annotations

import time
from typing import Any

from lava.fdx.floor import FloorPolicy, FrameGapTracker


class FDXGate:
    """The floor policy, applied per frame (see module doc)."""

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.floor = FloorPolicy(cfg)
        self.metrics = FrameGapTracker(cfg)
        self._bot_speaking = False
        self._bot_started_at: float | None = None
        self.dropped_echo = 0
        self.dropped_backchannels = 0

    # ---- the bot's speak window (echo guard's reference clock) ---------- #

    def _on_bot_started_speaking(self, t: float) -> None:
        self.floor.agent_started_speaking(t)
        self._bot_speaking = True
        self._bot_started_at = t

    def _on_bot_stopped_speaking(self, t: float) -> None:
        self.floor.agent_stopped_speaking(t)
        self._bot_speaking = False
        self._bot_started_at = None

    # ---- per-frame decisions -------------------------------------------- #

    async def process_frame(self, frame) -> list:
        """The gate's ruling on one frame; the empty list swallows it."""
        from pipecat.frames.frames import (
            BotStartedSpeakingFrame, BotStoppedSpeakingFrame,
            InterruptionFrame, OutputAudioRawFrame, TranscriptionFrame)

        t = time.time()

        if isinstance(frame, BotStartedSpeakingFrame):
            self._on_bot_started_speaking(t)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._on_bot_stopped_speaking(t)

        if isinstance(frame, InterruptionFrame):
            # the user seized the floor while the bot was speaking: the
            # interruption latency is (now - speak start), measured
            # SEPARATELY from turn latency (pitfall 5)
            if self._bot_speaking and self._bot_started_at is not None:
                self.metrics.record_interrupt(
                    (t - self._bot_started_at) * 1000)
            return [frame]

        if isinstance(frame, OutputAudioRawFrame):
            self.metrics.track(t)          # the gap distribution (p999!)
            return [frame]

        if isinstance(frame, TranscriptionFrame):
            text = (frame.text or "").strip()
            if self.floor.transcript_is_echo_suspect(text, t):
                self.dropped_echo += 1
                return []                  # swallowed — never reaches the LLM
            if self.floor.is_backchannel(text):
                self.dropped_backchannels += 1
                return []                  # acknowledged, not answered
            # a real turn: it commits the floor (the yield pitfall 4 waits
            # for; the interrupted synthesis is cancelled only now)
            self.floor.commit_user_turn()
            return [frame]

        return [frame]


def make_gate_processor(cfg: Any, on_speak=None, on_speak_stop=None):
    """FDXGate as a real pipecat FrameProcessor (lazy import).

    ``on_speak(text)`` / ``on_speak_stop()``: the chat mode's voice —
    the console sends {"type":"speak","text":...} and THIS server
    synthesizes it with the local Piper voice, streaming the audio back
    over the same websocket. The callbacks belong to the server (which
    owns the Piper model and the client socket); the gate only forwards.
    """
    from pipecat.frames.frames import (
        ClientConnectedFrame, InputTransportMessageFrame,
        InterimTranscriptionFrame, OutputTransportMessageUrgentFrame,
        StartFrame, TranscriptionFrame)
    from pipecat.processors.frame_processor import (
        FrameDirection, FrameProcessor)

    class _GateProcessor(FrameProcessor, FDXGate):
        """The gate in the pipeline: the policy's returned frames are
        PUSHED onward here — pipecat ignores a process_frame return
        value; swallowed frames ([]) simply never reach push_frame.

        MRO: FrameProcessor FIRST — its __init__ (name, queues, links)
        must run, then the gate's own state. process_frame below runs
        the base handler FIRST (StartFrame/InterruptionFrame/CancelFrame
        are system frames the processor itself must act on) and then
        pushes the policy's survivors downstream."""

        def __init__(self, cfg: Any) -> None:
            FrameProcessor.__init__(self, name="fdx_gate")
            FDXGate.__init__(self, cfg)
            self._on_speak = on_speak
            self._on_speak_stop = on_speak_stop

        async def process_frame(self, frame, direction=None):
            direction = direction or FrameDirection.DOWNSTREAM
            await FrameProcessor.process_frame(self, frame, direction)
            if isinstance(frame, (StartFrame, ClientConnectedFrame)):
                # tell the console who answers: "chat" (transcribe only,
                # the console sends the turn as a chat message) or
                # "pipeline" (this pipeline speaks with its own voice) —
                # the frontend branches its whole transcript UX on this.
                # BOTH frames: StartFrame fires at server boot (before
                # any browser is attached), ClientConnectedFrame on
                # every mic click, so a late client still learns the mode
                await self.push_frame(
                    OutputTransportMessageUrgentFrame(message={
                        "type": "fdx-mode", "answer": self.cfg.answer,
                    }), direction)
            if isinstance(frame, InputTransportMessageFrame):
                msg = frame.message if isinstance(frame.message, dict) else {}
                if msg.get("type") == "speak" and self._on_speak:
                    self._on_speak(str(msg.get("text") or ""))
                    return                      # swallowed: the answer's
                                                # voice never meets the LLM
                if msg.get("type") == "speak-stop" and self._on_speak_stop:
                    self._on_speak_stop()
                    return
            out = await FDXGate.process_frame(self, frame)
            if out and isinstance(frame, (TranscriptionFrame,
                                          InterimTranscriptionFrame)):
                # the LLM's user aggregator CONSUMES the transcript frame,
                # so a copy must leave the gate as its own wire event —
                # this is how the browser's live transcript line gets fed
                # (the serializer maps the message to final/partial verbatim)
                kind = "final" if isinstance(frame, TranscriptionFrame) \
                    else "partial"
                await self.push_frame(
                    OutputTransportMessageUrgentFrame(message={
                        "type": kind,
                        "text": frame.text,
                        "user_id": getattr(frame, "user_id", "") or "",
                        "timestamp": getattr(frame, "timestamp", 0) or 0,
                    }), direction)
            for f in out:
                await self.push_frame(f, direction)

    return _GateProcessor(cfg)


__all__ = ["FDXGate", "make_gate_processor"]
