"""The FDX wire serializer: one WebSocket, two kinds of traffic.

The mic button's socket carries:

* BINARY frames — 16-bit little-endian mono PCM, ``frame_ms`` per
  message, in BOTH directions. No header, no length prefix: a message
  IS the frame, and the length must divide evenly (it is validated).
  This is the audio the browser captures (after AEC — pitfall 1) and
  the audio Piper synthesizes.

* TEXT frames — JSON control events, in both directions. Client ->
  server: ``{"type": "ready"}`` (the mic is live), ``{"type": "barge-in"}``
  (the browser's own echo detector went off — a second, independent
  barge-in opinion), ``{"type": "stop"}``. Server -> client:
  ``{"type": "partial"|"final", "text": ...}`` transcripts,
  ``{"type": "user-turn", ...}`` (the floor was committed to the user),
  ``{"type": "agent-speaking", "on": bool}``, ``{"type": "metrics",
  ...}``, ``{"type": "error", "message": ...}``.

The frame<->wire mapping is the same shape Pipecat's own protobuf
serializer uses (see serializers/protobuf.py): ``serialize`` turns
pipeline frames into what the socket sends, ``deserialize`` turns what
the socket receives into ``InputAudioRawFrame`` /
``InputTransportMessageFrame``. Implementing that one interface is the
whole cost of a custom transport wire — the transport, pacing and
resampling around it are Pipecat's.
"""

from __future__ import annotations

import json
import struct

from pipecat.frames.frames import (
    AudioRawFrame,
    EndFrame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    InterimTranscriptionFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer


class FDXSerializer(FrameSerializer):
    """Binary PCM + JSON events over one WebSocket."""

    def __init__(self, sample_rate: int = 16000, channels: int = 1) -> None:
        super().__init__()
        self._rate = sample_rate
        self._channels = channels

    # ---- properties the transport asks for ------------------------------ #

    @property
    def audio_in_sample_rate(self) -> int:
        return self._rate

    @property
    def audio_out_sample_rate(self) -> int:
        return self._rate

    # ---- server -> client ------------------------------------------------ #

    async def serialize(self, frame) -> str | bytes | None:
        if isinstance(frame, (AudioRawFrame, InputAudioRawFrame)):
            return bytes(frame.audio)          # raw PCM out (TTS playout)
        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            kind = ("final" if isinstance(frame, TranscriptionFrame)
                    else "partial")
            # STT user transcript; do not speak the user's words back
            return json.dumps({
                "type": kind,
                "text": frame.text,
                "user_id": getattr(frame, "user_id", "") or "",
                "timestamp": getattr(frame, "timestamp", 0) or 0,
            })
        if isinstance(frame, (OutputTransportMessageFrame,
                              OutputTransportMessageUrgentFrame)):
            # the pipeline's own app messages: an fdx event (a dict with
            # its own "type" — the gate's transcript tee) rides VERBATIM;
            # anything else is wrapped so the client can tell it apart
            m = frame.message
            if isinstance(m, dict) and "type" in m:
                return json.dumps(m)
            return json.dumps({"type": "app", "message": m})
        if isinstance(frame, EndFrame):
            return None                          # socket close, not text
        return None                             # unmapped frames are dropped

    # ---- client -> server ------------------------------------------------ #

    async def deserialize(self, data: str | bytes):
        if isinstance(data, bytes):
            # binary: PCM16 mono; a torn frame is dropped, never split.
            if len(data) == 0 or (len(data) % 2) != 0:
                return None
            return InputAudioRawFrame(
                audio=data,
                sample_rate=self._rate,
                num_channels=self._channels,
            )
        try:
            msg = json.loads(data)
        except (ValueError, TypeError):
            return None
        if not isinstance(msg, dict):
            return None
        return InputTransportMessageFrame(message=msg)
