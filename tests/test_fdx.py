"""lava.fdx — the Full-Duplex voice pipeline (Pipecat).

These tests prove the pieces that run WITHOUT pipecat installed and
without the real voice files — the same offline-first rule the rest of
the suite follows (test_llm_gateway runs the real code paths against
fakes):

* CONFIG: fdx.yaml + the LAVA_FDX_* environment resolve to one frozen
  FDXConfig; every override wins over the file; a missing voice file
  fails LOUD at load (never at the first mic click); the whole config
  relocates with LAVA_FDX_CONFIG_DIR — the no-hardcode proof: nothing
  in the pipeline reads a model name that is not in the file;
* SERIALIZER: the wire protocol — binary PCM frames in, JSON events
  in, transcripts out, torn frames dropped;
* FLOOR POLICY: the eight production pitfalls' rules — semantic
  endpointing (silence is the ceiling, not the trigger), backchannels
  never become turns, echo-suspect transcripts during double-talk are
  dropped (urgent intent survives), the p999 tail is tracked and the
  interruption latency is separate.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path

from lava.fdx import FDXConfig, load_fdx_config
from lava.fdx.floor import FloorPolicy, FrameGapTracker
from lava.fdx.server import FDXServer


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #

def _fake_voice_dir(tmp: Path) -> Path:
    """A directory with a fake .onnx + .onnx.json (config validation only)."""
    d = tmp / "piper"
    d.mkdir(parents=True, exist_ok=True)
    (d / "en_US-hfc_female-medium.onnx").write_bytes(b"stub")
    (d / "en_US-hfc_female-medium.onnx.json").write_text("{}")
    return d


FDX_ENV = {
    "LAVA_FDX_TTS_VOICE_DIR": "",        # set per test
    "GROQ_API_KEY": "k",
    "GEMINI_API_KEY": "k",
}


class _Env:
    """Env-var context for one test."""

    def __init__(self, **kw) -> None:
        self._before = {}
        self._set = kw

    def __enter__(self) -> None:
        for k, v in self._set.items():
            self._before[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def __exit__(self, *a) -> None:
        for k, v in self._before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------------------------- #
# config                                                                      #
# --------------------------------------------------------------------------- #

class TestFDXConfig(unittest.IsolatedAsyncioTestCase if False else unittest.TestCase):
    def test_shipped_yaml_resolves(self) -> None:
        """The shipped fdx.yaml loads with its own values (a real voice
        dir standing in for /models/piper)."""
        with tempfile.TemporaryDirectory() as tmp:
            vd = _fake_voice_dir(Path(tmp))
            with _Env(LAVA_FDX_TTS_VOICE_DIR=str(vd)):
                cfg = load_fdx_config()
                self.assertEqual(cfg.stt_model, "whisper-large-v3-turbo")
                self.assertEqual(cfg.llm_models,
                                 ("gemini-4-hydrogen",
                                  "gemini-3.5-flash-lite"))
                self.assertEqual(cfg.voice, "en_US-hfc_female-medium")
                # Pi-4 A/B: silence endpointing shipped over "smart" —
                # Smart Turn v3's ~1.5 s CPU per scoring was too dear on
                # the board; the silence ceiling + floor gates carry
                # turn-taking instead
                self.assertEqual(cfg.endpointing, "silence")
                self.assertEqual(cfg.smart_turn_threshold, 0.5)
                self.assertEqual(cfg.vad_stop_ms, 200)   # the benchmark window
                self.assertIsNone(cfg.stt_ttfs_p99)      # library default holds
                self.assertTrue(cfg.tts_warm)             # warm is the default
                self.assertTrue(cfg.warm_pipeline)
                self.assertEqual(cfg.sample_rate, 16000)
                self.assertEqual(cfg.frame_bytes, 640)   # 16 kHz mono 20 ms
                self.assertEqual(cfg.voice_onnx,
                                 vd / "en_US-hfc_female-medium.onnx")

    def test_env_overrides_beat_the_file(self) -> None:
        """LAVA_FDX_* wins over fdx.yaml — a model swapped in the
        environment is swapped in the running agent."""
        with tempfile.TemporaryDirectory() as tmp:
            vd = _fake_voice_dir(Path(tmp))
            env = _Env(LAVA_FDX_TTS_VOICE_DIR=str(vd),
                       LAVA_FDX_STT_MODEL="whisper-x",
                       LAVA_FDX_STT_TTFS_P99="1.2",
                       LAVA_FDX_LLM_MODELS="gemini-a, gemini-b",
                       LAVA_FDX_PORT="9001",
                       LAVA_FDX_VAD_STOP_MS="350",
                       LAVA_FDX_SILENCE_MS="500",
                       LAVA_FDX_TTS_WARM="false",
                       LAVA_FDX_WARM_PIPELINE="false")
            with env:
                cfg = load_fdx_config()
                self.assertEqual(cfg.stt_model, "whisper-x")
                self.assertEqual(cfg.stt_ttfs_p99, 1.2)
                self.assertEqual(cfg.llm_models, ("gemini-a", "gemini-b"))
                self.assertEqual(cfg.port, 9001)
                self.assertEqual(cfg.vad_stop_ms, 350)
                self.assertEqual(cfg.silence_ms, 500)
                self.assertFalse(cfg.tts_warm)
                self.assertFalse(cfg.warm_pipeline)

    def test_missing_voice_file_fails_loud(self) -> None:
        """No .onnx where the config points: the config load itself
        raises — the server never boots halfway and dies at the first
        sentence."""
        with _Env(LAVA_FDX_TTS_VOICE_DIR="/no/such/dir"):
            with self.assertRaises(FileNotFoundError):
                load_fdx_config()

    def test_config_dir_relocates(self) -> None:
        """LAVA_FDX_CONFIG_DIR points the whole config elsewhere — the
        no-hardcode proof: a DIFFERENT fdx.yaml yields a different
        stack (different model, different port)."""
        with tempfile.TemporaryDirectory() as tmp:
            vd = _fake_voice_dir(Path(tmp))
            other = Path(tmp) / "other-config"
            other.mkdir()
            (other / "fdx.yaml").write_text(
                "server:\n  port: 9123\n"
                "stt:\n  model: whisper-other\n"
                f"tts:\n  voice_dir: {vd}\n  voice: en_US-hfc_female-medium\n")
            with _Env(LAVA_FDX_CONFIG_DIR=str(other)):
                cfg = load_fdx_config()
                self.assertEqual(cfg.port, 9123)
                self.assertEqual(cfg.stt_model, "whisper-other")

    def test_cold_pipeline_boots_only_a_doorbell(self) -> None:
        """session.warm_pipeline: false — the server starts FAST with no
        pipeline, no models, just the doorbell listener (honoring the
        flag: no voice RAM until a client actually shows up)."""
        with tempfile.TemporaryDirectory() as tmp:
            vd = _fake_voice_dir(Path(tmp))
            env = _Env(LAVA_FDX_TTS_VOICE_DIR=str(vd),
                       LAVA_FDX_WARM_PIPELINE="false",
                       LAVA_FDX_TTS_WARM="false",
                       LAVA_FDX_PORT="0")   # ephemeral: never a live port
            with env:
                cfg = load_fdx_config()
                server = FDXServer(cfg)
                try:
                    server.start()           # ready in well under 60 s
                    self.assertIsNone(server._runner)
                    self.assertIsNone(server._piper)   # tts.warm: false too
                    self.assertIsNotNone(server._doorbell)
                    self.assertFalse(server._booted)
                    self.assertEqual(server.metrics_snapshot(), {})
                finally:
                    server.stop()            # the doorbell closes promptly
                self.assertIsNone(server._doorbell)

    def test_answer_mode_ships_as_chat(self) -> None:
        """The shipped fdx.yaml runs the CHAT answer: the pipeline only
        transcribes and the console sends the turn as a chat message."""
        with tempfile.TemporaryDirectory() as tmp:
            vd = _fake_voice_dir(Path(tmp))
            with _Env(LAVA_FDX_TTS_VOICE_DIR=str(vd)):
                cfg = load_fdx_config()
                self.assertEqual(cfg.answer, "chat")

    def test_answer_mode_env_override(self) -> None:
        """LAVA_FDX_ANSWER wins over fdx.yaml — one env var flips a
        deployment back to the pipeline's own Gemini+Piper voice."""
        with tempfile.TemporaryDirectory() as tmp:
            vd = _fake_voice_dir(Path(tmp))
            with _Env(LAVA_FDX_TTS_VOICE_DIR=str(vd),
                      LAVA_FDX_ANSWER="PIPELINE"):
                cfg = load_fdx_config()
                self.assertEqual(cfg.answer, "pipeline")

    def test_answer_mode_bogus_fails_loud(self) -> None:
        """A typo'd session.answer is a boot error naming the value,
        never a silent fall-through to some default behavior."""
        with tempfile.TemporaryDirectory() as tmp:
            vd = _fake_voice_dir(Path(tmp))
            with _Env(LAVA_FDX_TTS_VOICE_DIR=str(vd),
                      LAVA_FDX_ANSWER="voice"):
                with self.assertRaises(ValueError):
                    load_fdx_config()


# --------------------------------------------------------------------------- #
# serializer                                                                  #
# --------------------------------------------------------------------------- #

class TestSerializer(unittest.TestCase):
    def test_wire_protocol(self) -> None:
        """Binary in = InputAudioRawFrame at the configured rate; JSON
        in = a message frame; transcripts out as final/partial events;
        torn binary frames are dropped, never split."""
        from lava.fdx.serializer import FDXSerializer
        s = FDXSerializer(sample_rate=16000)

        async def run():
            # binary in
            f = await s.deserialize(b"\x01\x02\x03\x04")
            self.assertEqual(f.sample_rate, 16000)
            self.assertEqual(f.num_channels, 1)
            # torn frame dropped
            self.assertIsNone(await s.deserialize(b"\x01\x02\x03"))
            # JSON in
            f = await s.deserialize('{"type": "ready"}')
            self.assertEqual(f.message, {"type": "ready"})
            # transcript out
            from pipecat.frames.frames import TranscriptionFrame
            out = await s.serialize(TranscriptionFrame(
                text="hi", user_id="u", timestamp=1.0))
            self.assertEqual(json.loads(out)["type"], "final")
            # an fdx event rides the wire VERBATIM (the gate's transcript
            # tee and the fdx-mode announcement carry their own "type")
            from pipecat.frames.frames import OutputTransportMessageUrgentFrame
            out = await s.serialize(OutputTransportMessageUrgentFrame(
                message={"type": "final", "text": "hello"}))
            self.assertEqual(json.loads(out),
                             {"type": "final", "text": "hello"})
            # a foreign app message stays wrapped, distinguishable
            out = await s.serialize(OutputTransportMessageUrgentFrame(
                message={"custom": 1}))
            self.assertEqual(json.loads(out),
                             {"type": "app", "message": {"custom": 1}})
            # binary out (audio playout passes through raw)
            from pipecat.frames.frames import InputAudioRawFrame
            out = await s.serialize(InputAudioRawFrame(
                audio=b"\x01\x02", sample_rate=16000, num_channels=1))
            self.assertEqual(out, b"\x01\x02")

        asyncio.run(run())


# --------------------------------------------------------------------------- #
# floor policy: the eight pitfalls' rules                                      #
# --------------------------------------------------------------------------- #

class TestFloorPolicy(unittest.TestCase):
    def _cfg(self, **over):
        """A config without the voice-file requirement (floor.py never
        touches the voice; FDXConfig only validates files — build it
        via a fake dir so the shape is real)."""
        with tempfile.TemporaryDirectory() as tmp:
            vd = _fake_voice_dir(Path(tmp))
            with _Env(LAVA_FDX_TTS_VOICE_DIR=str(vd), **{
                k: str(v) for k, v in over.items()}):
                return load_fdx_config()

    def test_backchannels_never_become_turns(self) -> None:
        """(pitfall 3) mm-hmm/uh-huh/yeah/okay are acknowledged, not
        answered; punctuation or length makes it a turn."""
        fp = FloorPolicy(self._cfg())
        for bc in ("mm-hmm", "uh-huh", "yeah", "okay", "right", "no"):
            self.assertTrue(fp.is_backchannel(bc), bc)
        for turn in ("Sure.", "yeah so about that other thing",
                     "yes, and then what happened"):
            self.assertFalse(fp.is_backchannel(turn), turn)

    def test_semantic_endpointing_beats_silence(self) -> None:
        """(pitfall 2) the smart-turn score commits early; silence only
        as the ceiling, and a strong NOT-over verdict needs a long one."""
        fp = FloorPolicy(self._cfg())
        self.assertTrue(fp.should_commit_turn(0.9, 100))
        self.assertFalse(fp.should_commit_turn(0.1, 800))
        self.assertTrue(fp.should_commit_turn(0.1, 2200))
        self.assertTrue(fp.should_commit_turn(None, 750))
        self.assertFalse(fp.should_commit_turn(None, 650))

    def test_echo_guard(self) -> None:
        """(pitfall 8) transcripts born during the agent's own speech
        are echo, full stop — a LONG echo is the agent reading a whole
        answer, so length proves nothing; only urgent intent survives.
        Once the agent stopped, the user's words pass."""
        fp = FloorPolicy(self._cfg())
        fp.agent_started_speaking(0.0)
        self.assertTrue(fp.transcript_is_echo_suspect("mm", 0.5))
        self.assertTrue(fp.transcript_is_echo_suspect(
            "so anyway as I was saying", 0.5))
        self.assertFalse(fp.transcript_is_echo_suspect("stop that", 0.5))
        fp.agent_stopped_speaking(1.0)
        self.assertFalse(fp.transcript_is_echo_suspect("mm", 1.5))

    def test_barge_in_blips_pause_and_resume(self) -> None:
        """(pitfalls 3/4) a blip releases; a real barge-in PAUSES; a
        false one RESUMES (reversible); a committed turn YIELDS."""
        fp = FloorPolicy(self._cfg())
        fp.agent_started_speaking(0.0)
        self.assertEqual(fp.on_user_barge_in(120.0, 0.5).action, "ignore")
        self.assertEqual(fp.on_user_barge_in(300.0, 0.6).action, "pause")
        self.assertTrue(fp.barge_in_active)
        d = fp.barge_in_continues(0.6 + 1.3)
        self.assertEqual(d.action, "resume")      # pause cost nothing
        self.assertFalse(fp.barge_in_active)
        fp.on_user_barge_in(300.0, 2.0)
        self.assertEqual(fp.commit_user_turn().action, "yield")

    def test_p999_tail_and_interrupt_latency(self) -> None:
        """(pitfall 5) the gap distribution keeps p999 and the max;
        interruption latency is measured SEPARATELY."""
        fp = self._cfg()
        gt = FrameGapTracker(fp)
        for t in (0.0, 0.02, 0.04, 0.06, 2.0, 2.02):
            gt.track(t)
        gt.record_interrupt(150.0)
        gt.record_interrupt(90.0)
        snap = gt.snapshot()
        self.assertEqual(snap["max_ms"], 1940.0)
        self.assertIn("p999", snap)
        self.assertEqual(snap["interrupts"], 2)
        self.assertEqual(snap["interrupt_p50_ms"], 90.0)


class TestSpeakSentences(unittest.TestCase):
    """The speak streamer's chunker: Piper renders per SENTENCE so the
    first audio frames leave after ~one sentence's synthesis — not
    after the WHOLE answer's (the old path synthesized everything
    first: seconds of dead air before the voice started). Pure stdlib;
    no pipecat needed."""

    def test_sentences_split_on_terminal_punctuation(self) -> None:
        from lava.fdx.server import _split_sentences
        self.assertEqual(_split_sentences("One line here. Two lines here! "
                                          "Three?"),
                         ["One line here.", "Two lines here!", "Three?"])

    def test_no_punctuation_is_one_chunk(self) -> None:
        from lava.fdx.server import _split_sentences
        self.assertEqual(_split_sentences("just a fragment"),
                         ["just a fragment"])
        self.assertEqual(_split_sentences(""), [""])

    def test_chunking_preserves_every_word(self) -> None:
        # a spoken answer's content survives the split — and a price's
        # DECIMAL POINT is not a sentence boundary ("4,002,579.84" must
        # arrive as one spoken chunk, not "4,002,579." + "84.")
        from lava.fdx.server import _split_sentences
        text = ("The corrected revenue is PHP 4,002,579.84. The Top-20 "
                "table repeated tied SKUs! Why? A mean stood in for a "
                "per-row sum.")
        parts = _split_sentences(text)
        self.assertEqual(parts[0],
                         "The corrected revenue is PHP 4,002,579.84.")
        self.assertEqual(len(parts), 4)
        self.assertEqual(" ".join(parts),
                         " ".join(text.split()))


if __name__ == "__main__":
    unittest.main()
