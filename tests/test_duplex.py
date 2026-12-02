"""The duplex session — the full-duplex voice state machine.

Against fakes (a scripted VAD, a canned ASR, a marker TTS): endpointing
→ the turn → answer speech → back to listening; barge-in during a
running turn (the interrupt fires, the new speech is kept); the spoken
progress narration while a turn works; the honest stops.
"""

from __future__ import annotations

import asyncio
import threading
import time
import unittest

from lava.web.duplex import DuplexSession
from lava.web.events import EventBus
from tests.fakes import FakeASR, FakeTTS, FakeVAD

_WINDOW = 1024                     # 512 samples, 16-bit mono
_SPEECH = b"\x11" * _WINDOW
_SILENCE = b"\x00" * _WINDOW


class SessionHarness:
    """A live asyncio loop + one session's out queue, with collection."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever,
                                       daemon=True)
        self.thread.start()
        self.bus = EventBus()
        self.out: asyncio.Queue = asyncio.Queue()

    def collect(self, until=None, timeout: float = 4.0) -> list:
        """Drain the out queue until ``until(item)`` matches (or the
        timeout passes — whichever first)."""
        events: list = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                item = self.out.get_nowait()
            except asyncio.QueueEmpty:
                time.sleep(0.01)
                continue
            events.append(item)
            if until is not None and until(item):
                break
        return events

    def feed(self, pcm: bytes) -> None:
        self.session.feed(pcm)

    def close(self) -> None:
        try:
            self.session.stop()
        except Exception:
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=2)
        self.loop.close()


class DuplexSessionTest(unittest.TestCase):
    def setUp(self):
        self.h = SessionHarness()
        self.interrupts: list[bool] = []
        self.tts = FakeTTS()

    def tearDown(self):
        self.h.close()

    def _session(self, *, vad, asr, ask, chat_id="c1"):
        session = DuplexSession(
            self.h.out, self.h.loop, vad=vad, asr=asr, tts=self.tts,
            ask=ask, interrupt=lambda: self.interrupts.append(True),
            bus=self.h.bus, chat_id=chat_id)
        self.h.session = session
        return session

    def _say(self, session, speech_windows=12):
        """One utterance: `speech_windows` of speech, then silence to
        endpoint (the VAD fake goes silent after its script)."""
        for _ in range(speech_windows):
            session.feed(_SPEECH)
        for _ in range(25):
            session.feed(_SILENCE)

    # -- the happy path -------------------------------------------------- #

    def test_utterance_to_answer_speech_and_back(self):
        release = threading.Event()
        started = threading.Event()

        def ask(question, chat_id=None):
            started.set()
            release.wait(5)
            return {"type": "answer", "text": "The answer. It is short.",
                    "chat_id": chat_id}

        session = self._session(vad=FakeVAD(12), asr=FakeASR("what is up"),
                                ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5), "the turn never dispatched")
        release.set()
        events = self.h.collect(until=lambda e: isinstance(e, dict)
                                and e.get("type") == "tts_done")
        kinds = [e.get("type") for e in events if isinstance(e, dict)]
        self.assertIn("duplex_ready", kinds)
        self.assertIn("asr_final", kinds)
        # the turn published its user event on the bus (the mirror path)
        self.assertEqual(kinds.count("duplex_state"), 3)  # listening →
        #  turning → speaking (→ listening comes last)
        wav = [e for e in events if isinstance(e, bytes)]
        self.assertTrue(wav, "no answer audio streamed")
        # the user event rode the bus with the voice tag
        self.assertTrue(any(
            e.get("type") == "user" and e.get("via") == "voice"
            for e in self.h.bus.recent()))
        final = self.h.collect(
            until=lambda e: isinstance(e, dict)
            and e.get("state") == "listening", timeout=2)
        self.assertTrue(any(isinstance(e, dict) and e.get("state") ==
                            "listening" for e in final))

    def test_min_speech_is_ignored(self):
        """A pop (under 320 ms of speech) is not a turn."""
        asked = []

        def ask(question, chat_id=None):
            asked.append(question)
            return {"type": "answer", "text": "x", "chat_id": chat_id}

        session = self._session(vad=FakeVAD(5), asr=FakeASR("pop"),
                                ask=ask)
        session.start()
        self._say(session, speech_windows=5)
        time.sleep(0.4)
        self.assertEqual(asked, [])

    # -- barge-in ---------------------------------------------------------- #

    def test_barge_in_interrupts_the_running_turn(self):
        started = threading.Event()
        release = threading.Event()
        answers = []

        def ask(question, chat_id=None):
            answers.append(question)
            started.set()
            release.wait(10)
            return {"type": "answer", "text": "too late", "chat_id": chat_id}

        # the VAD script: 12 speech (utterance 1), silence (endpoint),
        # then speech AGAIN while the turn runs (the barge-in)
        vad = FakeVAD(script=[True] * 12 + [False] * 25 + [True] * 20)
        session = self._session(vad=vad, asr=FakeASR("turn two"), ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5), "first turn never started")
        # the state must be "turning" while the ask runs
        self.assertEqual(session.state, "turning")
        # the user SPEAKS again: the barge-in fires mid-turn
        for _ in range(12):
            session.feed(_SPEECH)
        self.assertTrue(self.interrupts, "the barge-in never interrupted")
        events = self.h.collect(
            until=lambda e: isinstance(e, dict)
            and e.get("type") == "barge_in", timeout=3)
        kinds = [e.get("type") for e in events if isinstance(e, dict)]
        self.assertIn("barge_in", kinds)
        self.assertEqual(session.state, "listening")
        release.set()

    def test_barge_in_while_speaking_cuts_the_answer_stream(self):
        """Speech during answer playback: TTS stops mid-answer, the
        interrupt fires, the rest of the answer never streams."""
        started = threading.Event()
        self.tts = FakeTTS(delay=0.2)     # playback lasts long enough
                                            # to speak over it

        def ask(question, chat_id=None):
            started.set()
            return {"type": "answer",
                    "text": "One. Two. Three. Four. Five. Six. Seven.",
                    "chat_id": chat_id}

        vad = FakeVAD(script=[True] * 12 + [False] * 25 + [True] * 20)
        session = self._session(vad=vad, asr=FakeASR("cut it"), ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5))
        speaking = self.h.collect(until=lambda e: isinstance(e, dict)
                                  and e.get("state") == "speaking",
                                  timeout=3)
        self.assertTrue(any(isinstance(e, dict) and e.get("state") ==
                            "speaking" for e in speaking))
        # barge-in during playback
        for _ in range(12):
            session.feed(_SPEECH)
        self.assertTrue(self.interrupts)
        events = self.h.collect(
            until=lambda e: isinstance(e, dict)
            and e.get("type") == "barge_in", timeout=3)
        kinds = [e.get("type") for e in events if isinstance(e, dict)]
        self.assertIn("barge_in", kinds)
        # the raised echo-guard threshold was used while speaking
        self.assertTrue(any(t == 0.7 for t in vad.thresholds))

    # -- false triggers: blips are not barge-ins -------------------------- #

    def test_blip_during_turn_is_not_a_barge_in(self):
        """A 64 ms pop while the turn works is not speech: no interrupt,
        no barge_in event, no utterance seeded — a turn answers without
        being cut by the room's noise. Real speech sustains (see the
        barge-in tests above); the confirmation bar costs it ~0.2 s."""
        started = threading.Event()
        release = threading.Event()

        def ask(question, chat_id=None):
            started.set()
            release.wait(10)
            return {"type": "answer", "text": "kept.", "chat_id": chat_id}

        # the script: 12 speech + silence (utterance 1 + endpoint), then
        # TWO speech windows (the blip), then silence forever
        vad = FakeVAD(script=[True] * 12 + [False] * 25 + [True, True]
                      + [False] * 40)
        session = self._session(vad=vad, asr=FakeASR("blip"), ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5), "the turn never dispatched")
        self.assertEqual(session.state, "turning")
        self.h.collect(timeout=0.1)      # drain utterance 1's events
        for _ in range(2):               # the blip: 64 ms, under the bar
            session.feed(_SPEECH)
        for _ in range(6):               # silence: the candidate dies
            session.feed(_SILENCE)
        try:
            self.assertEqual(self.interrupts, [])
            self.assertEqual(session.state, "turning")
            self.assertEqual(bytes(session._utterance), b"",
                             "a blip must not seed an utterance")
            events = self.h.collect(timeout=0.3)   # no barge_in ever
            kinds = [e.get("type") for e in events if isinstance(e, dict)]
            self.assertNotIn("barge_in", kinds)
            self.assertNotIn("asr_partial", kinds,
                             "a blip must never stream a partial")
        finally:
            release.set()

    def test_blip_during_speech_is_not_a_barge_in(self):
        """The same blip DURING answer playback: the answer keeps
        streaming, the interrupt never fires — echo leaks and pops must
        not cut TTS mid-answer (the raised threshold scores them)."""
        started = threading.Event()
        self.tts = FakeTTS(delay=0.2)

        def ask(question, chat_id=None):
            started.set()
            return {"type": "answer",
                    "text": "One. Two. Three. Four. Five. Six. Seven.",
                    "chat_id": chat_id}

        vad = FakeVAD(script=[True] * 12 + [False] * 25 + [True] * 3
                      + [False] * 40)
        session = self._session(vad=vad, asr=FakeASR("no"), ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5))
        self.h.collect(until=lambda e: isinstance(e, dict)
                       and e.get("state") == "speaking", timeout=3)
        for _ in range(3):               # 96 ms of blip, under the bar
            session.feed(_SPEECH)
        for _ in range(6):               # the candidate dies
            session.feed(_SILENCE)
        self.assertEqual(self.interrupts, [])
        # the blip was scored at the RAISED echo-guard threshold
        self.assertEqual(vad.thresholds[-9:-6], [0.7, 0.7, 0.7])
        done = self.h.collect(until=lambda e: isinstance(e, dict)
                              and e.get("type") == "tts_done", timeout=8)
        kinds = [e.get("type") for e in done if isinstance(e, dict)]
        self.assertNotIn("barge_in", kinds)
        self.assertTrue(any(isinstance(e, dict) and e.get("type") ==
                            "tts_chunk" and e.get("seq", 0) > 1
                            for e in done),
                        "the answer stream was cut by a blip")

    def test_echo_guard_spans_the_narration_during_a_turn(self):
        """The spoken progress plays while the state is TURNING: the
        raised VAD threshold must be up for its whole audible span —
        keying it to state == "speaking" alone leaves the narration's
        own echo unguarded (a self-triggered barge-in)."""
        started = threading.Event()
        release = threading.Event()

        def ask(question, chat_id=None):
            started.set()
            self.h.bus.publish({"type": "agent_progress", "step": 1,
                                "text": "Checking the documents.",
                                "chat_id": chat_id})
            release.wait(5)
            return {"type": "answer", "text": "done.", "chat_id": chat_id}

        session = self._session(vad=FakeVAD(12), asr=FakeASR("work"),
                                ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5))
        events = self.h.collect(
            until=lambda e: isinstance(e, dict)
            and e.get("type") == "tts_chunk" and e.get("progress"),
            timeout=3)
        self.assertTrue(any(isinstance(e, dict) and e.get("progress")
                            for e in events), "the narration never spoke")
        # a window arrives while the narration is still audible: the
        # guard (not the state) raises the threshold
        session.feed(_SILENCE)
        self.assertEqual(session.state, "turning")
        self.assertEqual(session.vad.thresholds[-1], 0.7)
        release.set()
        self.h.collect(until=lambda e: isinstance(e, dict)
                       and e.get("state") == "listening", timeout=3)

    def test_stop_tts_during_turn_mutes_the_answer_speech(self):
        """The Stop button lands while the turn still works: the turn's
        answer must render but never speak — without the mute, the
        speech a stopped turn was about to start plays anyway (the
        Stop raced the answer and lost)."""
        started = threading.Event()
        release = threading.Event()

        def ask(question, chat_id=None):
            started.set()
            release.wait(10)
            return {"type": "answer",
                    "text": "One. Two. Three. Four.", "chat_id": chat_id}

        session = self._session(vad=FakeVAD(12), asr=FakeASR("stop"),
                                ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5))
        self.assertEqual(session.state, "turning")
        session.stop_tts()                    # the Stop, mid-turn
        release.set()
        events = self.h.collect(
            until=lambda e: isinstance(e, dict)
            and e.get("state") == "listening", timeout=4)
        kinds = [e.get("type") for e in events if isinstance(e, dict)]
        self.assertNotIn("tts_chunk", kinds, "the stopped turn spoke")
        self.assertFalse(any(isinstance(e, bytes) for e in events),
                         "the stopped turn streamed audio")
        # and the mute holds only for ITS turn: the next one speaks
        started2 = threading.Event()

        def ask2(question, chat_id=None):
            started2.set()
            return {"type": "answer", "text": "Back.",
                    "chat_id": chat_id}

        session.ask = ask2
        session.vad = FakeVAD(12)   # the first script is spent — a fresh
        #                          # one voices the second utterance
        self._say(session)
        self.assertTrue(started2.wait(5))
        again = self.h.collect(until=lambda e: isinstance(e, dict)
                               and e.get("type") == "tts_done", timeout=4)
        self.assertTrue(any(isinstance(e, dict) and e.get("type") ==
                            "tts_chunk" for e in again),
                        "the mute outlived its turn")

    def test_stop_tts_cuts_speech_and_returns_to_listening(self):
        started = threading.Event()
        self.tts = FakeTTS(delay=0.15)     # slow enough to cut mid-stream

        def ask(question, chat_id=None):
            started.set()
            return {"type": "answer",
                    "text": "One. Two. Three. Four. Five. Six.",
                    "chat_id": chat_id}

        session = self._session(vad=FakeVAD(12), asr=FakeASR("hi"),
                                ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5))
        self.h.collect(until=lambda e: isinstance(e, dict)
                       and e.get("state") == "speaking", timeout=3)
        session.stop_tts()                    # the client's Stop button
        events = self.h.collect(
            until=lambda e: isinstance(e, dict)
            and e.get("state") == "listening", timeout=3)
        self.assertTrue(any(isinstance(e, dict) and e.get("state") ==
                            "listening" for e in events))
        self.assertLess(len(self.tts.synthesized), 6)  # the tail skipped

    # -- spoken progress ---------------------------------------------------- #

    def test_progress_is_spoken_while_the_turn_works(self):
        """The agentic loop's narration streams as TTS DURING the turn:
        the question, then 'Checking…' out loud, then the answer."""
        started = threading.Event()
        release = threading.Event()

        def ask(question, chat_id=None):
            started.set()
            self.h.bus.publish({"type": "agent_progress", "step": 1,
                                "text": "Checking the documents.",
                                "chat_id": chat_id})
            release.wait(5)
            return {"type": "answer", "text": "All done here.",
                    "chat_id": chat_id}

        session = self._session(vad=FakeVAD(12), asr=FakeASR("the ask"),
                                ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5))
        events = self.h.collect(
            until=lambda e: isinstance(e, dict) and e.get("type") ==
            "tts_chunk" and e.get("progress"), timeout=3)
        progress_chunks = [e for e in events if isinstance(e, dict)
                           and e.get("type") == "tts_chunk"
                           and e.get("progress")]
        self.assertTrue(progress_chunks, "the progress never spoke")
        # the progress line actually went through the synth
        self.assertIn("Checking the documents.", self.tts.synthesized)
        release.set()
        self.h.collect(until=lambda e: isinstance(e, dict)
                       and e.get("state") == "listening", timeout=3)

    def test_progress_is_rate_limited(self):
        """Three lines max, one per 10 s: the narration stays a
        companion, not a commentator."""
        started = threading.Event()
        release = threading.Event()

        def ask(question, chat_id=None):
            started.set()
            for i in range(6):
                self.h.bus.publish({"type": "agent_progress",
                                    "step": i, "text": f"Step {i}.",
                                    "chat_id": chat_id})
            release.wait(5)
            return {"type": "answer", "text": "done", "chat_id": chat_id}

        session = self._session(vad=FakeVAD(12), asr=FakeASR("slow work"),
                                ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5))
        time.sleep(0.5)
        release.set()
        spoken = [t for t in self.tts.synthesized if t.startswith("Step")]
        self.assertLessEqual(len(spoken), 1)   # same-second lines: 1 max

    def test_other_chats_progress_is_not_spoken(self):
        started = threading.Event()
        release = threading.Event()

        def ask(question, chat_id=None):
            started.set()
            self.h.bus.publish({"type": "agent_progress", "step": 1,
                                "text": "Someone else's turn.",
                                "chat_id": "other-chat"})
            release.wait(5)
            return {"type": "answer", "text": "done", "chat_id": chat_id}

        session = self._session(vad=FakeVAD(12), asr=FakeASR("my ask"),
                                ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5))
        time.sleep(0.3)
        self.assertNotIn("Someone else's turn.", self.tts.synthesized)
        release.set()

    # -- the honest degradation ---------------------------------------------- #

    def test_ask_busy_becomes_a_busy_error_event(self):
        from lava.web.server import AskBusyError
        started = threading.Event()

        def ask(question, chat_id=None):
            started.set()
            raise AskBusyError("busy")

        session = self._session(vad=FakeVAD(12), asr=FakeASR("too soon"),
                                ask=ask)
        session.start()
        self._say(session)
        self.assertTrue(started.wait(5))
        events = self.h.collect(
            until=lambda e: isinstance(e, dict) and e.get("type") ==
            "error", timeout=3)
        self.assertTrue(any(isinstance(e, dict) and e.get("busy")
                            for e in events))
        # the state settles back (the error event can land a beat before
        # the state emit — read the settle, not the instant)
        settled = self.h.collect(
            until=lambda e: isinstance(e, dict)
            and e.get("state") == "listening", timeout=3)
        self.assertTrue(any(isinstance(e, dict) and e.get("state") ==
                            "listening" for e in settled))


class WavDurationTest(unittest.TestCase):
    """The echo guard's clock: a chunk's playing time, read from its
    RIFF header (the guard must know how long the client will be
    AUDIBLE, and only the header says so)."""

    def test_known_duration(self):
        import io
        import wave
        from lava.web.duplex import wav_duration_s
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x00" * 2 * 16000)   # exactly one second
        self.assertAlmostEqual(wav_duration_s(buf.getvalue()), 1.0,
                               places=2)

    def test_garbage_is_zero(self):
        from lava.web.duplex import wav_duration_s
        self.assertEqual(wav_duration_s(b""), 0.0)
        self.assertEqual(wav_duration_s(b"RIFFxxxxWAVEjunk"), 0.0)


def _pcm_wav(frames: bytes, rate: int = 16000, channels: int = 1,
             width: int = 2) -> bytes:
    """A canonical PCM WAV — the exact layout Piper writes (fmt chunk
    first, 16-byte body, data last; the wave module emits the same)."""
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


class ConcatWavTest(unittest.TestCase):
    """``concat_wav`` against CANONICAL WAVs — the layout Piper and the
    wave module actually write. The shipped version read the fmt fields
    at offsets shifted by 8 (byteRate as audioFormat, garbage as rate),
    so EVERY canonical file parsed as unusable: _synth_all returned
    None, GET /tts answered 503, and the browser silently fell back to
    its default speechSynthesis — "the browser's default voice instead
    of my implemented TTS". These tests are that regression's fence."""

    def test_canonical_wavs_concatenate(self):
        from lava.utils import concat_wav
        parts = [_pcm_wav(b"\x01" * 1600),   # 50 ms each
                 _pcm_wav(b"\x02" * 1600)]
        out = concat_wav(parts)
        self.assertIsNotNone(out, "a canonical WAV parsed as garbage")
        head = out[:44]
        self.assertEqual(head[:4], b"RIFF")
        self.assertEqual(head[8:12], b"WAVE")
        import struct
        audio_fmt, channels = struct.unpack_from("<HH", head, 20)
        rate = struct.unpack_from("<I", head, 24)[0]
        bits = struct.unpack_from("<H", head, 34)[0]
        data_size = struct.unpack_from("<I", head, 40)[0]
        self.assertEqual((audio_fmt, channels, rate, bits), (1, 1, 16000, 16))
        self.assertEqual(data_size, 3200)     # both parts, byte for byte
        self.assertEqual(out[44:44 + 1600], b"\x01" * 1600)
        self.assertEqual(out[44 + 1600:], b"\x02" * 1600)

    def test_a_list_chunk_before_fmt_still_parses(self):
        """Real writers slip extra chunks before fmt (players' metadata
        blocks): a WALKER survives them; fixed offsets do not."""
        import struct
        from lava.utils import concat_wav
        body = _pcm_wav(b"\x03" * 800)
        # an odd-sized LIST chunk with its pad byte (RIFF's word
        # alignment) — 12 bytes between the WAVE id and fmt
        list_chunk = b"LIST" + struct.pack("<I", 3) + b"abc" + b"\x00"
        rebuilt = body[:12] + list_chunk + body[12:]
        out = concat_wav([rebuilt])
        self.assertIsNotNone(out)
        self.assertIn(b"\x03" * 800, out)

    def test_synthesize_all_returns_audio_not_none(self):
        """The /tts pipeline's own stage: canonical WAVs from the synth
        (what Piper emits) must survive _synth_all — this is the exact
        seam where the concatenated clip died and /tts 503'd."""
        from lava.web.server import WebServer
        synthed = []

        def synth(sentence):
            wav = _pcm_wav(("TTS:" + sentence).encode()[:8] * 200)
            synthed.append(sentence)
            return wav

        out = WebServer._synth_all(synth, "One. Two.")
        self.assertIsNotNone(out, "the concatenated clip died")
        self.assertEqual(synthed, ["One.", "Two."])
        self.assertTrue(out.startswith(b"RIFF"))

    def test_mismatched_first_part_is_rejected(self):
        from lava.utils import concat_wav
        self.assertIsNone(concat_wav([b"not a wav at all"]))
        self.assertIsNone(concat_wav([]))


class SileroVADStatefulTest(unittest.TestCase):
    """The ONNX path against silero v4/v5's real session contract.

    The shipped code fed the session only ``input`` — silero v5 (the
    model snakers4/silero-vad ships today) refuses the call outright
    without ``state`` and ``sr``, so the ONNX backend never actually
    scored a frame. The stub session here stands in for the model: no
    host model file needed; the feeds themselves are under test.
    (The real v5 contract was verified against the actual
    silero_vad.onnx: scalar ``sr``, state (2,1,128) riding every call,
    output order (probability, stateN) — all as this code feeds it.)
    """

    def _vad(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed (voice extras ride "
                          "as pyproject extras)")
        from lava.config import Config
        from lava.voice import SileroVAD
        vad = SileroVAD(Config())   # bare checkout: no model, no torch
        self.assertIsNone(vad._session)
        vad._np = np
        vad._stateful = True
        vad._has_sr = True
        vad._vstate = np.zeros((2, 1, 128), dtype="float32")
        return vad, np

    def test_a_raising_model_scores_silence_not_a_dead_session(self):
        """A model that RAISES (corrupt file, wrong build) must not
        take the duplex reader down with it — an exception out of
        is_speech unwinds feed() into the WS reader task and kills the
        connection: the mic button dies. Contained: one warning, silence
        from then on, the session lives."""
        vad, np = self._vad()

        class ExplodingSession:
            def run(self, names, feeds):
                raise RuntimeError("bad model build")

        vad._session = ExplodingSession()
        vad._backend = "onnxruntime (broken.onnx)"
        for _ in range(5):                  # every call: False, never a raise
            self.assertFalse(vad.is_speech(_SPEECH))
        self.assertTrue(vad._vad_error)      # the failure was named once

    def test_state_and_sr_ride_every_call(self):
        vad, np = self._vad()
        feeds_seen = []

        class StubSession:
            def run(self, names, feeds):
                feeds_seen.append({k: v.copy() for k, v in feeds.items()})
                return [np.array([[0.9]]),
                        np.full((2, 1, 128), 0.5, dtype="float32")]

        vad._session = StubSession()
        self.assertTrue(vad.is_speech(b"\x11" * _WINDOW))
        self.assertEqual(sorted(feeds_seen[0]), ["input", "sr", "state"])
        self.assertEqual(int(feeds_seen[0]["sr"]), 16_000)
        self.assertEqual(feeds_seen[0]["state"].shape, (2, 1, 128))

    def test_state_carries_forward_between_frames(self):
        vad, np = self._vad()
        marker = np.full((2, 1, 128), 0.75, dtype="float32")
        captured = []

        class StubSession:
            def run(self, names, feeds):
                captured.append(feeds["state"].copy())
                return [np.array([[0.1]]), marker.copy()]

        vad._session = StubSession()
        self.assertFalse(vad.is_speech(_SILENCE))   # 0.1 < threshold
        self.assertFalse(vad.is_speech(_SILENCE))
        self.assertTrue((captured[0] == 0.0).all())   # seeded zeros first
        self.assertTrue((captured[1] == 0.75).all())  # then the stateN back


if __name__ == "__main__":
    unittest.main()
