"""The web duplex session — the diagram's Conversation / State Manager.

    [Audio I/O] ⇄ [VAD + Endpointing] ⇄ [Streaming ASR]
                                            ↓
                               Partial/final transcripts
                                            ↓
                          [Conversation / State Manager]   <- this file
                                   (real-time, ms-scale)
                                            ↓
                              User intent / turn
                                            ↓
                           [Agent Harness / Orchestrator]
                                  (slower, s-scale)
                                            ↓
                                    Streaming tokens
                                            ↓
                       [Streaming TTS] ⇄ [Audio Playback
                                          + Echo Cancellation]

The browser is the Audio I/O end: it captures the mic as 16 kHz mono
PCM and streams it over the WebSocket as BINARY frames, and it plays
the TTS chunks this session streams back the same way. The server runs
the rest of the pipeline per connection:

* **VAD + endpointing** — Silero (via ``lava.voice``) scores every
  512-sample window; 700 ms of trailing silence ends an utterance, 30 s
  caps a runaway one. While the session itself STREAMS TTS audio back
  to the same client, the threshold is raised instead of muting: the
  browser cancels its own echo (``echoCancellation: true``), the raised
  threshold guards what leaks past — full duplex, barge-ins included.
  The guard follows the AUDIO, not the state: it is up for every
  emitted chunk's playing time plus a tail (narration plays during
  ``turning``, and the client keeps draining after the state flips back
  to ``listening``). A barge-in itself must SUSTAIN ~240 ms — an echo
  leak or a noise pop dies inside a few windows and is dropped, real
  speech never does.
* **Streaming ASR** — the cloud transcriber (Groq's Whisper
  large-v3-turbo, else Gemini — see ``lava.voice.CloudASR``) re-
  transcribes the growing utterance every ~1.5 s (``asr_partial``)
  and once more, authoritatively, at the endpoint (``asr_final``).
  Partials mirror into the chatbox live; the final becomes the turn.
* **The state manager** — ``listening -> turning -> speaking ->
  listening``. Sustained speech during ``turning``/``speaking`` is a
  BARGE-IN: the running turn is interrupted, TTS synthesis stops
  mid-sentence, the client clears the previous transcript (the
  ``barge_in`` event) and the interrupting speech — kept, never
  dropped — becomes the new utterance, its partials replacing the old
  transcript in the box.
* **Spoken progress** — while the turn works, the agentic loop's
  narration (``agent_progress`` events) is spoken over the gap:
  "Checking the indexed documents…" at most three lines per turn,
  cuttable by the same barge-in that cuts the turn.
* **The turn** — the final transcript goes through the SAME agent ask
  the chat uses (the agentic loop, its tools, RAG, memory, the LLM
  gateway); its answer publishes on the bus (every tab mirrors it) and,
  when Piper is wired, streams back to the asking client sentence by
  sentence — first-chunk latency is one Piper call, not a whole answer.

Everything degrades honestly: no VAD or ASR on the host means
``DuplexServer.available`` is false, the browser falls back to its
Web Speech duplex (see lava.js), and nothing here runs. No Piper means
answers still turn and publish, marked ``speak_local`` for the browser
to voice with its own engine.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from pathlib import Path

from lava.config import Config
from lava.utils import get_logger, split_sentences
from lava.voice import (_END_OF_SPEECH_SILENCE_MS, _FRAME_SAMPLES,
                        _MAX_UTTERANCE_S, _SAMPLE_RATE, pcm_to_wav,
                        probe_stack)

log = get_logger("lava.duplex")

_WINDOW_BYTES = _FRAME_SAMPLES * 2        # 512 samples, 16-bit mono
_MIN_SPEECH_MS = 320                     # shorter than this: a pop, not speech
_PARTIAL_EVERY_S = 1.5                   # streaming ASR cadence — each cloud
#                                        # partial re-uploads the utterance
#                                        # so far, so live-but-not-chatty
_VAD_SPEAKING_THRESHOLD = 0.7            # echo guard while we stream TTS
_BARGE_IN_CONFIRM_MS = 240               # speech must SUSTAIN this long
#                                        # mid-turn to be a barge-in: echo
#                                        # leaks and pops die inside 2-3
#                                        # windows; real speech lasts
_ECHO_TAIL_S = 0.4                       # the guard outlives the last chunk


def wav_duration_s(wav: bytes) -> float:
    """A PCM WAV's playing time (0.0 when unparseable) — the echo guard
    needs to know how long the chunk we just streamed will be AUDIBLE.
    Walks the chunks (fmt then data) instead of trusting fixed offsets:
    real writers put LIST chunks first, and a wrong offset misreads
    byteRate as a format code and returns garbage (see utils.concat_wav,
    whose fixed offsets shipped broken the same way)."""
    try:
        import struct as _struct
        if len(wav) < 12 or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
            return 0.0
        byte_rate = None
        data_size = None
        off, end = 12, len(wav)
        while off + 8 <= end:
            cid = wav[off:off + 4]
            size = _struct.unpack_from("<I", wav, off + 4)[0]
            if cid == b"fmt " and off + 8 + 16 <= end:
                body = off + 8
                rate = _struct.unpack_from("<I", wav, body + 4)[0]
                channels = _struct.unpack_from("<H", wav, body + 2)[0]
                bits = _struct.unpack_from("<H", wav, body + 14)[0]
                if rate > 0 and channels > 0 and bits >= 8:
                    byte_rate = rate * channels * (bits // 8)
            elif cid == b"data":
                data_size = size
                break
            off += 8 + size + (size & 1)
        if byte_rate and data_size is not None:
            return data_size / byte_rate
        return 0.0
    except Exception:
        return 0.0


class DuplexSession:
    """One connection's duplex state machine (ms-scale).

    ``feed(pcm)`` runs off the web loop (the server hops it through a
    thread); it is the ONLY method a client's audio touches. Turns and
    speech run in their own threads (the agent is s-scale; the web loop
    must stay ms-scale) and talk back through ``emit`` — a hop onto the
    web loop, so ``out.put_nowait`` never happens on a foreign thread.
    """

    def __init__(self, out: asyncio.Queue, loop, *, vad, asr, tts,
                 ask, interrupt, bus, chat_id: str | None) -> None:
        self.out = out
        self.loop = loop
        self.vad, self.asr, self.tts = vad, asr, tts
        self.ask, self.interrupt, self.bus = ask, interrupt, bus
        self.chat_id = chat_id
        self.state = "listening"       # listening | turning | speaking
        self._lock = threading.Lock()
        self._pcm = bytearray()        # window accumulator
        self._utterance = bytearray()  # the speech being collected
        self._speech_ms = 0            # VAD-positive time in the utterance
        self._silence_ms = 0           # trailing silence within it
        self._gen = 0                  # bumped by barge-in/close: stale
        #                              # threads die on the mismatch
        self._partial_at = 0.0         # last streaming-ASR fire
        self._partial_busy = False      # one partial in flight, no pileups
        self._tts_stop = threading.Event()
        self._closed = False
        # barge-in confirmation: speech seen mid-turn, not yet believed
        self._barge_ms = 0              # VAD-positive time in the candidate
        self._barge_buf = bytearray()    # the candidate's windows (kept:
        #                              # they ARE speech when confirmed)
        # the echo guard: TTS audio is AUDIBLE on the client until now
        # (a chunk's WAV duration past its emission, plus a tail) — the
        # VAD threshold is raised across that whole span, whatever the
        # state machine says (narration plays during "turning", and the
        # client keeps draining after we flip back to "listening")
        self._echo_guard_until = 0.0
        self._speak_muted = False        # a Stop landed mid-turn: the
        #                              # turn's answer must never speak

    # ------------------------------------------------------------------ #
    # client lifecycle                                                    #
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """duplex_start: the mic goes hot (the client already streams)."""
        self.emit({"type": "duplex_ready", "mode": "server",
                   "tts": bool(self.tts.available)})
        # the initial state is announced explicitly — the client's first
        # duplex_state must be a fact from the server, not an assumption
        self.state = "listening"
        self.emit({"type": "duplex_state", "state": "listening"})

    def stop(self) -> None:
        """duplex_stop or disconnect: cut the turn and the TTS, once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._gen += 1                  # in-flight threads die quietly
            self._tts_stop.set()
            self._echo_guard_until = 0.0    # nothing is audible anymore
            self._barge_ms = 0              # and no candidate speech pends
            self._barge_buf = bytearray()
        try:
            self.interrupt()
        except Exception:
            pass

    def stop_tts(self) -> None:
        """The client's Stop (or a new question): end the current speech
        STREAM — the audio stops, the rest of the sentences are dropped.
        A Stop that lands while the turn still works must hold through
        the turn's own answer: the speech that would follow is muted, or
        the user would hear LAVA answer a turn they just stopped. The
        turn itself is the interrupt callback's business (this fires on
        the same "interrupt" message); the session stays alive for the
        next utterance."""
        self._tts_stop.set()
        if self.state == "turning":
            self._speak_muted = True       # the coming answer stays mute
        if self.state == "speaking":
            self._set_state("listening")

    # ------------------------------------------------------------------ #
    # audio in (worker thread; the state manager proper)                  #
    # ------------------------------------------------------------------ #

    def feed(self, pcm: bytes) -> None:
        """A chunk of 16 kHz mono 16-bit PCM, any length -> the machine.

        Accumulated to 512-sample windows (Silero's); each window is
        VAD-scored and the utterance state machine advances.
        """
        with self._lock:
            self._pcm += pcm
            while len(self._pcm) >= _WINDOW_BYTES and not self._closed:
                window = bytes(self._pcm[:_WINDOW_BYTES])
                del self._pcm[:_WINDOW_BYTES]
                self._window(window)

    def _window(self, window: bytes) -> None:
        """One 32 ms window through listening / barge-in / endpointing.
        Runs under the session lock (feed's caller holds it)."""
        # the echo guard follows the AUDIO, not the state: narration
        # streams during "turning" and the client keeps playing past the
        # state flip, so the raised threshold spans every moment TTS is
        # audible (see _mark_tts_audible)
        audible = (self.state == "speaking"
                   or time.monotonic() < self._echo_guard_until)
        threshold = _VAD_SPEAKING_THRESHOLD if audible else None
        speech = self.vad.is_speech(window, threshold) \
            if threshold else self.vad.is_speech(window)

        # speech while a turn runs or LAVA speaks is a barge-in
        # CANDIDATE, not yet a barge-in: one window above the raised
        # threshold is exactly what an echo leak or a pop looks like.
        # The candidate must sustain _BARGE_IN_CONFIRM_MS before the
        # interrupt fires; a candidate that dies first (silence) is
        # dropped — background noise never cuts a turn. Real speech
        # sustains hundreds of ms, so the bar costs it ~0.2 s.
        if speech and self.state in ("turning", "speaking"):
            self._barge_ms += 32
            self._barge_buf += window
            if self._barge_ms < _BARGE_IN_CONFIRM_MS:
                return                  # not believed yet — hold the speech
            self._barge_in(bytes(self._barge_buf))
            return                 # the seed (this window included) is the
            #                        # new utterance: nothing left to add

        if speech:
            self._speech_ms += 32
            self._silence_ms = 0
            self._utterance += window
            self._maybe_partial()
            if self._speech_ms >= _MAX_UTTERANCE_S * 1000:
                self._finalize_locked()
            return
        # silence: a candidate that never sustained is noise/echo — drop
        # it (it never entered the utterance); speech goes back to
        # square one on its next window
        if self._barge_ms:
            self._barge_ms = 0
            self._barge_buf = bytearray()
        # silence: only meaningful once speech started collecting
        if not self._utterance:
            return
        self._silence_ms += 32
        self._utterance += window          # trailing silence improves ASR
        if self._silence_ms >= _END_OF_SPEECH_SILENCE_MS:
            self._finalize_locked()

    def _barge_in(self, seed: bytes = b"") -> None:
        """Speech mid-turn: interrupt + stop TTS + new utterance begins.
        The transcript the client was mirroring is cleared by the event;
        the next partials fill the box with the interrupting speech —
        ``seed`` is that speech's confirmed windows, kept, never dropped."""
        self._gen += 1                     # the running turn's speak dies
        self._tts_stop.set()               # ...and its in-flight TTS
        self._tts_stop = threading.Event()
        self._echo_guard_until = 0.0       # playback is cut on the spot;
        #                              # the guard would only fight the
        #                              # user's own next windows
        self._barge_ms = 0                 # the candidate is confirmed and
        self._barge_buf = bytearray()      # consumed — nothing pending
        try:
            self.interrupt()               # cut the agent's turn too
        except Exception:
            pass
        log.info("duplex barge-in (chat %s)", self.chat_id)
        self.emit({"type": "barge_in"})
        self._set_state("listening")
        self._utterance = bytearray(seed)  # the new speech replaces the
        self._speech_ms = (len(seed) // _WINDOW_BYTES) * 32
        self._silence_ms = 0

    def _finalize_locked(self) -> None:
        """Endpoint reached: keep the utterance if it earned a turn.
        Under the lock (called from _window)."""
        pcm = bytes(self._utterance)
        speech_ms = self._speech_ms
        self._utterance = bytearray()
        self._speech_ms = 0
        self._silence_ms = 0
        self._gen += 1                    # pending partials die
        if speech_ms < _MIN_SPEECH_MS:
            return                         # a pop, not speech: no turn
        threading.Thread(target=self._dispatch, args=(pcm,),
                         daemon=True).start()

    # ------------------------------------------------------------------ #
    # streaming ASR                                                       #
    # ------------------------------------------------------------------ #

    def _maybe_partial(self) -> None:
        """Fire a streaming re-transcription every ~800 ms of speech.
        Under the lock; the transcription itself runs in a thread."""
        now = time.monotonic()
        if self._partial_busy or now - self._partial_at < _PARTIAL_EVERY_S:
            return
        self._partial_at = now
        self._partial_busy = True
        gen = self._gen
        snapshot = bytes(self._utterance)
        threading.Thread(target=self._transcribe_partial,
                         args=(snapshot, gen), daemon=True).start()

    def _transcribe_partial(self, pcm: bytes, gen: int) -> None:
        """The growing utterance, re-transcribed: the live hypothesis the
        chatbox mirrors. A failed/duplicate partial is skipped, never
        faked."""
        try:
            text = self.asr.transcribe(pcm_to_wav(pcm)).strip()
            if text and gen == self._gen:
                self.emit({"type": "asr_partial", "text": text})
        except Exception as exc:
            log.debug("partial transcription failed: %s", exc)
        finally:
            self._partial_busy = False

    # ------------------------------------------------------------------ #
    # the turn (s-scale; its own thread)                                   #
    # ------------------------------------------------------------------ #

    def _dispatch(self, pcm: bytes) -> None:
        """Final transcript -> the same agent ask the chatbox uses -> the
        bus (every tab mirrors it) -> streaming TTS back to this client."""
        try:
            text = self.asr.transcribe(pcm_to_wav(pcm)).strip()
        except Exception as exc:
            log.warning("duplex transcription failed: %s", exc)
            return
        if not text:
            return                         # silence transcribed to nothing
        gen = self._gen
        self._speak_muted = False          # a fresh turn: its answer may
        #                                   # speak (a stale Stop from the
        #                                   # previous turn holds no more)
        self.emit({"type": "asr_final", "text": text})
        self._set_state("turning")
        on_progress = self._progress_speaker(gen)   # speak the work's
        try:                                         # own narration
            self.bus.publish({"type": "user", "text": text, "via": "voice",
                              "chat_id": self.chat_id})
            answer = (self.ask(text, self.chat_id) if self.chat_id
                     else self.ask(text)) or {}
        except Exception as exc:           # AskBusy and the unexpected
            log.warning("duplex ask failed: %s", exc)
            self.emit({"type": "error",
                       "message": "one moment — lava is still answering",
                       "ask": True, "busy": True})
            self._set_state("listening")
            return
        finally:
            self.bus.unsubscribe(on_progress)
        if not isinstance(answer, dict):
            answer = {}
        answer.setdefault("chat_id", self.chat_id)
        answer["via"] = "voice"
        if not self.tts.available:
            answer["speak_local"] = True  # no server voice: the browser's
        self.bus.publish(answer)
        if gen != self._gen or answer.get("type") != "answer":
            self._set_state("listening")   # barge-in already reset us
            return
        if self.tts.available:
            self._speak(answer.get("text") or "", gen)
        else:
            self._set_state("listening")

    # ------------------------------------------------------------------ #
    # spoken progress — the loop's narration, while the turn still runs    #
    # ------------------------------------------------------------------ #

    def _progress_speaker(self, gen: int):
        """A bus subscriber that voices the agentic loop's ``thought``
        lines while the turn is still working: "Checking the indexed
        documents…" is what full-duplex means — updates spoken over the
        gap between the question and the answer, cuttable by the same
        barge-in that cuts the turn.

        Rate limits keep the voice a companion, not a commentator: the
        first update lands immediately, later ones at most one per 10 s,
        three per turn. The callback itself never blocks (it runs on the
        web loop): each spoken line is a short-lived thread that dies
        on the generation guard or the stop event.
        """
        budget = {"last": 0.0, "n": 0}

        def on_event(event: dict) -> None:
            if self._closed or gen != self._gen:
                return
            if event.get("type") != "agent_progress":
                return
            if event.get("chat_id") != self.chat_id:
                return                     # another chat's turn narrates
            text = str(event.get("text") or "").strip()
            if not text or not self.tts.available:
                return
            now = time.monotonic()
            if budget["n"] and now - budget["last"] < 10.0:
                return
            if budget["n"] >= 3:
                return
            budget["last"], budget["n"] = now, budget["n"] + 1
            threading.Thread(target=self._speak_progress,
                             args=(text, gen), daemon=True).start()

        self.bus.subscribe(on_event)
        return on_event

    def _speak_progress(self, text: str, gen: int) -> None:
        """One narration line, synthesized off-thread and streamed as
        its own little TTS stream: tts_chunk + bytes + tts_done, so the
        client's queue settles even if the turn never reaches its
        answer speech (interrupted, errored)."""
        spoken = re.sub(r"\s*\[\d+\]", "", text).strip()
        if not spoken or not self.tts.available:
            return
        stop = self._tts_stop            # captured: a barge-in replaces
        wav = None                       # the event, our stream dies on it
        try:
            wav = self.tts.synthesize(spoken)
        except Exception as exc:
            log.debug("progress synth failed: %s", exc)
            return
        if wav is None or stop.is_set() or gen != self._gen or self._closed:
            return
        self.emit({"type": "tts_chunk", "seq": 0, "progress": True})
        self.emit_bytes(wav)
        self.emit({"type": "tts_done", "seq": 0, "progress": True})
        self._mark_tts_audible(wav)       # narration is audible too: the
        #                              # raised guard spans "turning", the
        #                              # state the echo actually leaks in

    def _mark_tts_audible(self, wav: bytes) -> None:
        """TTS audio is (about to be) playing on the client: keep the
        echo guard up for the chunk's whole playing time plus a tail —
        called on every emitted chunk, narration and answers alike, so
        the raised VAD threshold tracks the AUDIO rather than a state
        guess (see _window)."""
        until = time.monotonic() + wav_duration_s(wav) + _ECHO_TAIL_S
        if until > self._echo_guard_until:
            self._echo_guard_until = until

    def _speak(self, text: str, gen: int) -> None:
        """The answer streamed, sentence by sentence, through Piper: the
        first chunk plays while the rest is still being synthesized
        (latency = one sentence, not one answer). A barge-in (``_tts_stop``
        captured here, plus the generation guard) stops the rest
        mid-answer; the chunk already playing is stopped by the client
        on the same event."""
        spoken = re.sub(r"\s*\[\d+\]", "", text).strip()  # [n] is for eyes
        if not spoken:
            self._set_state("listening")
            return
        if self._speak_muted:
            # a Stop landed while the turn worked: the answer renders in
            # the log (already published) but never speaks — the same
            # contract the browser's turnStopped flag holds locally
            self._set_state("listening")
            return
        stop = self._tts_stop            # captured: a barge-in replaces
        stop.clear()                     # the session's event, not ours
        self._set_state("speaking")
        seq = 0
        try:
            for sentence in split_sentences(spoken):
                if stop.is_set() or gen != self._gen:
                    return                 # barge-in: the rest is dropped
                wav = self.tts.synthesize(sentence)
                if not wav:
                    continue               # one dead sentence skips, not clips
                seq += 1
                self.emit({"type": "tts_chunk", "seq": seq})
                self.emit_bytes(wav)
                self._mark_tts_audible(wav)   # the echo guard follows the
                #                                   # chunk's actual playing
        finally:
            # done on EVERY exit — normal, barge-in, exception: a
            # client left waiting on a stream that died is a stuck Stop
            # button (a late tts_done after a barge-in is harmless: its
            # queue is already empty)
            self.emit({"type": "tts_done", "seq": seq})
            if gen == self._gen and not stop.is_set():
                self._set_state("listening")

    # ------------------------------------------------------------------ #
    # out (events hop onto the web loop; binary audio rides the same queue) #
    # ------------------------------------------------------------------ #

    def emit(self, event: dict) -> None:
        if self._closed:
            return
        try:
            self.loop.call_soon_threadsafe(self.out.put_nowait, event)
        except RuntimeError:               # loop gone: connection is dead
            self._closed = True

    def emit_bytes(self, payload: bytes) -> None:
        if self._closed:
            return
        try:
            self.loop.call_soon_threadsafe(self.out.put_nowait, payload)
        except RuntimeError:
            self._closed = True

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.emit({"type": "duplex_state", "state": state})


class DuplexServer:
    """The shared audio stack + a per-connection session factory.

    Components probe ONCE (one VAD session and one cloud ASR client
    for the whole app — the host voice loop shares the same probe,
    see ``voice.probe_stack``); each WS connection that starts duplex
    gets its own state machine around them. ``available`` gates the
    whole server path: without VAD or an ASR key the browser keeps
    its Web Speech duplex instead.
    """

    def __init__(self, *, ask, interrupt, bus, config: Config,
                 data_dir: Path | None = None, stack=None) -> None:
        vad, asr, tts = stack or probe_stack(config, data_dir)
        self.vad, self.asr, self.tts = vad, asr, tts
        self.ask, self.interrupt, self.bus = ask, interrupt, bus
        self.config = config
        self.available = bool(vad.available and asr.available)
        self.tts_available = bool(tts.available)
        log.info("web duplex: %s (vad=%s asr=%s tts=%s)",
                 "ready" if self.available else "off — the browser keeps "
                 "its Web Speech duplex", vad.available, asr.available,
                 tts.available)

    def session(self, out: asyncio.Queue, loop, chat_id) -> DuplexSession | None:
        """A connection's state machine, or None when the stack is off."""
        if not self.available:
            return None
        return DuplexSession(out, loop, vad=self.vad, asr=self.asr,
                             tts=self.tts, ask=self.ask,
                             interrupt=self.interrupt, bus=self.bus,
                             chat_id=chat_id)
