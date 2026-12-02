"""The voice stack: Silero VAD, cloud ASR, Piper — and the host voice
loop that wires them.

The appliance's split (see lava/web/server.py): the HOST device keeps
all audio; the browser is a remote control and mirror. This module is
the host side — ``VoiceLoop`` runs on the MAIN thread of ``lava serve``
while the web console runs in its background thread, so a spoken
conversation and the chat log are the SAME conversation (the loop
publishes its user/answer events on the shared bus, and the web UI
mirrors them with their ``via: "voice"`` tags).

The stack, per config:

* VAD — Silero VAD (the ONNX build via onnxruntime, or the torch.hub
  build), 16 kHz, 512-sample frames;
* ASR — the CLOUD, nothing local: Groq's hosted Whisper large-v3-turbo
  (``GROQ_API_KEY``) or Gemini (``GEMINI_API_KEY``) over stdlib urllib
  — no model ever downloads, no RAM ever fills (see ``CloudASR``);
* TTS — Piper, voice ``en_US-hfc_female``: the binary (``PIPER_BIN`` or
  on PATH) plus the voice's .onnx/.json pair (``PIPER_DIR`` or
  ``<data>/models/piper/``); the web server's ``tts_synth`` callback is
  this same synth, so the browser's spoken answers and the host's voice
  are ONE voice.

Every component PROBES its availability and degrades honestly: no
onnxruntime and no torch means no VAD; no key means no ASR; no piper
binary or voice model means no neural TTS — and each miss is a named
setup line in the log, never a surprise crash. On a host with none of
the audio stack (this appliance's CI box, say) the loop simply reports
unavailable and the web console carries the conversation (the browser
keeps its own Web Speech duplex).
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

from lava.config import Config
from lava.utils import get_logger

log = get_logger("lava.voice")

_SAMPLE_RATE = 16_000          # Silero's rate (the WAV header carries it on)
_FRAME_SAMPLES = 512           # 32 ms at 16 kHz — Silero's window
_VAD_THRESHOLD = 0.5           # speech probability above this = speech
_END_OF_SPEECH_SILENCE_MS = 700  # this much silence ends an utterance
_MAX_UTTERANCE_S = 30          # a runaway utterance cuts off
_PIPER_TIMEOUT_S = 30          # per sentence


def pcm_to_wav(pcm: bytes, rate: int = _SAMPLE_RATE, width: int = 2,
               channels: int = 1) -> bytes:
    """Wrap raw PCM in a WAV header (the cloud transcribers and the web
    both want WAV; the mic and Piper both speak raw PCM)."""
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Silero VAD                                                                    #
# --------------------------------------------------------------------------- #

class SileroVAD:
    """Silero VAD behind a one-method face: ``is_speech(frame)``.

    Loads the ONNX build (onnxruntime + a local silero_vad.onnx under
    ``<data>/models/`` or ``LAVA_VAD_ONNX``) or the torch.hub build.
    Each call scores one 512-sample window; silero v4/v5 keep an LSTM
    state across those windows (seeded zeros at load, carried forward
    per call), so the probability has hysteresis — everything else
    here is availability plumbing and thresholding.
    """

    def __init__(self, config: Config, data_dir: Path | None = None) -> None:
        self.config = config
        self._model = None
        self._session = None
        # silero v4/v5 is STATEFUL: every call feeds the running `state`
        # (and `sr`), and carries the returned stateN forward — see the
        # ONNX branch below. Older/stateless models leave these False/None.
        self._stateful = False
        self._vstate = None
        self._has_sr = False
        self._backend = ""
        self._vad_error = False        # an inference failure was named
        self._probe(data_dir)

    @property
    def available(self) -> bool:
        return self._model is not None or self._session is not None

    def _probe(self, data_dir: Path | None) -> None:
        onnx_path = None
        candidates = []
        # config-resolved first (LAVA_VAD_ONNX or <models>/silero_vad.onnx,
        # see config.py) — the app-root models tree; then the data dir's
        # own models folder (hosts that keep models with their data)
        if self.config.vad_onnx:
            candidates.append(Path(self.config.vad_onnx))
        env_onnx = __import__("os").environ.get("LAVA_VAD_ONNX")
        if env_onnx:
            candidates.append(Path(env_onnx))
        if data_dir is not None:
            candidates.append(Path(data_dir) / "models" / "silero_vad.onnx")
        for path in candidates:
            if path.is_file():
                onnx_path = path
                break
        if onnx_path is not None:
            try:
                import numpy as np
                import onnxruntime as ort
                self._session = ort.InferenceSession(
                    str(onnx_path), providers=["CPUExecutionProvider"])
                self._np = np
                self._backend = f"onnxruntime ({onnx_path.name})"
                # silero v4/v5 is STATEFUL: every call wants the running
                # `state` (and `sr`), and returns the next state out. Seed
                # the state from the model's own declared shape (symbolic
                # dims become 1 — batch), so v4 (2x1x64) and v5 (2x1x128)
                # both just work. An older stateless model runs as before.
                names = {i.name for i in self._session.get_inputs()}
                self._has_sr = "sr" in names
                if "state" in names:
                    shape = next(i for i in self._session.get_inputs()
                                 if i.name == "state").shape
                    self._vstate = np.zeros(
                        [d if isinstance(d, int) else 1 for d in shape],
                        dtype="float32")
                    self._stateful = True
                return
            except Exception as exc:
                log.info("silero ONNX load failed: %s", exc)
        try:                                    # the torch.hub build
            import torch
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad", model="silero_vad",
                trust_repo=True, verbose=False)
            model.eval()
            self._model, self._get_speech_timestamps = model, utils[0]
            self._backend = "torch.hub"
        except Exception:
            log.info("Silero VAD unavailable (no onnxruntime/torch or no "
                     "model file) — the voice loop stays off")
            self._model = None

    def is_speech(self, frame: bytes, threshold: float | None = None) -> bool:
        """One 512-sample 16-bit mono frame -> speech?

        ``threshold`` (probability 0..1): the web duplex session raises
        it while it streams TTS audio to the same client — the browser
        cancels its own echo, the raised threshold guards what leaks
        past (see lava/web/duplex.py).

        A model that FAILS (corrupt file, wrong build) must not take
        the session down with it: the first failure is a named warning,
        every call after it returns False — a VAD that cannot score
        hears silence, which degrades to a mute mic instead of a dead
        connection.
        """
        limit = _VAD_THRESHOLD if threshold is None else threshold
        if self._session is not None:
            import struct
            samples = struct.unpack(f"<{len(frame) // 2}h", frame)
            x = self._np.array(samples[:_FRAME_SAMPLES], dtype="float32") \
                / 32768.0
            feeds = {"input": x.reshape(1, -1).astype("float32")}
            if self._stateful:
                # silero v4/v5: the LSTM state rides every call and the
                # returned stateN becomes the next call's state — output
                # order is (probability, stateN)
                feeds["state"] = self._vstate
                if self._has_sr:
                    feeds["sr"] = self._np.array(_SAMPLE_RATE,
                                                 dtype="int64")
                try:
                    out, self._vstate = self._session.run(None, feeds)
                    value = float(self._np.asarray(out).reshape(-1)[0])
                except Exception as exc:
                    self._vad_failed(exc)
                    return False
            else:
                try:
                    (prob,) = self._session.run(None, feeds)
                except Exception as exc:
                    self._vad_failed(exc)
                    return False
                value = float(prob[0][0]) if hasattr(prob[0], "__len__") \
                    else float(prob[0])
            return value > limit
        if self._model is not None:
            import torch
            t = torch.frombuffer(bytearray(frame), dtype=torch.int16) \
                .float() / 32768.0
            with torch.no_grad():
                try:
                    value = float(self._model(t, _SAMPLE_RATE).item())
                except Exception as exc:
                    self._vad_failed(exc)
                    return False
                return value > limit
        return False

    def _vad_failed(self, exc: Exception) -> None:
        """One warning names the backend; the rest are just silence."""
        if not self._vad_error:
            self._vad_error = True
            log.warning("VAD inference failed (%s: %s) — scoring "
                        "silence from here on", self._backend or
                        "unknown backend", exc)


# --------------------------------------------------------------------------- #
# Cloud ASR — Groq Whisper Turbo, else Gemini (no local models)                #
# --------------------------------------------------------------------------- #

_ASR_TIMEOUT_S = 30              # a cloud round-trip; a 30 s clip is slow
_GEMINI_ASR_PROMPT = ("Transcribe the spoken audio verbatim. Reply with "
                      "only the transcript text — no labels, no "
                      "commentary.")


class CloudASR:
    """Speech-to-text over an HTTP API, behind the same
    ``transcribe(wav_bytes) -> text`` face the loop and the duplex
    session speak — nothing downloads, nothing loads locally.

    Providers, first key found: **Groq** (``GROQ_API_KEY`` — the
    OpenAI-compatible ``/audio/transcriptions`` endpoint running
    Whisper large-v3-turbo, a multipart upload), then **Gemini**
    (``GEMINI_API_KEY`` — the same ``generateContent`` endpoint the
    planner uses, the WAV inlined as base64 behind a transcription
    prompt). ``LAVA_ASR_PROVIDER`` (or ``voice.asr_provider``) pins one
    regardless of keys; ``LAVA_ASR_URL`` / ``LAVA_ASR_GEMINI_URL``
    repoint the endpoints — the tests' fakes live there. No key at
    all means unavailable: the voice loop stays off and the browser's
    Web Speech duplex carries the conversation (a mode, not a
    failure).

    A failed transcription retries ONCE (a network blip is common, a
    401 is not) and then returns ``''`` — a silent ASR is a skipped
    utterance, never a crashed loop. Everything is stdlib urllib; no
    SDK to pin, no model to fetch.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._provider = ""
        self._key = ""
        self._probe()

    @property
    def available(self) -> bool:
        return bool(self._provider)

    @property
    def label(self) -> str:
        """What the boot log reports: 'groq whisper-large-v3-turbo'."""
        if not self._provider:
            return "cloud asr (no key)"
        model = (self.config.asr_gemini_model if self._provider == "gemini"
                 else self.config.asr_model)
        return f"{self._provider} {model}"

    def _probe(self) -> None:
        wanted = (os.environ.get("LAVA_ASR_PROVIDER")
                  or self.config.asr_provider or "").strip().lower()
        groq, gemini = self.config.groq_key, self.config.llm_api_key
        if wanted in ("groq", "gemini"):
            key = groq if wanted == "groq" else gemini
            if not key:
                log.info("cloud ASR: LAVA_ASR_PROVIDER=%s but no key for it "
                         "— the voice loop stays off", wanted)
                return
            self._provider, self._key = wanted, key
        elif groq:
            self._provider, self._key = "groq", groq
        elif gemini:
            self._provider, self._key = "gemini", gemini
        else:
            log.info("cloud ASR unavailable (no GROQ_API_KEY or GEMINI_API_KEY "
                     "in .env) — the voice loop stays off; the browser's Web "
                     "Speech duplex carries the conversation")
            return
        log.info("cloud ASR: %s (no local models)", self.label)

    # ------------------------------------------------------------------ #

    def transcribe(self, wav_bytes: bytes) -> str:
        """WAV bytes -> transcript text ('' on failure: a silent ASR is
        a skipped utterance, not a crashed loop)."""
        if not self.available:
            return ""
        for attempt in (1, 2):       # one retry: blips happen, 401s don't
            try:
                if self._provider == "groq":
                    return self._groq(wav_bytes)
                return self._gemini(wav_bytes)
            except urllib.error.HTTPError as exc:
                # 429 (rate limit) is a blip like a 5xx: worth the retry
                if (exc.code < 500 and exc.code != 429) or attempt == 2:
                    log.warning("cloud ASR failed: HTTP %s", exc.code)
                    return ""
            except (OSError, urllib.error.URLError, ValueError) as exc:
                if attempt == 2:
                    log.warning("cloud ASR failed: %s", exc)
                    return ""
        return ""

    def _groq(self, wav: bytes) -> str:
        """Groq's OpenAI-compatible transcription endpoint: a multipart
        upload (hand-rolled — stdlib only) answered by {"text": ...}."""
        boundary = "lava-" + uuid.uuid4().hex
        body = b"".join([
            (f"--{boundary}\r\n"
             "Content-Disposition: form-data; name=\"model\"\r\n\r\n"
             f"{self.config.asr_model}\r\n").encode("utf-8"),
            (f"--{boundary}\r\n"
             "Content-Disposition: form-data; name=\"file\"; "
             "filename=\"speech.wav\"\r\n"
             "Content-Type: audio/wav\r\n\r\n").encode("utf-8"),
            wav, b"\r\n",
            f"--{boundary}--\r\n".encode("utf-8")])
        req = urllib.request.Request(
            self.config.asr_url, data=body, method="POST",
            headers={"Authorization": f"Bearer {self._key}",
                     "Content-Type":
                         f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=_ASR_TIMEOUT_S) as resp:
            payload = json.loads(resp.read(16 << 20) or b"{}")
        return str(payload.get("text") or "").strip()

    def _gemini(self, wav: bytes) -> str:
        """The planner's own endpoint with the WAV inlined: one user
        turn, the transcription prompt, the audio as base64."""
        url = self.config.asr_gemini_url.format(
            model=self.config.asr_gemini_model)
        body = {"contents": [{"role": "user", "parts": [
            {"text": _GEMINI_ASR_PROMPT},
            {"inline_data": {"mime_type": "audio/wav",
                             "data": base64.b64encode(wav)
                                    .decode("ascii")}}]}]}
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json",
                     "x-goog-api-key": self._key})
        with urllib.request.urlopen(req, timeout=_ASR_TIMEOUT_S) as resp:
            payload = json.loads(resp.read(16 << 20) or b"{}")
        try:
            parts = payload["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, TypeError):
            return ""      # a blocked/empty reply is silence, not a crash


# --------------------------------------------------------------------------- #
# Piper TTS                                                                    #
# --------------------------------------------------------------------------- #

class PiperTTS:
    """Piper, voice en_US-hfc_female, behind ``synthesize(text) -> wav``.

    The same synth the web console's ``GET /tts`` uses (wired in cli.py):
    one voice for the speaker and the browser. The binary comes from
    PIPER_BIN or the PATH; the voice's .onnx/.json pair from PIPER_DIR
    (default ``<models>/piper``, see config.py) or ``<data>/models/piper/``
    — flat in the folder, or in the voice's own subfolder (how piper
    ships: ``en_US-hfc_female-medium/en_US-hfc_female-medium.onnx``).
    Missing pieces report unavailable — the browser then falls back to
    its system voice, by design.
    """

    def __init__(self, config: Config, data_dir: Path | None = None) -> None:
        self.config = config
        self.binary = config.piper_bin or shutil.which("piper") or ""
        self.model: Path | None = None
        self._probe(data_dir)

    @property
    def available(self) -> bool:
        return bool(self.binary) and self.model is not None

    def _probe(self, data_dir: Path | None) -> None:
        if not self.binary:
            log.info("piper binary not found (set PIPER_BIN) — neural TTS "
                     "stays off, the browser uses its system voice")
            return
        stem = f"{self.config.piper_voice}-{self.config.piper_quality}"
        search = []
        if self.config.piper_dir:
            search.append(Path(self.config.piper_dir))
        if data_dir is not None:
            search.append(Path(data_dir) / "models" / "piper")
        # two layouts, both real: the pair flat in a search dir, or the
        # voice in its own folder (how piper's download ships —
        # piper/en_US-hfc_female-medium/en_US-hfc_female-medium.onnx)
        for base in search:
            for onnx in (base / f"{stem}.onnx",
                         base / stem / f"{stem}.onnx"):
                if onnx.is_file() and \
                        onnx.with_suffix(".onnx.json").is_file():
                    self.model = onnx
                    log.info("piper voice %s (%s)", stem, onnx)
                    return
        log.info("piper voice %s not found (set PIPER_DIR; the .onnx and "
                 ".onnx.json pair) — neural TTS stays off", stem)

    def synthesize(self, text: str) -> bytes | None:
        """One sentence -> WAV bytes (None on failure: the web's synth
        loop skips the sentence and continues with the rest)."""
        if not self.available or not text.strip():
            return None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav") as tf:
                subprocess.run(
                    [self.binary, "--model", str(self.model), "--output_file",
                     tf.name],
                    input=text.encode("utf-8"), timeout=_PIPER_TIMEOUT_S,
                    capture_output=True, check=True)
                return Path(tf.name).read_bytes()
        except Exception as exc:
            log.warning("piper failed: %s", exc)
            return None


# --------------------------------------------------------------------------- #
# the microphone / the speaker (host audio)                                    #
# --------------------------------------------------------------------------- #

class MicInput:
    """16 kHz mono 16-bit microphone frames via sounddevice.

    The one capture API the loop needs: ``read() -> bytes`` (512 samples,
    blocking). Unavailable hosts (no sounddevice / no device) keep the
    web-only mode.
    """

    def __init__(self) -> None:
        self._stream = None
        self._sd = None
        try:
            import sounddevice
            self._sd = sounddevice
            self._stream = sounddevice.RawInputStream(
                samplerate=_SAMPLE_RATE, channels=1, dtype="int16",
                blocksize=_FRAME_SAMPLES)
            self._stream.start()
        except Exception as exc:
            log.info("microphone unavailable (%s) — the voice loop stays "
                     "off; the web console carries the conversation", exc)
            self._stream = None

    @property
    def available(self) -> bool:
        return self._stream is not None

    def read(self) -> bytes:
        data, _overflowed = self._stream.read(_FRAME_SAMPLES)
        return bytes(data)

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


class Speaker:
    """Piper's WAV out to the device (sounddevice again)."""

    def __init__(self) -> None:
        self._sd = None
        try:
            import sounddevice
            self._sd = sounddevice
        except Exception:
            self._sd = None

    @property
    def available(self) -> bool:
        return self._sd is not None

    def play(self, wav_bytes: bytes, *, stop: threading.Event | None = None) -> bool:
        """Play one WAV; True if it finished, False if a barge-in
        (``stop``) cut it. Unavailable speakers log once and 'finish'
        instantly — the transcript still lands in the log."""
        if self._sd is None:
            return True
        try:
            import io
            with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
                frames = wav.readframes(wav.getnframes())
                self._sd.play(frames, wav.getframerate(),
                              blocking=False)
                while self._sd.get_stream().active:
                    if stop is not None and stop.is_set():
                        self._sd.stop()
                        return False
                    time.sleep(0.05)
                return True
        except Exception as exc:
            log.warning("playback failed: %s", exc)
            return True


# --------------------------------------------------------------------------- #
# the voice loop                                                               #
# --------------------------------------------------------------------------- #

def probe_stack(config: Config, data_dir: Path | None = None):
    """Probe the audio components once -> (vad, asr, tts).

    ONE probe, shared: the host voice loop and the web duplex server
    run on the same components — a VAD session or a Piper probe built
    twice is work the host does not need. Each element carries its own
    ``available`` probe; callers decide what a missing piece means for
    them.
    """
    return (SileroVAD(config, data_dir), CloudASR(config),
            PiperTTS(config, data_dir))


class VoiceLoop:
    """The host's half-duplex-with-barge-in conversation loop.

        mic -> Silero VAD -> cloud ASR -> agent.ask() -> Piper -> speaker

    Utterances end on 700 ms of silence (or 30 s, whichever first); a
    barge-in (speech while LAVA speaks) stops playback AND interrupts
    the running turn — the same Stop the web's interrupt button sends.
    Everything the loop does lands on the bus, so the browser mirrors
    the conversation (``via: "voice"`` messages, answers, barge-ins).
    """

    def __init__(self, *, vad, asr, tts, mic, speaker, agent, bus,
                 chat_id: str | None = None) -> None:
        self.vad, self.asr, self.tts = vad, asr, tts
        self.mic, self.speaker = mic, speaker
        self.agent, self.bus = agent, bus
        self.chat_id = chat_id
        self._stop_speaking = threading.Event()
        self._speaking = False

    @staticmethod
    def build(agent, bus, config: Config, data_dir: Path | None = None,
              stack=None) -> "VoiceLoop | None":
        """Probe the whole stack; None when any voice half is missing
        (the caller then runs web-only, which is a mode, not a failure).
        ``stack`` reuses a shared probe (see probe_stack)."""
        vad, asr, tts = stack or probe_stack(config, data_dir)
        if not tts.available:
            log.info("voice loop off: no neural TTS (the host speaks "
                     "through the browser instead)")
            return None
        mic = MicInput()
        if not (mic.available and vad.available and asr.available):
            mic.close()
            log.info("voice loop off: mic=%s vad=%s asr=%s "
                     "(the web console carries the conversation)",
                     mic.available, vad.available, asr.available)
            return None
        return VoiceLoop(vad=vad, asr=asr, tts=tts, mic=mic,
                         speaker=Speaker(), agent=agent, bus=bus)

    # ------------------------------------------------------------------ #

    def run(self) -> None:
        """Blocking main loop (the web server runs in its own thread)."""
        log.info("voice loop: mic hot (Silero VAD + %s + piper %s)",
                 getattr(self.asr, "label", self.asr.config.asr_model),
                 self.tts.config.piper_voice)
        self.bus.publish({"type": "duplex", "mode": "full"})
        try:
            while True:
                utterance = self._listen()
                if not utterance:
                    continue
                wav = pcm_to_wav(utterance)
                text = self.asr.transcribe(wav).strip()
                if not text:
                    continue
                self.bus.publish({"type": "user", "text": text,
                                  "via": "voice", "chat_id": self.chat_id})
                answer = self.agent.ask(text, self.chat_id)
                if answer.get("type") == "answer":
                    answer["via"] = "voice"
                self.bus.publish(answer)
                if answer.get("type") == "answer":
                    self._speak(answer.get("text") or "")
        except KeyboardInterrupt:
            log.info("voice loop: Ctrl-C")
        finally:
            self.mic.close()

    def _listen(self) -> bytes:
        """Frames until end of speech: 700 ms of silence after speech,
        or 30 s max. Silence BEFORE speech is just patience."""
        buffer = bytearray()
        silence_ms = speech_ms = 0
        while speech_ms < _MAX_UTTERANCE_S * 1000:
            frame = self.mic.read()
            speech = self.vad.is_speech(frame)
            if speech:
                buffer += frame
                speech_ms += 32
                silence_ms = 0
            elif buffer:
                buffer += frame
                silence_ms += 32
                if silence_ms >= _END_OF_SPEECH_SILENCE_MS:
                    return bytes(buffer)
        return bytes(buffer)

    def _speak(self, text: str) -> None:
        """Sentence by sentence through Piper, with the mic hot: a
        background listener runs the VAD during playback, and speech
        stops the audio AND interrupts the running turn — the same Stop
        the web's interrupt button sends. The interrupting speech then
        becomes the next utterance _listen picks up."""
        from lava.utils import split_sentences
        stop = threading.Event()
        self._stop_speaking = stop
        self._speaking = True
        monitor = threading.Thread(target=self._monitor_barge_in,
                                    args=(stop,), daemon=True)
        monitor.start()
        try:
            for sentence in split_sentences(text):
                if stop.is_set():
                    self.bus.publish({"type": "interrupted",
                                      "chat_id": self.chat_id})
                    return
                wav = self.tts.synthesize(sentence)
                if wav:
                    self.speaker.play(wav, stop=stop)
        finally:
            self._speaking = False
            stop.set()               # tells the monitor to stop reading
            monitor.join(timeout=2)

    def _monitor_barge_in(self, stop: threading.Event) -> None:
        """The hot mic while LAVA speaks: VAD-positive frames are a
        barge-in. Runs as a daemon — stop is set when speech ends."""
        while not stop.is_set():
            try:
                frame = self.mic.read()
            except Exception:
                return
            if self.vad.is_speech(frame):
                stop.set()
                self.agent.interrupt()
                return
