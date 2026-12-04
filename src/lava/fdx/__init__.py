"""The Full-Duplex pipeline's values, resolved from file + environment.

WHAT the voice agent runs on lives in ``config/fdx.yaml`` — models,
rates, thresholds — and the secrets live in ``.env`` (``GROQ_API_KEY``,
``GEMINI_API_KEY``; see lava/config.py, the same convention as the
text stack). This module is the RESOLUTION, nothing more: read the
yaml, lay the environment over it (highest first), hand the rest of
the package one frozen :class:`FDXConfig`. No model name, port or
voice path is ever hardcoded in the pipeline code — a model swapped in
fdx.yaml is swapped in the running agent, and the whole surface
overrides from the environment for tests and one-off hosts
(``LAVA_FDX_STT_MODEL=... whisper-x`` needs no release).

The environment overrides map 1:1 onto the yaml tree::

    LAVA_FDX_HOST            server.host
    LAVA_FDX_PORT            server.port
    LAVA_FDX_SAMPLE_RATE     audio.sample_rate
    LAVA_FDX_FRAME_MS        audio.frame_ms
    LAVA_FDX_NOISE_FILTER    audio.noise_filter   (none | rnnoise)
    LAVA_FDX_VAD_CONFIDENCE  audio.vad_confidence
    LAVA_FDX_STT_MODEL       stt.model
    LAVA_FDX_STT_BASE_URL   stt.base_url
    LAVA_FDX_STT_LANGUAGE   stt.language
    LAVA_FDX_STT_TTFS_P99   stt.ttfs_p99_latency
    LAVA_FDX_LLM_MODELS     llm.models        (comma list)
    LAVA_FDX_LLM_TEMPERATURE llm.temperature
    LAVA_FDX_TTS_VOICE_DIR  tts.voice_dir
    LAVA_FDX_TTS_VOICE      tts.voice
    LAVA_FDX_TTS_WARM       tts.warm
    LAVA_FDX_ENDPOINTING    turn.endpointing
    LAVA_FDX_SMART_TURN_THRESHOLD  turn.smart_turn_threshold
    LAVA_FDX_VAD_STOP_MS    turn.vad_stop_ms
    LAVA_FDX_SILENCE_MS     turn.silence_ms
    LAVA_FDX_WARM_PIPELINE  session.warm_pipeline
    LAVA_FDX_BARGE_IN_MIN_MS   floor.barge_in_min_ms
    LAVA_FDX_ECHO_GUARD_MIN_CHARS stt.echo_guard_min_chars

(``LAVA_FDX_CONFIG_DIR`` relocates the whole file, mirroring
``LAVA_CONFIG_DIR``.)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from lava.config import APP_ROOT, read_yaml, config_dir

# --------------------------------------------------------------------------- #
# the config object                                                            #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FDXConfig:
    """One frozen snapshot of fdx.yaml + environment."""

    host: str
    port: int
    sample_rate: int
    channels: int
    frame_ms: int
    frame_bytes: int            # sample_rate * channels * 2 * frame_ms/1000

    # mic conditioning: noise_filter "rnnoise" runs the RNNoise RNN on
    # the inbound audio (a "sensitive" mic picks up keyboards, fans and
    # its own playout as speech); "none" passes audio through raw.
    noise_filter: str
    vad_confidence: float       # Silero's speech threshold — higher is
                                # pickier about what counts as speech

    # stt
    stt_model: str
    stt_base_url: str
    stt_language: str | None
    # the turn-stop strategy's safety-net timeout (speech end -> final
    # transcript, p99 seconds); None keeps pipecat's shipped benchmark
    # value (valid while vad_stop_ms stays at the benchmark's 0.2 s)
    stt_ttfs_p99: float | None
    echo_guard_min_chars: int

    # llm chain
    llm_models: tuple[str, ...]
    llm_temperature: float
    llm_idle_timeout_s: float

    # tts
    voice_dir: str
    voice: str
    tts_warm: bool
    tts_length_scale: float
    tts_noise_scale: float
    tts_noise_w_scale: float

    # turn / floor policy
    endpointing: str            # "smart" | "silence"
    smart_turn_threshold: float
    # the VAD's own stop window (pipecat's benchmark default: 200 ms) —
    # how fast VAD reports "stopped"; separate from silence_ms, which is
    # only the semantic endpointing ceiling
    vad_stop_ms: int
    silence_ms: int
    pre_roll_ms: int
    backchannel_max_chars: int
    barge_in_min_ms: int
    resume_on_false_barge_in: bool
    false_barge_in_release_ms: int

    # metrics
    frame_gap_quantiles: tuple[float, ...]
    interrupt_latency: bool

    # session
    warm_pipeline: bool
    idle_timeout_s: int

    # who answers a committed user turn: "pipeline" — this pipeline's
    # own Gemini chain + Piper voice (the classic duplex answer);
    # "chat" — the turn is only TRANSCRIBED here (VAD, Smart Turn, the
    # floor gates, the tee to the browser), and the console sends it
    # as a chat message whose full agentic answer comes back over the
    # chat's own socket, read by the chat mode's local Piper (the
    # console's browser voice is only the fdx-less fallback)
    answer: str

    # piper voice files, resolved (voice_dir / f"{voice}.onnx")
    voice_onnx: Path
    voice_json: Path

    def __post_init__(self) -> None:
        # the resolved piper paths must exist for the server to boot —
        # checked HERE, once, so the failure is at startup not first mic
        for p in (self.voice_onnx, self.voice_json):
            if not Path(p).exists():
                raise FileNotFoundError(
                    f"Piper voice file missing: {p} — set tts.voice_dir / "
                    f"tts.voice in fdx.yaml (expected <voice_dir>/<voice>.onnx "
                    f"and .onnx.json). Recover it from a backup, or "
                    f"download it once:\n"
                    f"  curl -L -o {p} 'https://huggingface.co/rhasspy/"
                    f"piper-voices/resolve/v1.0.0/en/en_US/{self.voice}-medium/"
                    f"{self.voice}.onnx'  (+ the .onnx.json beside it)")
        if self.answer not in ("chat", "pipeline"):
            raise ValueError(
                f"session.answer: {self.answer!r} — expected 'chat' "
                f"(the console sends the turn as a chat message) or "
                f"'pipeline' (this pipeline's own Gemini+Piper voice)")

    # ---- convenience: what the console's JS builds the WS URL from ---- #

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}/fdx"


# --------------------------------------------------------------------------- #
# resolution                                                                    #
# --------------------------------------------------------------------------- #

def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v is not None and v != "" else default


def _float(v, default: float) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _int(v, default: int) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _bool(v, default: bool) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return default


def _float_or_none(v) -> float | None:
    """Unset/blank/garbage -> None (the key stays optional)."""
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_fdx_config(path: Path | None = None) -> FDXConfig:
    """Resolve fdx.yaml + environment into one frozen config.

    Missing file: the built-in defaults below (the same values the
    shipped fdx.yaml writes) — degraded but bootable, exactly how the
    text stack's Config treats a missing settings.yaml.
    """
    if path is None:
        path = Path(os.environ.get("LAVA_FDX_CONFIG_DIR")
                    or config_dir()) / "fdx.yaml"
    data: dict = read_yaml(path) if path.exists() else {}

    server = data.get("server", {}) or {}
    audio = data.get("audio", {}) or {}
    stt = data.get("stt", {}) or {}
    llm = data.get("llm", {}) or {}
    tts = data.get("tts", {}) or {}
    turn = data.get("turn", {}) or {}
    floor = data.get("floor", {}) or {}
    metrics = data.get("metrics", {}) or {}
    session = data.get("session", {}) or {}

    # ---- server / audio -------------------------------------------------
    sample_rate = _int(_env("LAVA_FDX_SAMPLE_RATE",
                            audio.get("sample_rate")), 16000)
    channels = _int(audio.get("channels"), 1)
    frame_ms = _int(_env("LAVA_FDX_FRAME_MS", audio.get("frame_ms")), 20)
    frame_bytes = int(sample_rate * channels * 2 * frame_ms / 1000)
    noise_filter = (_env("LAVA_FDX_NOISE_FILTER",
                         audio.get("noise_filter")) or "none").strip().lower()
    vad_confidence = _float(_env("LAVA_FDX_VAD_CONFIDENCE",
                                 audio.get("vad_confidence")), 0.7)

    # ---- stt ------------------------------------------------------------
    stt_model = _env("LAVA_FDX_STT_MODEL", stt.get("model")
                     or "whisper-large-v3-turbo")
    stt_base = _env("LAVA_FDX_STT_BASE_URL", stt.get("base_url")
                    or "https://api.groq.com/openai/v1")

    # ---- llm chain ------------------------------------------------------
    models_env = _env("LAVA_FDX_LLM_MODELS")
    models = ([m.strip() for m in models_env.split(",") if m.strip()]
              if models_env else
              [str(m) for m in (llm.get("models") or
                                ["gemini-3.5-flash-lite",
                                 "gemini-4-hydrogen",
                                 "gemini-3.8-flash"])])

    # ---- tts ------------------------------------------------------------
    voice_dir = _env("LAVA_FDX_TTS_VOICE_DIR", tts.get("voice_dir")
                     or "data/models/piper")
    voice = _env("LAVA_FDX_TTS_VOICE", tts.get("voice")
                 or "en_US-hfc_female-medium")
    vd = Path(str(voice_dir)).expanduser()
    if not vd.is_absolute():
        # relative voice_dir resolves against the app root (where
        # run.sh, config/ and data/ live), not the CWD — the checkout
        # runs from anywhere and still finds its voice
        vd = APP_ROOT / vd

    # ---- turn / floor ---------------------------------------------------
    endpointing = (_env("LAVA_FDX_ENDPOINTING", turn.get("endpointing"))
                   or "smart").lower()

    quantiles = tuple(_float(q, 0.95)
                      for q in (metrics.get("frame_gap_quantiles")
                                or [0.50, 0.95, 0.99, 0.999]))

    cfg = FDXConfig(
        host=str(_env("LAVA_FDX_HOST", server.get("host")) or "127.0.0.1"),
        port=_int(_env("LAVA_FDX_PORT", server.get("port")), 8755),
        sample_rate=sample_rate,
        channels=channels,
        frame_ms=frame_ms,
        frame_bytes=frame_bytes,
        noise_filter=noise_filter,
        vad_confidence=vad_confidence,
        stt_model=str(stt_model),
        stt_base_url=str(stt_base),
        stt_language=_env("LAVA_FDX_STT_LANGUAGE", stt.get("language")),
        stt_ttfs_p99=_float_or_none(_env("LAVA_FDX_STT_TTFS_P99",
                                         stt.get("ttfs_p99_latency"))),
        echo_guard_min_chars=_int(
            _env("LAVA_FDX_ECHO_GUARD_MIN_CHARS",
                 stt.get("echo_guard_min_chars")), 4),
        llm_models=tuple(models),
        llm_temperature=_float(
            _env("LAVA_FDX_LLM_TEMPERATURE", llm.get("temperature")), 0.4),
        llm_idle_timeout_s=_float(llm.get("idle_timeout_s"), 8.0),
        voice_dir=str(voice_dir),
        voice=str(voice),
        tts_warm=_bool(_env("LAVA_FDX_TTS_WARM", tts.get("warm")), True),
        tts_length_scale=_float(tts.get("length_scale"), 1.0),
        tts_noise_scale=_float(tts.get("noise_scale"), 0.667),
        tts_noise_w_scale=_float(tts.get("noise_w_scale"), 0.8),
        endpointing=("smart" if endpointing in ("smart", "http") else "silence"),
        smart_turn_threshold=_float(
            _env("LAVA_FDX_SMART_TURN_THRESHOLD",
                 turn.get("smart_turn_threshold")), 0.5),
        vad_stop_ms=_int(_env("LAVA_FDX_VAD_STOP_MS", turn.get("vad_stop_ms")),
                         200),
        silence_ms=_int(_env("LAVA_FDX_SILENCE_MS", turn.get("silence_ms")),
                        700),
        pre_roll_ms=_int(turn.get("pre_roll_ms"), 150),
        backchannel_max_chars=_int(floor.get("backchannel_max_chars"), 5),
        barge_in_min_ms=_int(_env("LAVA_FDX_BARGE_IN_MIN_MS",
                                  floor.get("barge_in_min_ms")), 180),
        resume_on_false_barge_in=_bool(floor.get("resume_on_false_barge_in"),
                                       True),
        false_barge_in_release_ms=_int(
            floor.get("false_barge_in_release_ms"), 1200),
        frame_gap_quantiles=quantiles,
        interrupt_latency=_bool(metrics.get("interrupt_latency"), True),
        warm_pipeline=_bool(_env("LAVA_FDX_WARM_PIPELINE",
                                 session.get("warm_pipeline")), True),
        idle_timeout_s=_int(session.get("idle_timeout_s"), 300),
        answer=(_env("LAVA_FDX_ANSWER", session.get("answer"))
                or "pipeline").strip().lower(),
        voice_onnx=vd / f"{voice}.onnx",
        voice_json=vd / f"{voice}.onnx.json",
    )
    return cfg


__all__ = ["FDXConfig", "load_fdx_config"]
