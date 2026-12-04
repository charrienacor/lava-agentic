"""The provider services, built from FDXConfig — never hardcoded.

One factory per stage; the model names, keys, urls and the voice path
all come from the frozen config (fdx.yaml + environment). The Pipecat
imports are LAZY — the core stays stdlib-only (pyproject declares no
dependencies; ``pip install pipecat-ai[google] piper-tts`` is the
documented optional step, and without it the module says what is
missing instead of crashing at import time — the same degrade-honestly
rule the rest of lava follows).

Piper voice path: the shipped service resolves ``voice`` to
``<download_dir>/<voice>.onnx`` and DOWNLOADS it if absent. Ours must
load the user's LOCAL files — ``/models/piper/en_US-hfc_female-medium
.onnx`` + ``.onnx.json`` — so the factory subclasses the service and
overrides the resolution: an absolute ``voice_dir`` is used verbatim,
no download ever runs (the files were validated at config load).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


def _pipecat_module(name: str):
    """Import a pipecat module or raise a useful error."""
    try:
        return importlib.import_module(name)
    except ImportError as e:
        raise ImportError(
            f"Full Duplex needs pipecat-ai installed: {e}\n"
            "  pip install 'pipecat-ai[google]' piper-tts"
        ) from e


# --------------------------------------------------------------------------- #
# ASR — Groq Whisper Large v3 Turbo                                            #
# --------------------------------------------------------------------------- #

def build_stt(cfg) -> Any:
    """Groq's hosted Whisper; model + base_url + language from config.

    ``stt.ttfs_p99_latency`` (when set) overrides the shipped STT p99
    the turn-stop strategy uses as its "the final transcript never
    came" safety net — the number to pass after re-running pipecat's
    stt-benchmark with this deployment's turn windows. Unset keeps the
    library's benchmark value (measured at the VAD default of 0.2 s,
    which turn.vad_stop_ms holds)."""
    groq = _pipecat_module("pipecat.services.groq.stt")
    groq_stt = groq.GroqSTTService

    settings = groq_stt.Settings(
        model=cfg.stt_model,
        language=cfg.stt_language or "en-US",
    )
    kwargs = {}
    if cfg.stt_ttfs_p99 is not None:
        kwargs["ttfs_p99_latency"] = cfg.stt_ttfs_p99
    return groq_stt(
        api_key=_require_key("GROQ_API_KEY"),
        settings=settings,
        base_url=cfg.stt_base_url,
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# LLM — the Gemini chain, tried in order                                      #
# --------------------------------------------------------------------------- #

def build_llm(cfg, model: str) -> Any:
    """One GoogleLLMService per model in the chain (see llm_chain).

    ``model`` is the concrete name; the CHAIN (which model first, which
    fallback) is the pipeline's, not the service's.
    """
    google = _pipecat_module("pipecat.services.google.llm")

    return google.GoogleLLMService(
        api_key=_require_key("GEMINI_API_KEY"),
        settings=google.GoogleLLMService.Settings(
            model=model,
            temperature=cfg.llm_temperature,
        ),
    )


def llm_chain(cfg) -> tuple[str, ...]:
    """The chain from config — the first model that answers wins."""
    return cfg.llm_models


# --------------------------------------------------------------------------- #
# TTS — Piper, local voice files, no download                                 #
# --------------------------------------------------------------------------- #

def build_tts(cfg) -> Any:
    """Piper against the LOCAL .onnx voice — no download, ever.

    The shipped service resolves ``download_dir / f"{voice}.onnx"` and
    only downloads when that file is MISSING. Pointing
    ``download_dir`` at ``cfg.voice_dir`` makes it resolve exactly the
    user's ``/models/piper/en_US-hfc_female-medium.onnx`` — and the
    config loader already validated both files exist (a missing voice
    fails the server at boot, not the first sentence), so the download
    branch is dead code on this deployment. Piper finds the
    ``.onnx.json`` next to the model, as piper-tts requires. ``warm``
    (pitfall 6) is the pipeline keeping this service resident — see
    fdx_server.py.
    """
    piper_svc = _pipecat_module("pipecat.services.piper.tts")

    return piper_svc.PiperTTSService(
        settings=piper_svc.PiperTTSService.Settings(
            voice=cfg.voice,
            length_scale=cfg.tts_length_scale,
            noise_scale=cfg.tts_noise_scale,
            noise_w_scale=cfg.tts_noise_w_scale,
        ),
        download_dir=Path(cfg.voice_dir),
    )


def build_audio_in_filter(cfg) -> Any | None:
    """The mic's noise conditioning, from config (audio.noise_filter).

    ``rnnoise`` runs the RNNoise RNN over the inbound audio — the
    "sensitive mic" cure: keyboards, fans and playout bleed stop looking
    like speech to the VAD and the STT. The filter resamples to and from
    its internal 48 kHz itself, so the transport's 16 kHz needs nothing
    special. ``none`` (or anything unrecognized) passes raw audio —
    degraded, never broken.
    """
    name = (cfg.noise_filter or "none").strip().lower()
    if name != "rnnoise":
        return None
    try:
        rnnoise_filter = _pipecat_module(
            "pipecat.audio.filters.rnnoise_filter")
    except ImportError as exc:
        # the config asks for RNNoise but the extra is not installed:
        # the voice server degrades to raw audio (a log line at boot),
        # never a dead pipeline over an optional filter
        import logging
        logging.getLogger("lava.fdx").warning(
            "audio.noise_filter=rnnoise but the rnnoise extra is not "
            "installed (%s) — raw mic audio passes through; install "
            "with: pip install 'pipecat-ai[rnnoise]'", exc)
        return None
    return rnnoise_filter.RNNoiseFilter()


def _require_key(name: str) -> str:
    import os
    key = os.environ.get(name)
    if not key:
        raise RuntimeError(
            f"{name} is not set — put it in .env (see .env.example) "
            f"or the real environment; the fdx server refuses to boot "
            f"with a missing credential, never with a fake one")
    return key


__all__ = ["build_stt", "build_llm", "llm_chain", "build_tts",
           "build_audio_in_filter"]
