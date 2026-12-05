"""The FDX server: a Pipecat pipeline behind the mic button.

THE SHAPE: Pipecat owns transport, turn policy
and the provider mix; the models are the user's (Groq Whisper Large v3
Turbo, the Gemini chain, local Piper) — all from fdx.yaml, nothing
hardcoded. The mic button's click is the whole client contract: ON
opens the WebSocket and streams AEC'd mic audio; OFF stops and closes.

THE PIPELINE::

    ws-in ─> [input transport: Silero VAD + Smart Turn v3]
          ─> Groq Whisper STT ─> FDX floor gate (echo/backchannel)
          ─> LLM user aggregator ─> Gemini chain
          ─> sentence aggregator ─> Piper TTS ─> ws-out

How Pipecat 1.17 does the eight-pitfall work:

  * SEMANTIC ENDPOINTING (pitfall 2): the turn strategies ride the
    LLMUserAggregator — ``TurnAnalyzerUserTurnStopStrategy`` feeding
    ``LocalSmartTurnAnalyzerV3`` (the model ships inside pipecat; no
    HTTP service). ``SmartTurnParams.stop_secs`` is fdx.yaml's
    ``silence_ms``/1000 — the CEILING, not the trigger: the model
    commits the turn when its end-of-turn probability crosses the
    threshold, the silence timer only as backstop. The VAD's own stop
    window is the separate ``vad_stop_ms``/1000 (the stt-benchmark
    default, 0.2 s): VAD hands off fast, the model judges slow —
    pipecat's shipped STT p99 numbers assume that 0.2 s window.
  * INTERRUPTIONS (pitfalls 3/4): the aggregator broadcasts
    InterruptionFrame when the user starts a turn; the output
    transport PAUSES playout (reversible) and only a committed turn's
    cancel drops the queued audio — pause-and-resume, not destruction.
  * BACKCHANNELS (pitfall 3): the FDX gate (below) swallows the
    unambiguous listener tokens before they ever become a turn.
  * ECHO GUARD (pitfall 8): the same gate drops transcripts born while
    the agent was speaking, unless they clear the guard or carry
    urgent intent.
  * THE TAIL (pitfall 5): the gate timestamps every outbound audio
    frame into FrameGapTracker (p999 included) and the serializer
    surfaces it as a ``metrics`` event on request.
  * WARM (pitfalls 6/7): the worker/pipeline is built and started at
    server boot (``session.warm_pipeline: true`` — the default); the
    WS transport accepts the mic's connection whenever it clicks ON.
    No model loads at click time; Piper is in-process (resident by
    construction, ``tts.warm``), Smart Turn's ONNX is loaded once at
    boot, Groq/Gemini are stateless HTTP. Cold start: both flags
    false — a doorbell listener holds the port and the first client
    knock (the console's TTS link opens at page load) boots the stack;
    the client's quiet reconnect lands on the warm pipeline.

THE THREADS: ``lava fdx`` runs the pipecat loop in its own asyncio
loop/thread (Pipecat is async-native); the CLI blocks in the
foreground like ``lava serve``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

from lava.fdx import FDXConfig, load_fdx_config
from lava.fdx.floor import FloorPolicy, FrameGapTracker

log = logging.getLogger("lava.fdx")

# The pipecat imports are lazy: the core stays stdlib-only (pyproject
# declares no dependencies) and the error names the fix instead of an
# import-time crash — the same degrade-honestly rule as the rest of lava.

# How far the playout may run ahead of real time: the client's frame
# queue schedules ahead unconditionally, so this IS its stutter margin —
# deep enough to ride out a Wi-Fi hiccup on a small board, shallow
# enough that a barge-in stops the voice within the user's patience.
_SPEAK_AHEAD_S = 4.0

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+[\"')\]]*|[^.!?]+$")


def _split_sentences(text: str) -> list[str]:
    """One speak's text as sentence chunks: Piper renders per SENTENCE,
    so the first audio frames leave after ~one sentence's synthesis —
    not after the WHOLE answer's (a long report previously synthesized
    in full before its first frame: seconds of dead air, the single
    worst voice-UX sin). A terminator counts only when the original
    text follows it with whitespace or ends there — a DECIMAL POINT
    ("PHP 4,002,579.84") never ends a sentence, and this agent speaks
    prices. A text with no sentence punctuation is one chunk."""
    out: list[str] = []
    pos = 0
    for m in _SENTENCE_RE.finditer(text or ""):
        rest = (text or "")[m.end():]
        if rest and rest[0].isdigit():
            continue                        # "579.84" — a decimal, not
        out.append((text or "")[pos:m.end()].strip())   # a sentence end
        pos = m.end()
    if pos < len(text or ""):
        tail = (text or "")[pos:].strip()
        if tail:
            out.append(tail)
    return out or [text or ""]

SYSTEM_PROMPT = (
    "You are Lava, a voice assistant in a full-duplex conversation. "
    "Your answers are SPOKEN aloud: keep them short, conversational, "
    "one or two sentences unless the user asks for detail. Never use "
    "markdown, lists or code — plain speech only. If the user "
    "interrupted a previous answer, acknowledge it briefly and answer "
    "the new question."
)


def _build_pipeline_parts(cfg: FDXConfig, on_speak=None,
                          on_speak_stop=None) -> dict[str, Any]:
    """Assemble the processors and worker — the WARM pool (pitfall 6).
    ``on_speak`` / ``on_speak_stop``: the chat mode's voice — the server's
    Piper answers, handed to the gate as callbacks."""
    from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import (
        LocalSmartTurnAnalyzerV3)
    from pipecat.audio.vad.silero import SileroVADAnalyzer, VADParams
    from pipecat.frames.frames import OutputAudioRawFrame, TranscriptionFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair, LLMUserAggregatorParams,
        LLMAssistantAggregatorParams)
    from pipecat.processors.aggregators.sentence import SentenceAggregator
    from pipecat.transports.websocket.server import (
        SingleClientWebsocketServerParams,
        SingleClientWebsocketServerTransport)
    from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
    from pipecat.turns.user_turn_strategies import UserTurnStrategies

    from lava.fdx.serializer import FDXSerializer
    from lava.fdx.services import (build_audio_in_filter, build_llm,
                                   build_stt, build_tts)
    from lava.fdx.gate import make_gate_processor

    gate = make_gate_processor(cfg, on_speak=on_speak,
                               on_speak_stop=on_speak_stop)

    # ---- the wire -------------------------------------------------------- #
    serializer = FDXSerializer(sample_rate=cfg.sample_rate,
                               channels=cfg.channels)
    transport = SingleClientWebsocketServerTransport(
        SingleClientWebsocketServerParams(
            audio_in_enabled=True,
            audio_in_sample_rate=cfg.sample_rate,
            audio_in_channels=cfg.channels,
            audio_in_filter=build_audio_in_filter(cfg),
            audio_out_enabled=True,
            audio_out_sample_rate=cfg.sample_rate,
            audio_out_channels=cfg.channels,
            serializer=serializer,
        ),
        host=cfg.host,
        port=cfg.port,
    )

    # ---- semantic endpointing (pitfall 2) -------------------------------- #
    smart_turn = LocalSmartTurnAnalyzerV3(
        params=SmartTurnParams(stop_secs=cfg.silence_ms / 1000.0,
                               pre_speech_ms=cfg.pre_roll_ms))
    strategies = UserTurnStrategies(
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=smart_turn)])

    # ---- the cascade, in audio order ------------------------------------- #
    stt = build_stt(cfg)                       # Groq Whisper v3 Turbo
    # the gate (with the chat voice callbacks) was built above

    context = LLMContext()
    pair = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=strategies,
            # VAD reports fast (the benchmark window), Smart Turn
            # decides: tying the VAD window to the silence_ms ceiling
            # made every turn pay the ceiling in dead air first
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(stop_secs=cfg.vad_stop_ms / 1000.0,
                                 confidence=cfg.vad_confidence)),
        ),
        assistant_params=LLMAssistantAggregatorParams(),
    )

    if cfg.answer == "chat":
        # TRANSCRIBE-ONLY (session.answer: chat): VAD, Smart Turn and
        # the floor gates commit the turn and the gate's tee hands the
        # transcript to the browser — the ANSWER is the console's chat
        # ask (the full agentic loop), read by the chat mode's local
        # Piper (_speak, over the client's {"type":"speak"} event). No
        # LLM, no pipeline TTS here: nothing can double-answer the
        # chat.
        pipeline = Pipeline([
            transport.input(),
            stt,
            gate,
            pair.user(),
            transport.output(),
        ])
        worker = PipelineWorker(pipeline, cancel_on_idle_timeout=False)
        return dict(transport=transport, worker=worker, pipeline=pipeline,
                    gate=gate, pair=pair, context=context, stt=stt)

    llm = build_llm(cfg, cfg.llm_models[0])   # the chain's first model
    sentences = SentenceAggregator()
    tts = build_tts(cfg)                       # local Piper voice

    # the user aggregator rides between STT and the LLM (turn handling);
    # the assistant aggregator after the output (context writes).
    pipeline = Pipeline([
        transport.input(),
        stt,
        gate,
        pair.user(),
        llm,
        sentences,
        tts,
        transport.output(),
        pair.assistant(),
    ])

    worker = PipelineWorker(pipeline, cancel_on_idle_timeout=False)
    return dict(transport=transport, worker=worker, pipeline=pipeline,
                gate=gate, pair=pair, context=context, stt=stt,
                llm=llm, tts=tts)


class FDXServer:
    """One warm pipeline behind the mic button."""

    def __init__(self, cfg: FDXConfig) -> None:
        self.cfg = cfg
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._worker: Any = None
        self._transport: Any = None
        self._gate: Any = None
        self._runner: Any = None
        self.metrics: FrameGapTracker | None = None
        self.floor: FloorPolicy | None = None
        # the chat mode's voice: a warm Piper (loaded at boot with the
        # rest of the pool — or on the first answer, tts.warm: false)
        # and the client socket its answers stream to
        self._piper: Any = None
        self._piper_dead = False      # a failed cold load stays failed
        self._piper_future: Any = None   # the in-flight lazy load
        self._client_ws: Any = None
        self._speak_gen = 0
        # cold start (session.warm_pipeline: false): a doorbell listener
        # holds the port until the first client knock boots the stack
        self._doorbell: Any = None
        self._boot_lock: Any = asyncio.Lock()
        self._booted = False
        self._boot_tasks: set = set()

    def start(self) -> None:
        """Boot the warm pipeline in its own loop/thread, then return."""
        if self._thread is not None:
            return

        def _body() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            try:
                loop.run_until_complete(self._run())
            except Exception as e:                     # pragma: no cover
                log.error("fdx loop died: %s", e)
            finally:
                try:
                    loop.close()
                except Exception:                      # pragma: no cover
                    pass

        self._thread = threading.Thread(target=_body, name="lava-fdx",
                                        daemon=True)
        self._thread.start()
        ok = self._ready.wait(timeout=60)
        if not ok:
            raise RuntimeError("fdx pipeline failed to boot (see log)")

    async def _run(self) -> None:
        """Warm boot (the default): the whole voice stack loads now and
        the pipeline serves forever. Cold (session.warm_pipeline:
        false): a doorbell holds the port; the first client knock —
        the console's TTS link opens at page load, a mic click retries —
        boots the stack, and the client's quiet reconnect lands on it."""
        if self.cfg.warm_pipeline:
            await self._boot_and_serve()
        else:
            await self._cold_watch()

    async def _cold_watch(self) -> None:
        """The cold server: no models, no pipeline — just a knock
        listener on the port. Boots fast; the RAM is spent only when a
        client actually shows up."""
        self._doorbell = await asyncio.start_server(
            self._on_knock, self.cfg.host, self.cfg.port)
        self._ready.set()      # up = knocks accepted; models come later
        log.info("fdx: cold start — the voice stack boots on the first "
                 "client knock")
        await self._doorbell.serve_forever()

    async def _on_knock(self, reader: Any, writer: Any) -> None:
        """A client arrived at a cold server: close it (the client's
        quiet reconnect will land on the warm stack) and boot."""
        try:
            writer.close()
        except Exception:                      # pragma: no cover
            pass
        task = asyncio.create_task(self._boot_and_serve())
        self._boot_tasks.add(task)
        task.add_done_callback(self._boot_tasks.discard)

    async def _boot_and_serve(self) -> None:
        """Build the pipeline, load the warm models, then serve —
        idempotent (the doorbell's concurrent knocks converge here)."""
        from pipecat.workers.runner import WorkerRunner

        runner = None
        try:
            async with self._boot_lock:
                if self._booted:
                    return
                # the chat mode's voice (tts.warm: true — cold mode's
                # voice loads on the first answer instead)
                if self.cfg.tts_warm:
                    loop = asyncio.get_running_loop()
                    self._piper = await loop.run_in_executor(
                        None, self._load_piper)
                parts = _build_pipeline_parts(
                    self.cfg, on_speak=self._speak,
                    on_speak_stop=self._speak_stop)
                self._transport = parts["transport"]
                self._worker = parts["worker"]
                self._gate = parts["gate"]
                self.metrics = self._gate.metrics
                self.floor = self._gate.floor

                @self._transport.event_handler("on_client_connected")
                async def _on_connected(transport, websocket):
                    self._client_ws = websocket
                    log.info("client attached — the console's voice link "
                             "is live")

                @self._transport.event_handler("on_client_disconnected")
                async def _on_disconnected(transport, websocket):
                    if self._client_ws is websocket:
                        self._client_ws = None
                    log.info("client detached — pipeline stays warm")

                runner = WorkerRunner(handle_sigint=False,
                                      handle_sigterm=False)
                self._runner = runner
                await runner.add_workers(self._worker)
                # release the doorbell's port: the transport binds it next
                if self._doorbell is not None:
                    self._doorbell.close()
                    await self._doorbell.wait_closed()
                    self._doorbell = None
                self._booted = True
                self._ready.set()
        except Exception as exc:               # pragma: no cover
            log.error("fdx boot failed (%s) — the doorbell stays up; "
                      "the next knock retries", exc)
            return
        log.info("fdx: voice stack warm — the pipeline is live")
        await runner.run()

    def stop(self) -> None:
        if self._loop and self._runner:
            try:
                asyncio.run_coroutine_threadsafe(
                    self._runner.stop_when_done(), self._loop).result(
                        timeout=10)
            except Exception:                          # pragma: no cover
                pass
        if self._loop and self._doorbell is not None:
            try:
                asyncio.run_coroutine_threadsafe(
                    self._close_doorbell(), self._loop).result(timeout=5)
            except Exception:                          # pragma: no cover
                pass
        if self._thread:
            self._thread.join(timeout=10)

    async def _close_doorbell(self) -> None:
        if self._doorbell is not None:
            self._doorbell.close()
            await self._doorbell.wait_closed()
            self._doorbell = None

    def metrics_snapshot(self) -> dict:
        return self.metrics.snapshot() if self.metrics else {}

    # ---- the chat mode's voice: Piper reads the answers ---------------- #

    def _load_piper(self) -> Any:
        """The chat mode's TTS: the same LOCAL Piper voice the pipeline
        mode uses — warm at boot (tts.warm: true, the default) or on the
        first answer (tts.warm: false). A missing voice here is a log
        line: the console falls back to its browser voice, never a dead
        turn."""
        try:
            from piper import PiperVoice
            voice = PiperVoice.load(str(self.cfg.voice_onnx))
            log.info("piper speak voice loaded: %s", self.cfg.voice)
            return voice
        except Exception as exc:                   # pragma: no cover
            log.warning("piper voice unavailable (%s) — the console's "
                        "browser voice reads answers", exc)
            return None

    async def _load_piper_async(self) -> Any:
        """The cold-mode lazy load: once, off the loop, failure sticky
        (a voice that will not load is warned about once, not per
        answer)."""
        if self._piper_future is None:
            loop = asyncio.get_running_loop()
            self._piper_future = loop.run_in_executor(None, self._load_piper)
        loaded = await self._piper_future
        if loaded is None:
            self._piper_dead = True
        return loaded

    def _speak(self, text: str) -> None:
        """The console sent an answer to be READ (runs on the pipeline
        thread): hand it to the fdx loop fire-and-forget — blocking here
        would freeze the pipeline for the whole playout. The echo
        guard's window opens in the coroutine (the agent is about to
        speak) and closes when the stream ends."""
        if not (self._client_ws and text.strip()):
            return
        if self._loop is None:
            return
        if self._piper is None:
            # warm mode: still None = the boot load failed (warned once)
            # — the console's fallback reads. Cold mode: the coroutine
            # loads it, unless a load already failed once.
            if self.cfg.tts_warm or self._piper_dead:
                return
        self._speak_gen += 1
        gen = self._speak_gen
        asyncio.run_coroutine_threadsafe(self._speak_coro(text, gen),
                                         self._loop)

    async def _speak_coro(self, text: str, gen: int) -> None:
        import numpy as np
        from piper import SynthesisConfig

        floor = self.floor
        if floor is not None:
            floor.agent_started_speaking(time.time())
        await self._send_event({"type": "agent-speaking", "on": True})
        if self._piper is None:
            # tts.warm: false — the first answer pays the voice load
            # (once, off the loop; every answer after finds it resident)
            self._piper = await self._load_piper_async()
            if self._piper is None:
                return          # the load failed: the fallback reads
        rate = self.cfg.sample_rate
        try:
            synth = SynthesisConfig(
                length_scale=self.cfg.tts_length_scale,
                noise_scale=self.cfg.tts_noise_scale,
                noise_w_scale=self.cfg.tts_noise_w_scale)
            loop = asyncio.get_running_loop()
            t0 = time.monotonic()
            spoken_s = 0.0                          # audio handed over
            sentences = _split_sentences(text)
            idx = 0

            def render(sentence: str) -> tuple[bytes, int]:
                chunks = list(self._piper.synthesize(sentence,
                                                     syn_config=synth))
                native = chunks[0].sample_rate if chunks else rate
                raw = b"".join(c.audio_int16_bytes for c in chunks)
                return raw, native

            def start_next() -> asyncio.Task | None:
                """Render the next sentence in the executor — while the
                CURRENT one streams, so the Pi's ~2-3s per-sentence
                synthesis hides inside the previous sentence's playout
                instead of pausing the voice between sentences."""
                nonlocal idx
                if idx >= len(sentences):
                    return None
                task = loop.run_in_executor(None, render, sentences[idx])
                idx += 1
                return task

            render_task = start_next()
            while render_task is not None:
                if gen != self._speak_gen or self._client_ws is None:
                    return                          # superseded/stopped
                raw, native = await render_task
                render_task = start_next()          # prefetch, then stream
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
                if native != rate:
                    x = np.arange(len(pcm)) * rate / native
                    pcm = np.interp(np.arange(int(len(pcm) * rate / native)),
                                    x, pcm)
                pcm = pcm.astype(np.int16)
                frame = rate // 50                  # 20 ms of samples
                for i in range(0, len(pcm) - frame + 1, frame):
                    if gen != self._speak_gen or self._client_ws is None:
                        return                      # stopped: die mid-word
                    await self._client_ws.send(pcm[i:i + frame].tobytes())
                    spoken_s += frame / rate
                    if i and i % (frame * 45) == 0:
                        # pace against REAL time: at most ~4s ahead of
                        # the listener (the old fixed 0.9s-burst/0.85s-
                        # sleep cycle kept the client's jitter buffer
                        # under a second — every network hiccup was
                        # audible). A newer speak or a Stop ends this
                        # stream at the very next frame.
                        ahead = spoken_s - (time.monotonic() - t0)
                        if ahead > _SPEAK_AHEAD_S:
                            await asyncio.sleep(min(ahead - _SPEAK_AHEAD_S,
                                                    1.0))
        except Exception as exc:                    # pragma: no cover
            log.warning("piper speak failed: %s", exc)
        finally:
            if floor is not None and gen == self._speak_gen:
                floor.agent_stopped_speaking(time.time())
            await self._send_event({"type": "agent-speaking", "on": False})

    async def _send_event(self, event: dict) -> None:
        ws = self._client_ws
        if ws is not None:
            try:
                await ws.send(json.dumps(event))
            except Exception:                       # pragma: no cover
                pass

    def _speak_stop(self) -> None:
        """The console's Stop (or a barge-in): the reading ends NOW —
        the generation bump kills the stream mid-word and closes the
        echo window, so the user's next words are theirs, not echo."""
        self._speak_gen += 1
        if self.floor is not None:
            self.floor.agent_stopped_speaking(time.time())
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(
                self._send_event({"type": "agent-speaking", "on": False}),
                self._loop)


def run_fdx(config_path: Path | None = None) -> int:
    """``lava fdx``: boot the voice server in the foreground."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = load_fdx_config(config_path)
    log.info("fdx: stt=%s llm=%s voice=%s@%s endpointing=%s (threshold %.2f)",
             cfg.stt_model, " -> ".join(cfg.llm_models), cfg.voice,
             cfg.voice_dir, cfg.endpointing, cfg.smart_turn_threshold)
    log.info("fdx: pipeline %s, chat voice %s",
             "warm at boot" if cfg.warm_pipeline
             else "cold (boots on the first client)",
             "warm at boot" if cfg.tts_warm
             else "cold (loads on the first answer)")
    server = FDXServer(cfg)
    server.start()
    try:
        while True:
            time.sleep(0.4)
    except KeyboardInterrupt:
        log.info("fdx: ctrl-c — stopping")
    finally:
        server.stop()
    return 0


__all__ = ["FDXServer", "run_fdx", "SYSTEM_PROMPT",
           "_build_pipeline_parts"]
