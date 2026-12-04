# lava fdx — the Full-Duplex voice pipeline

The mic button in the web console, wired end to end: **ON** starts the
voice pipeline (mic capture with echo cancellation, the WebSocket to
the voice server, live transcripts under the composer), **OFF** stops
everything. The backend is a **Pipecat** pipeline you own end to end —
transport, turn policy, provider mix — while the models stay managed
APIs plus one local voice. Every model, port and threshold is
**config, not code** (`config/fdx.yaml` + `.env`).

## The stack

| Stage | What | Where it's configured |
| --- | --- | --- |
| ASR | Whisper Large v3 Turbo via Groq | `stt.model`, `GROQ_API_KEY` |
| Noise | RNNoise RNN on the inbound mic (a "sensitive" mic hears keyboards, fans and playout as speech) | `audio.noise_filter`, `audio.vad_confidence` |
| LLM | Gemini chain: 3.5-flash-lite → 4-hydrogen → 3.8-flash | `llm.models` |
| TTS | Piper, local voice `en_US-hfc_female-medium` | `tts.voice_dir` + `tts.voice` (`models/piper/`) |
| Endpointing | Smart Turn v3, local ONNX in-process (ships inside pipecat) | `turn.*` |
| Transport | One WebSocket, binary PCM + JSON events | `server.host/port` |

## Run it

```bash
# .env (next to run.sh) carries the secrets — add as configured:
#   GROQ_API_KEY=...     the voice server's Whisper STT
#   GEMINI_API_KEY=...   the pipeline mode's LLM chain

./run.sh                                      # console + voice server, ONE run
./run.sh fdx                                  # the voice server alone (foreground)
LAVA_FDX=off ./run.sh                         # the console alone

# the voice stack lives in pyproject.toml ([voice]): ./run.sh installs
# it into .venv automatically on first run (LAVA_FDX=off installs the
# [yaml] extra only). The manual equivalent, for the record:
#   pip install -e '.[voice]'
#
# the two-shell equivalent, for the record:
#   lava serve --web                           # the console
#   lava fdx                                   # the voice server (config in fdx.yaml)
```

`./run.sh` starts the console AND the voice server as one run — one
Ctrl-C stops both, and the voice server dies with the console (never a
loose process). An earlier voice server of this checkout is restarted
(fresh code); one from another program is reused (it answers the same
wire protocol) — and `./run.sh fdx` against one simply has nothing to
do. A missing pipecat/piper install, voice file or key is a warning
+ a hint, and the console runs alone.

Click the mic button: the glyph becomes the send button's own orange
circle carrying the animated waveform, and the console starts
listening. Click again: everything stops.

## Who answers — `session.answer`

`config/fdx.yaml`'s `session.answer` picks who answers a committed
user turn (env override: `LAVA_FDX_ANSWER`):

* **`chat` (shipped)** — this pipeline only **transcribes** (Silero VAD,
  Smart Turn v3, the echo/backchannel gates). The console types the
  live transcript into the chatbox, SENDS the committed turn as a chat
  message, and the full agentic answer (tools, citations) comes back
  over the chat's own socket, read aloud by the browser's
  `speechSynthesis`. A barge-in replaces the draft in the chatbox and
  the next committed turn sends after it; an in-flight answer yields to
  the new turn (the same Stop semantics as a click).
* **`pipeline`** — the classic duplex answer: this pipeline's own
  Gemini chain + local Piper voice speak over the fdx WebSocket and
  the status line narrates; nothing is auto-sent.

The server announces its mode on every mic connect (the `fdx-mode`
event), so the console's behavior always follows the file.

The pipeline (audio order):

```
ws-in ─> [Silero VAD + Smart Turn v3] ─> Groq Whisper STT
      ─> FDX gate (echo guard + backchannel gate)
      ─> LLM user aggregator ─> Gemini chain
      ─> sentence aggregator ─> Piper TTS ─> ws-out
```

## The eight pitfalls → the code

1. **No client-side echo cancellation.** `fdx.js` opens the mic with
   `echoCancellation/noiseSuppression/autoGainControl` — the browser's
   AEC runs before anything is sent. The server *also* guards: pitfall
   8's echo check below.
2. **Silence-only endpointing.** Semantic endpointing is the default:
   `LLMUserAggregator` runs `TurnAnalyzerUserTurnStopStrategy` with the
   **local Smart Turn v3 analyzer** (the ONNX model ships inside
   pipecat — in-process, no HTTP service). `silence_ms` is the
   ceiling, not the trigger.
3. **Barge-in too eager.** Two guards: blips under `barge_in_min_ms`
   never contest the floor; backchannels ("mm-hmm", "uh-huh") are
   swallowed by the FDX gate (`floor.py: is_backchannel`) — they never
   become turns.
4. **Destructive interruption.** Pipecat's interruption path *pauses*
   playout (reversible); only a committed user turn cancels the rest.
   `floor.py: on_user_barge_in` / `barge_in_continues` implements
   pause → resume (false alarm costs nothing) → yield (commit).
5. **Measuring only p50/p95.** `FrameGapTracker` records every outbound
   frame's gap and reports the configured quantiles — **p999 included**
   — plus interruption latency measured *separately*
   (`metrics.frame_gap_quantiles`).
6. **Cold model pools.** The whole pipeline — STT, LLM, TTS, Smart
   Turn's ONNX — is built at `lava fdx` boot and stays warm
   (`session.warm_pipeline`). A mic click never pays a model load.
7. **Transport setup on mobile.** One plain WebSocket per mic click to
   a warm server — no six-RTT WebRTC negotiation at click time.
8. **ASR hallucination on echo.** The FDX gate drops final transcripts
   born while the agent was still speaking, unless they clear
   `echo_guard_min_chars` of fresh speech or carry urgent intent
   ("stop", "wait", "hold on") — an urgent stop survives the echo
   filter.

## The wire protocol (fdx.js ↔ lava fdx)

One WebSocket (`ws://host:port/fdx`, the console builds the URL from
`config/fdx.yaml` — default `127.0.0.1:8755`):

* **binary** both ways — 16-bit LE mono 16 kHz PCM, 20 ms per message
  (320 B); no header, no length prefix — a message IS the frame, and
  its length must divide evenly (`FDXSerializer` in
  `src/lava/fdx/serializer.py`);
* **text** = JSON events. Client → server: `ready` (the mic is live),
  `barge-in` (the browser's own echo detector — a second, independent
  opinion), `stop`. Server → client: `partial` / `final` transcripts,
  `user-turn` (the floor committed to the user), `agent-speaking`
  (on/off), `fdx-mode` (the `session.answer` announcement), `metrics`
  (the p999 report), `error`.

## Configuration

Everything is `config/fdx.yaml`; environment variables override 1:1 —
`LAVA_FDX_HOST`, `LAVA_FDX_PORT`, `LAVA_FDX_SAMPLE_RATE`,
`LAVA_FDX_NOISE_FILTER`, `LAVA_FDX_VAD_CONFIDENCE`,
`LAVA_FDX_STT_MODEL`, `LAVA_FDX_STT_BASE_URL`, `LAVA_FDX_STT_LANGUAGE`,
`LAVA_FDX_LLM_MODELS` (comma list), `LAVA_FDX_LLM_TEMPERATURE`,
`LAVA_FDX_TTS_VOICE_DIR`, `LAVA_FDX_TTS_VOICE`, `LAVA_FDX_TTS_WARM`,
`LAVA_FDX_ENDPOINTING`, `LAVA_FDX_SMART_TURN_THRESHOLD`,
`LAVA_FDX_VAD_STOP_MS`, `LAVA_FDX_SILENCE_MS`,
`LAVA_FDX_WARM_PIPELINE`, `LAVA_FDX_BARGE_IN_MIN_MS`,
`LAVA_FDX_ECHO_GUARD_MIN_CHARS`, `LAVA_FDX_ANSWER` (the whole table
lives in `src/lava/fdx/__init__.py`'s docstring;
`LAVA_FDX_CONFIG_DIR` relocates the file itself). Swap models by
editing the file — the code never reads a model name that isn't in the
config. Tests prove it: `tests/test_fdx.py` loads a *different*
fdx.yaml and asserts the stack follows the file.

A missing fdx.yaml boots on the built-in defaults (the same values the
shipped file writes). The Piper voice files are the one hard
requirement: `<voice_dir>/<voice>.onnx` + `.onnx.json` must exist at
boot, and a missing file is a clear startup error with the one-line
`curl` to fetch the voice from Hugging Face.

## Files

| File | What |
| --- | --- |
| `config/fdx.yaml` | all values: models, rates, thresholds, ports |
| `src/lava/fdx/__init__.py` | the config resolution (yaml + env → frozen config) |
| `src/lava/fdx/services.py` | provider factory: Groq STT, Gemini chain, local Piper |
| `src/lava/fdx/serializer.py` | the wire protocol (binary PCM + JSON events) |
| `src/lava/fdx/floor.py` | the floor policy — the eight pitfalls' rules |
| `src/lava/fdx/gate.py` | the policy applied inside the pipeline |
| `src/lava/fdx/server.py` | the pipeline, the warm server, `lava fdx` |
| `src/lava/web/static/fdx.js` | the mic button's engine (mic + WS + playout) |
| `src/lava/web/static/fdx-worklet.js` | the capture worklet (Int16 PCM, 20 ms) |
| `tests/test_fdx.py` | config/serializer/floor-policy tests |

## Verification

* `tests/test_fdx.py` — 14 tests: config resolution (including the
  shipped yaml and env overrides), the wire protocol, and every
  pitfall rule as a plain call/answer (the floor policy imports no
  pipecat — it is tested pure);
* the fdx tests run with the full suite;
* the console was driven end-to-end in a browser against a mock fdx
  socket: mic ON starts the chain (status line shows live transcripts),
  OFF tears it down, a failed start leaves the button untouched.
