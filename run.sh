#!/usr/bin/env bash
# lava — one run.
#
# Boots the appliance ONCE, in the foreground: web console (+ the host
# voice loop when the audio stack is present) until Ctrl-C. No
# daemonizing, no auto-restart, no supervision — every invocation is
# exactly one run; restarting is your call, not the script's.
#
#   ./run.sh                 # 127.0.0.1:8000, data in ./data
#
#   LAVA_HOST=0.0.0.0 LAVA_PORT=8080 LAVA_DATA=/var/lib/lava ./run.sh
#
# Credentials (optional) come from .env next to this script or the
# environment: TAVILY_API_KEY (web search; falls back to DuckDuckGo),
# GEMINI_API_KEY (LLM planner; without it the rule planner answers),
# GROQ_API_KEY (cloud ASR; Gemini's key covers it too), GITHUB_TOKEN
# (github_repo), GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET (Sign-In).
#
# Setup is part of the run now: the core is stdlib-only and a checkout
# still runs as-is, but ./run.sh also performs the one-time setup
# itself — it creates .venv and installs what pyproject.toml declares
# (the [all] extras: PyYAML, the voice stack, the piper binary) on
# first run, and again whenever pyproject.toml changes. LAVA_SETUP=off
# skips the step (offline hosts, CI, a hand-built venv); a failed
# install is a warning, never a brick — the missing pieces still
# degrade honestly at boot.
#
# The audio models come from ./models (LAVA_MODELS_DIR relocates the
# tree; see models/README.md): run.sh points PIPER_DIR and
# LAVA_VAD_ONNX at the piper voice and silero_vad.onnx there, and
# finds the piper binary via PIPER_BIN, a copy shipped in models/
# piper/, or the venv's piper-tts console script — in that order.
# ASR is CLOUD-ONLY: GROQ_API_KEY (Groq's hosted Whisper
# large-v3-turbo) or GEMINI_API_KEY (the same Gemini the planner
# uses) from .env — no speech model ever downloads. sounddevice the
# mic; anything absent is a named line at boot, and the console
# carries the conversation.

set -euo pipefail
cd "$(dirname "$0")"

# .env: exported keys, comments allowed — the documented place for
# secrets, so they never ride on the command line or in git.
# LAVA_DOTENV=off skips it (a shell that already has the vars, tests)
if [ -f .env ] && [ "${LAVA_DOTENV:-}" != "off" ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

# ---- setup: .venv + everything pyproject.toml declares ------------ #
# The stamp (.venv/.pyproject-installed) makes this once-per-change:
# a fresh venv installs, an edited pyproject.toml re-installs, and
# every other start skips the step and boots in seconds. LAVA_SETUP=off
# opts out entirely.
STAMP=.venv/.pyproject-installed
if [ "${LAVA_SETUP:-}" != "off" ]; then
  if [ ! -x .venv/bin/python3 ]; then
    echo "run.sh: no .venv — creating one (python3 -m venv .venv)"
    if ! python3 -m venv .venv; then
      echo "run.sh: WARNING: venv creation failed — using the system" \
           "python3 instead (Debian hosts: apt install python3-venv)" >&2
    fi
  fi
  if [ -x .venv/bin/python3 ] && { [ ! -f "$STAMP" ] ||
                                   [ pyproject.toml -nt "$STAMP" ]; }; then
    echo "run.sh: installing the pyproject.toml packages into .venv" \
         "(pip install -e '.[all]')"
    if .venv/bin/pip install -e '.[all]'; then
      touch "$STAMP"
    else
      echo "run.sh: WARNING: pip install failed — booting with what is" \
           "already here (the core is stdlib-only; the next run retries)" >&2
    fi
  fi
fi

# The interpreter: .venv when it exists (run.sh just built it, or a
# hand-built one), else the system python3. A host without the
# optional pieces still boots, degraded and honest.
if [ -x .venv/bin/python3 ]; then
  PY=.venv/bin/python3
else
  PY=python3
fi

# Run mode: an installed lava (pip install -e . / pip install lava)
# wins — PYTHONPATH only when running straight from this checkout.
if ! "$PY" -c "import lava" >/dev/null 2>&1; then
  export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
fi

# ---- the audio models: ./models is the source ---------------------- #
# silero_vad.onnx and the piper voice (<voice>-<quality>.onnx +
# .onnx.json, flat or in the voice's own folder) live under models/
# (gitignored; models/README.md documents the layout). An explicit
# value — the environment, or .env sourced above — always wins; these
# exports just state the default layout for the python side
# (config.py reads the same names, so both ends agree).
MODELS="${LAVA_MODELS_DIR:-$PWD/models}"
export LAVA_MODELS_DIR="$MODELS"
export PIPER_DIR="${PIPER_DIR:-$MODELS/piper}"
export LAVA_VAD_ONNX="${LAVA_VAD_ONNX:-$MODELS/silero_vad.onnx}"

# the piper binary: PIPER_BIN (env/.env) first, then a copy shipped
# with the models, then the venv's piper-tts console script (installed
# from pyproject.toml above). None found -> leave unset; voice.py also
# probes the PATH and reports honestly.
if [ -z "${PIPER_BIN:-}" ]; then
  PIPER_CAND=""
  for cand in "$MODELS/piper/piper" "$MODELS/piper/bin/piper" \
              "$PWD/.venv/bin/piper"; do
    if [ -x "$cand" ]; then
      PIPER_CAND="$cand"
      break
    fi
  done
  if [ -n "$PIPER_CAND" ]; then
    export PIPER_BIN="$PIPER_CAND"
  fi
fi

# honest notes, not errors: a missing model file is a named line here
# and again at boot — the voice loop stays off, the console carries on
if [ ! -f "$LAVA_VAD_ONNX" ]; then
  echo "run.sh: note: no silero_vad.onnx at $LAVA_VAD_ONNX — VAD off" \
       "(models/README.md has the layout)" >&2
fi
shopt -s nullglob
PIPER_VOICES=("$PIPER_DIR"/*.onnx "$PIPER_DIR"/*/*.onnx)
shopt -u nullglob
if [ "${#PIPER_VOICES[@]}" -eq 0 ]; then
  echo "run.sh: note: no piper voice (.onnx + .onnx.json pair) under" \
       "$PIPER_DIR — neural TTS off (models/README.md has the layout)" >&2
fi

# exec: THE one run — python replaces this shell, so signals (Ctrl-C)
# land on the server directly and the script cannot linger after it
exec "$PY" -m lava serve --web \
  --host "${LAVA_HOST:-127.0.0.1}" \
  --port "${LAVA_PORT:-8000}" \
  --data "${LAVA_DATA:-data}"
