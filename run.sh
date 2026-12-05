#!/usr/bin/env bash
# lava — one run.
#
# Boots everything ONCE, in the foreground: the web console AND (by
# default) the Full-Duplex voice server, until Ctrl-C. No daemonizing,
# no auto-restart, no supervision — every invocation is exactly one
# run; restarting is your call, not the script's.
#
#   ./run.sh                 # console on 0.0.0.0:8000 + voice server on
#                            # 0.0.0.0:8755 (LAN-visible; LAVA_HOST or
#                            # LAVA_FDX_HOST=127.0.0.1 for a private run)
#   ./run.sh fdx             # the voice server alone (foreground)
#   LAVA_FDX=off ./run.sh    # the console alone, exactly as before
#
#   LAVA_HOST=0.0.0.0 LAVA_PORT=8080 LAVA_DATA=/var/lib/lava ./run.sh
#
# The voice server is optional at every seam: a missing pipecat/piper
# install, a missing voice file or credential is a warning + a hint,
# never a brick — the console IS the app, and the mic button degrades
# exactly like every other optional extra.
#
# Credentials (optional) come from .env next to this script or the
# environment: TAVILY_API_KEY (web search; falls back to DuckDuckGo),
# GEMINI_API_KEY (LLM planner; without it the rule planner answers),
# GITHUB_TOKEN (github_repo), GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET
# (Sign-In), GROQ_API_KEY (the fdx voice server's Whisper STT).

# LAN-visible by default (a console you open from another machine's
# browser): both servers bind 0.0.0.0 unless the environment says
# otherwise — LAVA_HOST / LAVA_FDX_HOST still win, so
# `LAVA_HOST=127.0.0.1 ./run.sh` is the private, localhost-only run.
# Set HERE, before the port-free check and the launches read them.
export LAVA_HOST="${LAVA_HOST:-0.0.0.0}"
export LAVA_FDX_HOST="${LAVA_FDX_HOST:-0.0.0.0}"

#
# Setup is part of the run now: the core is stdlib-only and a checkout
# still runs as-is, but ./run.sh also performs the one-time setup
# itself — it creates .venv and installs what pyproject.toml declares
# (the [all] extras: PyYAML AND the Full-Duplex voice stack — pipecat,
# piper and friends are IN pyproject, so a fresh venv always ends up
# voice-capable) on first run, and again whenever pyproject.toml
# changes. LAVA_FDX=off installs the [yaml] extra only (no heavy voice
# packages for a console-only install). LAVA_SETUP=off skips the
# step (offline hosts, CI, a hand-built venv); a failed install is a
# warning, never a brick — the missing pieces still degrade honestly
# at boot.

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

# ---- run mode: read ONCE, before setup (the pip extra depends on it) -- #
# ./run.sh starts the console AND the voice server; ./run.sh fdx starts
# the voice server alone; LAVA_FDX=off leaves the console alone.
FDX_ONLY=0
FDX_WANT=1
if [ "${1:-}" = "fdx" ]; then
  FDX_ONLY=1
elif [ "${LAVA_FDX:-}" = "off" ] || [ "${LAVA_FDX:-}" = "0" ] ||
     [ "${LAVA_FDX:-}" = "no" ]; then
  FDX_WANT=0
fi
# the pip extra the setup installs: the voice stack rides [all] by
# default; a console-only install skips the heavy voice packages
FDX_EXTRA=all
if [ "$FDX_ONLY" = 0 ] && [ "$FDX_WANT" = 0 ]; then
  FDX_EXTRA=yaml
fi

# ---- setup: .venv + everything pyproject.toml declares ------------ #
# The stamp (.venv/.pyproject-installed-<extra>) makes this once-per-
# change: a fresh venv installs, an edited pyproject.toml re-installs,
# every other start skips the step and boots in seconds — and flipping
# LAVA_FDX between off and on reinstalls exactly once (the stamp names
# the extra). LAVA_SETUP=off opts out entirely.
STAMP=".venv/.pyproject-installed-$FDX_EXTRA"
if [ "${LAVA_SETUP:-}" != "off" ]; then
  # a BROKEN venv must be rebuilt, not trusted: moving/renaming this
  # checkout leaves every script's shebang pointing at the old path —
  # the venv passes the -x test but its python cannot run (this
  # checkout's own history). Recreated below, refilled by the stamps.
  if [ -x .venv/bin/python3 ] && \
     ! .venv/bin/python3 -c "import sys" 2>/dev/null; then
    echo "run.sh: .venv is broken (its python will not run) — rebuilding it"
    rm -rf .venv
  fi
  if [ ! -x .venv/bin/python3 ]; then
    echo "run.sh: no .venv — creating one (python3 -m venv .venv)"
    # a versioned python first: the bare `python3` varies by host (an
    # anaconda or a too-new release changes which wheels exist), and
    # the optional fdx stack rides this same venv
    PYCREATE=python3
    for cand in python3.12 python3.13 python3; do
      if command -v "$cand" >/dev/null 2>&1; then PYCREATE="$cand"; break; fi
    done
    echo "run.sh: using $PYCREATE for the venv"
    if ! "$PYCREATE" -m venv .venv; then
      echo "run.sh: WARNING: venv creation failed — using the system" \
           "python3 instead (Debian hosts: apt install python3-venv)" >&2
    fi
  fi
  if [ -x .venv/bin/python3 ] && { [ ! -f "$STAMP" ] ||
                                   [ pyproject.toml -nt "$STAMP" ]; }; then
    echo "run.sh: installing the pyproject.toml packages into .venv" \
         "(pip install -e '.[$FDX_EXTRA]')"
    if .venv/bin/pip install -e ".[$FDX_EXTRA]"; then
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

# ---- Full Duplex: the voice server rides along by default ------------- #
# FDX_ONLY / FDX_WANT were parsed before setup (the pip extra depends
# on them). The stack check is importlib-only (no side-effecting
# imports) — a missing optional install is a hint, and the console
# still runs.

# ---- ports: our own earlier instance restarts; anything else refuses --- #
port_free() {  # host port -> 0 when the port is bindable
  "$PY" - "$1" "$2" > /dev/null 2>&1 <<'PYEOF'
import socket, sys
s = socket.socket()
# SO_REUSEADDR is what the real server binds with: on macOS a just-killed
# listener's lingering connections keep a plain bind failing for seconds
# (the browser's open websocket outlives the process briefly) — the
# probe must ask the same question the server's bind would
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind((sys.argv[1], int(sys.argv[2])))
finally:
    s.close()
PYEOF
}

our_instance() {  # pid -> 0 when it is THIS checkout's lava process
  local pid="$1" cmd cwd
  [ -n "$pid" ] || return 1
  cmd=$(ps -p "$pid" -o command= 2>/dev/null) || return 1
  case "$cmd" in
    *"lava serve"*|*"lava fdx"*) ;;
    *) return 1 ;;
  esac
  # the cwd pins it to this checkout (run.sh cd's here; children inherit)
  cwd=$(lsof -a -p "$pid" -d cwd -Fn 2>/dev/null | grep '^n' | cut -c2-)
  [ "$cwd" = "$PWD" ]
}

wait_port_free() {  # host port — up to ~5s
  local i
  for i in 1 2 3 4 5 6 7 8 9 10; do
    if port_free "$1" "$2"; then return 0; fi
    sleep 0.5
  done
  return 1
}

stop_our_instance() {  # host port pid — clean stop (Ctrl-C semantics),
  local host="$1" port="$2" pid="$3" i   # then force: a graceful shutdown
  kill -INT "$pid" 2>/dev/null || true   # can wait on an open browser
  for i in 1 2 3 4 5 6 7 8 9 10; do      # websocket
    if port_free "$host" "$port"; then return 0; fi
    sleep 0.5
  done
  kill -9 "$pid" 2>/dev/null || true
  for i in 1 2 3 4 5 6 7 8 9 10; do
    if port_free "$host" "$port"; then return 0; fi
    sleep 0.5
  done
  return 1
}

WEB_HOST="${LAVA_HOST:-127.0.0.1}"
WEB_PORT="${LAVA_PORT:-8000}"
if [ "$FDX_ONLY" != 1 ]; then
  if ! port_free "$WEB_HOST" "$WEB_PORT"; then
    HOLDER=$(lsof -nP -iTCP:"$WEB_PORT" -sTCP:LISTEN 2>/dev/null |
             tail -1 | awk '{print $2}')
    if our_instance "$HOLDER"; then
      echo "run.sh: an earlier instance is serving on $WEB_PORT (pid $HOLDER) — restarting it"
      stop_our_instance "$WEB_HOST" "$WEB_PORT" "$HOLDER" || {
        echo "run.sh: pid $HOLDER would not release $WEB_PORT — stop it and re-run" >&2
        exit 1
      }
    else
      echo "run.sh: port $WEB_PORT is held by another program (pid ${HOLDER:-?}, not this app)." >&2
      echo "        stop it, or choose another port: LAVA_PORT=8080 ./run.sh" >&2
      exit 1
    fi
  fi
fi

if [ "$FDX_ONLY" = 1 ] || [ "$FDX_WANT" = 1 ]; then
  if ! "$PY" -c 'import importlib.util as u; raise SystemExit(0 if (u.find_spec("pipecat") and u.find_spec("piper")) else 1)' 2>/dev/null; then
    echo "run.sh: the Full Duplex stack is not installed (pipecat/piper missing)." >&2
    echo "        the optional install: pip install 'pipecat-ai[google,groq,piper]' piper-tts — see FDX-README.md" >&2
    if [ "$FDX_ONLY" = 1 ]; then
      exit 1
    fi
    FDX_WANT=0
  fi
fi

# the voice server: OUR earlier one restarts (fresh code), a foreign one
# is reused (it answers the same wire protocol), and an explicit
# `run.sh fdx` on a foreign server has nothing to do. A second server of
# ours would bind-fail yet keep looping (lava fdx never exits on a busy
# port), so this check MUST run before the exec below
FDX_HOST="${LAVA_FDX_HOST:-127.0.0.1}"
FDX_PORT="${LAVA_FDX_PORT:-8755}"
if [ "$FDX_ONLY" = 1 ] || [ "$FDX_WANT" = 1 ]; then
  if ! port_free "$FDX_HOST" "$FDX_PORT"; then
    HOLDER=$(lsof -nP -iTCP:"$FDX_PORT" -sTCP:LISTEN 2>/dev/null |
             tail -1 | awk '{print $2}')
    if our_instance "$HOLDER"; then
      echo "run.sh: an earlier voice server is on $FDX_PORT (pid $HOLDER) — restarting it"
      stop_our_instance "$FDX_HOST" "$FDX_PORT" "$HOLDER" || {
        echo "run.sh: pid $HOLDER would not release $FDX_PORT — stop it and re-run" >&2
        exit 1
      }
    elif [ "$FDX_ONLY" = 1 ]; then
      echo "run.sh: a voice server already answers on $FDX_PORT (pid ${HOLDER:-?}) — nothing to do."
      exit 0
    else
      echo "run.sh: a voice server already answers on $FDX_PORT (pid ${HOLDER:-?}) — reusing it." >&2
      FDX_WANT=0
    fi
  fi
fi

if [ "$FDX_ONLY" = 1 ]; then
  # the voice server alone: python replaces this shell, so signals
  # (Ctrl-C) land on the server directly
  exec "$PY" -m lava fdx
fi

# ---- THE one run: console in the foreground, voice server beside it --- #
# Both are children of this script (no exec anymore — two processes).
# Ctrl-C INTs the whole foreground group, so the children die with the
# shell; a TERM to this script alone is forwarded here. The console is
# THE app: when it exits for any reason, the voice server goes with it.
"$PY" -m lava serve --web \
  --host "${LAVA_HOST:-127.0.0.1}" \
  --port "${LAVA_PORT:-8000}" \
  --data "${LAVA_DATA:-data}" &
WEB_PID=$!

FDX_PID=""
if [ "$FDX_WANT" = 1 ]; then
  "$PY" -m lava fdx &
  FDX_PID=$!
  echo "run.sh: full duplex voice server starting beside the console (config/fdx.yaml)"
fi

shutdown() {
  trap - INT TERM
  if [ -n "$FDX_PID" ]; then
    kill "$FDX_PID" 2>/dev/null || true
  fi
  kill "$WEB_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  exit 0
}
trap shutdown INT TERM

STATUS=0
wait "$WEB_PID" || STATUS=$?
# the console ended (crash, bind failure, or its own shutdown): take the
# voice server down with it — one run, not two loose processes
if [ -n "$FDX_PID" ]; then
  kill "$FDX_PID" 2>/dev/null || true
fi
wait 2>/dev/null || true
exit "$STATUS"
