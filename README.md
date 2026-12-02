# lava-agentic

A voice-first, tool-using document agent with a web console — a self-hosted
personal assistant that reads your sources, plans with an LLM, runs real
tools, and answers with citations. The core is **standard-library only**;
voice and YAML support are optional extras that degrade honestly when absent.

Ask it a question about a folder of PDFs, DOCX files, spreadsheets or EPUBs,
and it retrieves the relevant passages, works through tool calls step by step,
and composes an answer that points back to the file and page it came from.
Talk to it instead, and the same conversation runs through a full-duplex voice
loop — Silero VAD, cloud ASR, and local Piper speech.

## Highlights

- **A genuine agentic loop.** Understand → plan → select tools → execute →
  observe → evaluate → respond. The model reads each tool result before
  deciding the next step, can fire up to three independent calls concurrently,
  and self-corrects when a call fails or comes back empty.
- **Answers from your documents, with citations.** Ingestion builds a
  per-chat hybrid index (BM25 + deterministic hashed embeddings, fused with
  reciprocal-rank fusion). Answers cite the file and page/section they used.
- **Chat-scoped corpora.** Every conversation gets its own `corpus/`,
  `index/` and `inbox/`; deleting a chat removes its files, index, notes and
  history together.
- **A web console with no framework.** One static page, one WebSocket, and a
  small stdlib HTTP server. Upload a zip or individual documents, watch the
  live tool trace, inspect sources, and interrupt a running turn.
- **Full-duplex voice.** The browser streams 16 kHz PCM over the WebSocket;
  the server runs VAD/endpointing, streams cloud transcripts back, and
  synthesizes replies with Piper. Barge-in interrupts both the speech and the
  thinking. A host voice loop can drive the same conversation from a mic and
  speaker.
- **19 built-in tools plus MCP.** Files, shell, web, document retrieval,
  GitHub and working memory — and any stdio MCP server you configure joins
  the catalog as first-class tools.
- **Zero required dependencies.** The agent, retrieval, PDF reader, web
  server, WebSocket and MCP client are hand-rolled on the standard library.
  `pip install` is optional; the checkout runs as-is.
- **Honest degradation.** No API key → deterministic rule planner. No Piper →
  text-only replies. No VAD → no voice, but the console carries on. Every
  missing piece is a named line at boot, never a surprise crash.

## How it works

```
                       ┌─────────────────────────────┐
  browser / mic ─────► │  web console  ·  voice loop │
                       └──────────────┬──────────────┘
                                      │
                              ┌───────▼────────┐
                              │     Agent      │
                              │ agentic loop / │
                              │  rule planner  │
                              └───────┬────────┘
                                      │ validated tool calls
                       ┌──────────────▼──────────────┐
                       │        Tool registry        │
                       │ files · shell · web · docs  │
                       │ github · memory · MCP       │
                       └───────┬─────────────┬───────┘
                               │             │
                    ┌──────────▼───┐   ┌─────▼──────────┐
                    │ chat corpus  │   │ web / shell /  │
                    │ BM25 + dense │   │ GitHub / MCP   │
                    │ hybrid index │   └────────────────┘
                    └──────────────┘
```

A turn is either driven by an LLM (the agentic loop in
`src/lava/agentic.py`) or by the deterministic planner in
`src/lava/agent.py` when no Gemini key is configured. The LLM gateway tries a
configurable model chain in order and falls back to the rule planner if every
model is down; if the chain dies mid-turn, an extractive composer answers from
the tool trace that did run. A turn that can neither finish nor fail is cut by
step and wall-clock guardrails.

Long tool results are stored whole and paged back with `result_read` /
`result_grep` instead of being dumped into context. Working notes live in
`note_write` / `note_read`, and `context_status` reports how full the turn's
budget is.

## Quick start

Requires **Python 3.10+** and a Unix-like shell.

```bash
git clone https://github.com/charrienacor/lava-agentic.git
cd lava-agentic
./run.sh
```

`run.sh` boots the appliance once in the foreground:

1. creates `.venv` if needed,
2. installs `.[all]` from `pyproject.toml` on first run (or when
   `pyproject.toml` changes),
3. starts the web console at **http://127.0.0.1:8000**.

The first run needs network access for the optional extras. On an offline
host, set `LAVA_SETUP=off` — the stdlib core still runs, and any missing
extras are reported at boot.

Add documents with the **+** button (a `.zip` corpus or individual files),
then ask. The deterministic planner works with no credentials at all; add a
Gemini key for the full agentic loop.

### Configuration

Secrets belong in `.env` next to `run.sh` (it is gitignored), or in the real
environment. Everything else lives in `config/settings.yaml`. Resolution order
is **environment → `.env` → `settings.yaml`**.

| Variable | What it enables | Without it |
| --- | --- | --- |
| `GEMINI_API_KEY` | LLM planner and agentic loop; Gemini ASR fallback | Deterministic rule planner |
| `GROQ_API_KEY` | Cloud ASR — Groq Whisper `large-v3-turbo` | Gemini ASR fallback, else text only |
| `TAVILY_API_KEY` | Tavily web search | DuckDuckGo fallback |
| `GITHUB_TOKEN` | `github_repo` tool | GitHub calls report they are unauthenticated |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | Google Sign-In for the console | Console stays open to whoever can reach it |

A minimal `.env`:

```dotenv
GEMINI_API_KEY=...
GROQ_API_KEY=...
TAVILY_API_KEY=...
GITHUB_TOKEN=...
```

Useful runtime settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LAVA_HOST` / `LAVA_PORT` | `127.0.0.1` / `8000` | Web console bind address (via `run.sh`) |
| `LAVA_DATA` | `data` | Data root: corpora, indexes, uploads, notes, history |
| `LAVA_MODELS_DIR` | `models` | Local VAD/TTS model tree |
| `PIPER_DIR` / `PIPER_BIN` | `models/piper` / auto | Piper voice directory and binary |
| `LAVA_VAD_ONNX` | `models/silero_vad.onnx` | Silero VAD model file |
| `LAVA_LLM_MODELS` | from `settings.yaml` | Comma-separated LLM fallback chain |
| `LAVA_MCP_SERVERS` | from `settings.yaml` | `name=command; other=command` stdio MCP servers |
| `LAVA_SETUP` | on | Set to `off` to skip the venv/install step |
| `LAVA_DOTENV` | `.env` | Point at another env file, or `off` to disable |

`config/settings.yaml` is the single place for the model chain, temperature,
search endpoints, ASR provider, Piper voice and MCP servers. The shipped file
is commented and intended to be edited directly.

## Adding sources

Uploads land in the current chat's inbox, then `ingest` extracts and indexes
them. Supported formats:

- PDF (dependency-free reader with tables, images and equation handling)
- DOCX, XLSX/XLSM, PPTX, EPUB
- HTML, Markdown, plain text, CSV/TSV, logs
- source code and config files (`.py`, `.js`, `.css`, `.json`, `.yaml`,
  `.toml`, …)
- images (indexed as placeholders; use `view_image` to have the vision model
  look at one)

A `.zip` is exploded into its readable members. Unreadable members stay
visible as placeholders instead of disappearing silently.

## Voice setup (optional)

ASR is **cloud-only** — nothing downloads and no speech model loads locally.
VAD and TTS are local. Put the models here:

```
models/
├── silero_vad.onnx
└── piper/
    └── en_US-hfc_female-medium.onnx
        en_US-hfc_female-medium.onnx.json
```

- **Silero VAD** — the ONNX build, loaded through `onnxruntime` (or a
  `torch.hub` build when available).
- **Piper** — a voice `.onnx` / `.onnx.json` pair, plus the `piper` binary
  (`PIPER_BIN`, a copy under `models/piper/`, or the `piper-tts` console
  script installed into `.venv`).
- **ASR** — `GROQ_API_KEY` first, `GEMINI_API_KEY` as fallback. Pin one with
  `LAVA_ASR_PROVIDER=groq|gemini`.

`models/` is gitignored. With the models present, `./run.sh` starts the host
voice loop on the main thread and the web console in the background — one
conversation, two remotes. Use `--no-voice` to keep it web-only. A host with
no audio stack still serves the browser duplex (Web Speech) and text chat.

## CLI

```bash
# The one-shot appliance (setup + serve)
./run.sh

# Direct invocation
python -m lava serve --web \
  --host 127.0.0.1 --port 8000 --data data

# Optional install: a `lava` console command
pip install -e '.[all]'
lava serve --web
```

`python -m lava` without `serve --web` prints help. `-v` enables verbose
logging.

## Tools

The registry exposes 19 built-ins in six groups, plus configured MCP servers.

| Group | Tools | What they do |
| --- | --- | --- |
| **files** | `read_file`, `write_file`, `edit_file`, `grep`, `search_document`, `send_file`, `view_image` | Read and extract text/tables, edit files, regex search, ship files to the browser, analyze images with the vision model |
| **shell** | `bash`, `serve` | Run commands in the workspace with a denylist and process registry, expose local services |
| **web** | `search`, `fetch_content` | Tavily (or DuckDuckGo) search; fetch a page's text, links, images and video URLs |
| **documents** | `index_documents`, `local_search` | Ingest/reindex a corpus; hybrid BM25 + dense retrieval with citations |
| **github** | `github_repo` | Create, get, list, fork and delete repositories via the GitHub API |
| **memory** | `context_status`, `note_write`, `note_read`, `result_read`, `result_grep` | Track context budget, keep working notes, page oversized results back in |

File paths resolve inside the workspace sandbox. `bash` refuses a denylist of
destructive commands, but it is still a real shell — run this appliance only
for people you trust.

### MCP servers

Any stdio MCP server can extend the toolkit:

```yaml
mcp:
  servers:
    weather: uvx mcp-server-fetch
    notes: python tools/my_mcp_server.py
```

At boot the server is spawned once, its tools are discovered and registered as
`mcp_<server>_<tool>`, and generic `mcp_list` / `mcp_call` cover the rest.

## Project layout

```
config/               settings.yaml + prompts.yaml (the stack as values)
src/lava/
  agent.py            deterministic planner, turn loop, answer composition
  agentic.py          LLM-driven agentic loop (batch calls, guardrails)
  llm.py              Gemini gateway with a fallback model chain
  corpus.py           chat-scoped corpora: ingest, delete, flush, sources
  decompose.py        question decomposition and retrieval discipline
  history.py          conversation history
  voice.py            Silero VAD, cloud ASR, Piper TTS, host voice loop
  tools/              registry, result store, 19 tools, MCP client
  web/                stdlib HTTP + WebSocket console, duplex session, auth
  answer/             citations and formula helpers
  about.py            author/metadata read from pyproject.toml
tests/                unit, integration and real HTTP/WebSocket end-to-end tests
run.sh                one run: setup, defaults, exec the server
```

The web server is a hand-written RFC 6455 subset — static files, one
WebSocket, and JSON endpoints for upload/sources/health. Static assets are
first-party or vendored locally (KaTeX, fonts); nothing loads from a CDN, so
the offline story holds.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[all]'
.venv/bin/pip install pytest

PYTHONPATH=src .venv/bin/python -m pytest -q
```

The suite drives the real registry, corpus, index, web server and WebSocket.
External services are replaced by local fakes that speak the same wire
formats (Gemini, Groq, Tavily), and MCP is exercised against a real stdio
JSON-RPC subprocess. A few end-to-end voice tests assume a host with no local
audio stack; on a machine with VAD/TTS models installed, expect those
assumptions to differ.

## Design notes

- **The core is deliberately boring.** Retrieval is BM25 plus 512-dimensional
  hashed embeddings, not a vector database. The PDF reader, the web server and
  the MCP client are hand-rolled. This keeps the appliance installable on a
  Raspberry Pi with no build step and no service to babysit.
- **Indexes publish atomically.** `manifest.json` is written last, so a query
  arriving mid-reindex sees the previous complete snapshot rather than a
  half-written index.
- **One conversation, many surfaces.** The host voice loop, the browser
  duplex session and the text console all publish to the same event bus, so
  the transcript stays one transcript regardless of how you asked.
- **Bind to localhost by default.** `run.sh` uses `127.0.0.1`; pass
  `LAVA_HOST=0.0.0.0` (or `--host`) only on a network you trust. The console
  has no built-in user accounts unless you configure Google Sign-In.

## Author

Charrie Anne Nacor — [@charrienacor](https://github.com/charrienacor)
