# lava

A tool-using personal assistant with a web console — **stdlib-only core**.

lava is a personal assistant you run yourself: you type (or speak) a
question in a browser, and an agent gets real work done — it searches your
uploaded documents, reads PDFs, runs bash, searches the web, calls GitHub,
talks to MCP servers — and answers with citations and a live tool trace you
can watch. The core — the PDF reader, the search index (BM25 + hashed
embeddings), the web server, the WebSocket, the OAuth flow, the MCP client
and the agentic loop — is all hand-rolled on the Python standard library.
`dependencies` stays empty; every third-party import in the codebase is
optional, lazy, and degrades honestly when absent.

That is the $0/offline story: a checkout runs from source untouched
(`PYTHONPATH=src`), on a bare Python 3.10+, with no install step required.

## Quick start

```bash
./run.sh                 # console on 127.0.0.1:8000 + voice server
LAVA_FDX=off ./run.sh    # the console alone (skips the heavy voice stack)
./run.sh fdx             # the voice server alone (foreground)
```

`run.sh` performs the one-time setup itself: it creates `.venv`, installs
what `pyproject.toml` declares (the `[all]` extras) on first run, and again
whenever `pyproject.toml` changes (`LAVA_SETUP=off` skips that; a failed
install is a warning, never a brick — the stdlib core still boots, degraded).
It boots everything ONCE, in the foreground, until Ctrl-C — no daemonizing,
no supervision. An earlier instance of *this* checkout is restarted cleanly;
a port held by another program is refused with a hint (`LAVA_PORT=8080 ./run.sh`).

Open the printed URL and type. The first run needs no credentials at all:
without API keys the deterministic rule planner answers from your documents.

The manual equivalents, for the record:

```bash
pip install -e '.[all]'      # or: pip install lava
lava serve --web             # the console
lava fdx                     # the voice server (config/fdx.yaml)
```

## Credentials (all optional)

Secrets live in `.env` next to `run.sh` (or the real environment) — never on
the command line, never in git. Resolution order, highest first: environment
> `.env` > `config/settings.yaml`.

| Key | What it unlocks | Without it |
| --- | --- | --- |
| `GEMINI_API_KEY` | the LLM planner / agentic loop | the deterministic rule planner answers |
| `TAVILY_API_KEY` | web search | falls back to DuckDuckGo |
| `GITHUB_TOKEN` | `github_repo` | the tool reports it unconfigured |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | Sign-In (proper OAuth 2.0 + PKCE, ID tokens actually verified) | the endpoints answer 503 with setup instructions — never a fake session |
| `GROQ_API_KEY` | the voice server's Whisper STT | the mic button degrades, the console runs |

## Two brains, one toolkit

Every turn is triaged the same way whichever brain runs:

* **The agentic loop** (`lava.agentic`, when a Gemini key is configured) —
  understand → plan → select tools → execute → observe → evaluate → continue
  or respond. One LLM decision at a time; each decision is one JSON object
  (`{"thought", "tool", "args"}` to act, `{"answer"}` to respond), validated
  against the tool registry before it can run — a hallucinated tool becomes
  an observation the loop adapts to, never a crash. Independent calls of one
  decision run concurrently; a call that needs another's result is issued
  after the observation it reads. A search that comes back empty redirects
  the loop, a bash error gets fixed, and "verify it worked" is a real step.
* **The deterministic planner** (`lava.agent.plan_tools`) — the $0/offline
  path: the same tools through the same registry and the same trace, planned
  by rules instead. Answers are composed extractively — every sentence in a
  corpus answer is a sentence from a hit; nothing is invented, and a fetch
  that failed is named, its claim labeled unverified.

The loop degrades honestly at every seam: gateway down mid-loop or steps
exhausted → the extractive composer builds the answer from the trace that
DID run. The context window is engineered, not endured — oversized tool
results are stored behind `result_read` paging, past 95% of the working-set
budget the loop folds its oldest observations into store-backed one-liners.

## The toolkit

Six groups, twenty-one tools, one registry — every call wrapped in an
envelope that stores oversized results by id instead of flooding the context
window:

| Group | Tools |
| --- | --- |
| file | `read_file`, `write_file`, `edit_file`, `grep`, `search_document`, `send_file`, `view_image` |
| shell | `bash`, `serve` |
| web | `search`, `fetch_content` |
| documents | `local_search`, `index_documents` |
| github | `github_repo` |
| memory | `context_status`, `note_write`, `note_read`, `result_read`, `result_grep` |

Plus the open end: **MCP** — every stdio MCP server configured in
`settings.yaml` (`mcp.servers`) contributes its tools as first-class
`mcp_<server>_<tool>` entries, plus generic `mcp_list` / `mcp_call`.
Optional by design: no entries, no MCP tools.

## Retrieval

* **Chat-scoped corpora** — every conversation owns an isolated corpus,
  index and inbox under `data/chats/<chat_id>/`; deleting the chat deletes
  the whole footprint. Uploads (a zip explodes into its readable members) are
  indexed on ingest: PDF, DOCX, PPTX, EPUB, HTML.
* **BM25 + dense, fused** — the dense side is deterministic hashed embeddings
  (tokens and character bigrams into a fixed 512-dim vector, cosine-scored);
  hybrid fusion is reciprocal-rank fusion. Not a transformer, and it does not
  pretend to be — it runs offline on a Pi with zero dependencies.
* **A tolerant, hand-rolled PDF reader** — text positions, tables, images
  (JPEG passthrough, flate re-wrapped as PNG), `/ToUnicode` CMaps. A broken
  page contributes a placeholder chunk, never an exception.
* **Retrieval discipline** — questions parse into four typed slots (entity,
  predicate, constraints, contract); a comparison runs parallel queries for
  both sides; question words anchor to the corpus's own vocabulary.

## The web console

The browser is the app: static UI + one WebSocket + a few small JSON
endpoints, on the stdlib only (a hand-rolled RFC 6455 subset replaces a
framework dependency that would have to be pinned, installed and audited on
demo day). What you get:

* live **tool trace** chips and the loop's thoughts as a status line;
* the **Sources panel**, whose truth is the corpus manager's manifest;
* **Stop**, which cuts a long bash run, not just the next tool call;
* rich-text answers rendered by a generic engine whose rules are **data**
  (`config/markup.yaml`) — add a rule, reload, no code change;
* KaTeX self-hosted from `static/vendor/` — never a CDN, the offline story
  holds;
* answers read aloud by the browser's own `speechSynthesis`;
* optional Google Sign-In — PKCE (S256), RS256 ID tokens verified against
  Google's JWKS, no unverified fallback.

## Full-duplex voice

The mic button, wired end to end: a Pipecat pipeline — Groq Whisper STT,
Silero VAD, local Smart Turn v3 endpointing, RNNoise mic conditioning and a
local Piper voice — behind one WebSocket. `./run.sh` starts it beside the
console as ONE run; a missing voice install is a warning + a hint, and the
console runs alone. Models, ports and thresholds are config, not code
(`config/fdx.yaml`). The full story — the eight production pitfalls and the
code that answers each — is **[FDX-README.md](FDX-README.md)**.

## Configuration is data, not code

What runs lives in YAML; the Python never hardcodes a model, a port or a
prompt. Environment variables override each file 1:1
(`LAVA_LLM_MODELS`, `LAVA_FDX_STT_MODEL`, `LAVA_MCP_SERVERS`, ...).

| File | What it holds |
| --- | --- |
| `config/settings.yaml` | the stack: the Gemini model chain, search engines, triage markers, MCP servers |
| `config/prompts.yaml` | every prompt the app sends — edit the tone here, not the code |
| `config/markup.yaml` | the chat's rich-text rules (regex → styled tag, precedence by order) |
| `config/fdx.yaml` | the voice pipeline: models, rates, thresholds, ports |

Swap a model by editing the file — the code never reads a model name that
isn't in the config, and the tests prove it (they load a *different* yaml and
assert the stack follows the file). The YAML reader degrades honestly too:
PyYAML when the host has it, else the built-in block-scalar reader covers the
subset these files use.

## Layout

```
config/        settings, prompts, markup, fdx — the stack as values
data/          lava's state: corpora, indexes, uploads, notes, history
models/        local voice files (piper), Silero VAD
src/lava/      the core: agent.py, agentic.py, llm.py, corpus.py, decompose.py
  tools/       the 21-tool registry (files, shell, web, indexer, github, memory, mcp)
  web/         the stdlib server, auth (Google OAuth+PKCE), static UI
  fdx/         the Full-Duplex voice server (Pipecat)
  answer/      citations, formulas, speech
tests/         the suite (unittest) + fakes (a fake Gemini, a fake MCP server)
```

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover tests -v
```

The suite fakes the endpoints, not the agent: `tests/fake_gemini.py` plays
the Gemini API, `tests/fake_mcp_server.py` a stdio MCP server, and the
integration tests rebuild exactly the wiring `lava serve` runs.

## Design notes

* **Honest degradation, everywhere.** A missing key, package, voice file or
  credential is a warning + a hint — the missing pieces announce themselves,
  the assistant still boots, and answers concede what they could not verify.
* **Provenance is vocabulary.** A web answer labels its claims: corroborated
  (a second source's own sentence, quoted and cited), single-source,
  secondary, stale — and dated disagreements are said, never averaged.
* **Truth lives in one place.** The author and version come from
  `pyproject.toml` via `lava.about`, never a second written copy; prompts,
  markup rules and model names live in the YAML, never in Python.
