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

## Highlights

* **$0 and offline by default.** A checkout runs from source untouched
  (`PYTHONPATH=src`) on a bare Python 3.10+, no install step. Without a
  single API key, the deterministic rule planner answers from your
  documents — the first run needs no credentials at all.
* **Two brains, one toolkit.** A Gemini-driven agentic loop when a key is
  configured; a rule-based extractive planner when it is not. Same tools,
  same registry, same trace.
* **Honest degradation, everywhere.** A missing key, package, voice file or
  credential is a warning + a hint, never a brick. Answers concede what
  they could not verify.
* **Provenance is vocabulary.** Web answers label their claims —
  corroborated, single-source, secondary, stale — and dated disagreements
  are said, never averaged.
* **21 tools + MCP, one registry.** Files, shell, web, documents, GitHub
  and memory — plus any stdio MCP server you configure, registered as
  first-class tools.
* **Full-duplex voice.** The mic button wired end to end: Groq Whisper STT,
  Silero VAD, local Smart Turn v3 endpointing, RNNoise conditioning and a
  local Piper voice, behind one WebSocket.
* **Configuration is data, not code.** No model, port or prompt is
  hardcoded — swap any of them by editing YAML.

## How it works

```
   ┌──────────────────────────────────────────────────────────────────┐
   │                           the browser                            │
   │            chatbox · Sources panel · live tool trace             │
   └─────────────────────────────────┬────────────────────────────────┘
                                     │ one WebSocket (hand-rolled RFC 6455):
                                     │ your question goes down; the answer,
                                     │ citations and trace chips come back up
                                     ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │                      the stdlib web server                       │
   │               triage — which brain takes the turn?               │
   └──────────────┬────────────────────────────────────┬──────────────┘
                  │ GEMINI_API_KEY set                 │ no key — the $0/offline path
                  ▼                                    ▼
   ┌──────────────────────────────┐    ┌──────────────────────────────┐
   │       the agentic loop       │    │  the deterministic planner   │
   │                              │    │                              │
   │ understand → plan → act →    │    │ rules pick the same tools;   │
   │ observe → evaluate → respond │    │ answers are composed         │
   │ — one JSON decision at a     │    │ extractively from the hits   │
   │ time, validated against the  │    │ — nothing invented, and a    │
   │ registry; independent calls  │    │ fetch that failed is named,  │
   │ of one decision run in       │    │ its claim labeled unverified │
   │ parallel                     │    │                              │
   └──────────────┬───────────────┘    └───────────────┬──────────────┘
                  │    the same registry and trace     │
                  ▼                                    ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │                the tool registry — 21 tools + MCP                │
   │      file · shell · web · documents · github · memory · mcp      │
   └─────────────────────────────────┬────────────────────────────────┘
                                     │ every result returns in an envelope — oversized
                                     │ bodies are stored by id, paged back with result_read;
                                     │ the context window is engineered, not endured
                                     ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │        the answer — composed from the trace that DID run:        │
   │        corroborated · single-source · secondary · stale,         │
   │               every claim cited, nothing invented                │
   └──────────────────────────────────────────────────────────────────┘
```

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
results are stored behind `result_read` paging, and past 95% of the
working-set budget the loop folds its oldest observations into store-backed
one-liners.

**Retrieval** is hybrid and local: BM25 fused with deterministic hashed
embeddings (tokens and character bigrams into a fixed 512-dim vector,
cosine-scored) by reciprocal-rank fusion. Not a transformer, and it does
not pretend to be — it runs offline on a Pi with zero dependencies.
Questions parse into four typed slots (entity, predicate, constraints,
contract); a comparison runs parallel queries for both sides; question
words anchor to the corpus's own vocabulary. A tolerant, hand-rolled PDF
reader handles text positions, tables, images and `/ToUnicode` CMaps — a
broken page contributes a placeholder chunk, never an exception.

**The browser is the app**: static UI + one WebSocket + a few small JSON
endpoints, on the stdlib only (a hand-rolled RFC 6455 subset replaces a
framework dependency). You get live **tool trace** chips and the loop's
thoughts as a status line, a **Sources panel** whose truth is the corpus
manager's manifest, a **Stop** button that cuts a long bash run (not just
the next tool call), rich-text answers rendered by a generic engine whose
rules are data (`config/markup.yaml`), KaTeX self-hosted from
`static/vendor/`, answers read aloud by the browser's own
`speechSynthesis`, and optional Google Sign-In — PKCE (S256), RS256 ID
tokens verified against Google's JWKS, no unverified fallback.

## Quick start

```bash
./run.sh                 # console on 127.0.0.1:8000 + voice server
LAVA_FDX=off ./run.sh    # the console alone (skips the heavy voice stack)
./run.sh fdx             # the voice server alone (foreground)
```

`run.sh` performs the one-time setup itself: it creates `.venv`, installs
what `pyproject.toml` declares (the `[all]` extras) on first run, and again
whenever `pyproject.toml` changes (`LAVA_SETUP=off` skips that; a failed
install is a warning, never a brick — the stdlib core still boots,
degraded). It boots everything ONCE, in the foreground, until Ctrl-C — no
daemonizing, no supervision. An earlier instance of *this* checkout is
restarted cleanly; a port held by another program is refused with a hint
(`LAVA_PORT=8080 ./run.sh`).

Open the printed URL and type.

The manual equivalents, for the record:

```bash
pip install -e '.[all]'      # or: pip install lava
lava serve --web             # the console
lava fdx                     # the voice server (config/fdx.yaml)
```

### Credentials (all optional)

Secrets live in `.env` next to `run.sh` (or the real environment) — never
on the command line, never in git. Resolution order, highest first:
environment > `.env` > `config/settings.yaml`.

| Key | What it unlocks | Without it |
| --- | --- | --- |
| `GEMINI_API_KEY` | the LLM planner / agentic loop | the deterministic rule planner answers |
| `TAVILY_API_KEY` | web search | falls back to DuckDuckGo |
| `GITHUB_TOKEN` | `github_repo` | the tool reports it unconfigured |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | Sign-In (proper OAuth 2.0 + PKCE, ID tokens actually verified) | the endpoints answer 503 with setup instructions — never a fake session |
| `GROQ_API_KEY` | the voice server's Whisper STT | the mic button degrades, the console runs |

## Configuration

What runs lives in YAML; the Python never hardcodes a model, a port or a
prompt. Environment variables override each file 1:1 (`LAVA_LLM_MODELS`,
`LAVA_FDX_STT_MODEL`, `LAVA_MCP_SERVERS`, ...).

| File | What it holds |
| --- | --- |
| `config/settings.yaml` | the stack: the Gemini model chain, search engines, triage markers, MCP servers |
| `config/prompts.yaml` | every prompt the app sends — edit the tone here, not the code |
| `config/markup.yaml` | the chat's rich-text rules (regex → styled tag, precedence by order) |
| `config/fdx.yaml` | the voice pipeline: models, rates, thresholds, ports |

Swap a model by editing the file — the code never reads a model name that
isn't in the config, and the tests prove it (they load a *different* yaml
and assert the stack follows the file). The YAML reader degrades honestly
too: PyYAML when the host has it, else the built-in block-scalar reader
covers the subset these files use.

## Adding sources

Every conversation owns an **isolated corpus** — index and inbox under
`data/chats/<chat_id>/`; deleting the chat deletes the whole footprint.
Upload through the **Sources panel** in the console (`POST /upload`):

* a **zip** explodes into its readable members — each is indexed under its
  real name, never a renamed `.zip` wrapper;
* everything else is indexed on ingest: **PDF, DOCX, XLSX, PPTX, EPUB,
  HTML**, plain text (`.txt`, `.md`, `.csv`, code, logs, subtitles) and
  images (`.png`, `.jpg`, `.gif`, ...);
* best-effort by design — a corrupt file lands as a placeholder chunk with
  the reason, never an exception, and never a silent drop.

Citations carry the anchor ("prices.pdf p.3", "budget.xlsx sheet 2"), which
is what the Sources panel and the answer citations render.

## Full duplex

The mic button, wired end to end: a Pipecat pipeline — Groq Whisper STT,
Silero VAD, local Smart Turn v3 endpointing, RNNoise mic conditioning and a
local Piper voice — behind one WebSocket. `./run.sh` starts it beside the
console as ONE run; a missing voice install is a warning + a hint, and the
console runs alone. Models, ports and thresholds are config, not code
(`config/fdx.yaml`). The full story — the eight production pitfalls and the
code that answers each — is **[FDX-README.md](FDX-README.md)**.

## Tools

Eight groups, twenty-seven tools, one registry — every call wrapped in an
envelope that stores oversized results by id instead of flooding the
context window:

| Group | Tools |
| --- | --- |
| file | `read_file`, `write_file`, `edit_file`, `grep`, `search_document`, `send_file`, `view_image` |
| shell | `bash`, `serve` |
| web | `search`, `fetch_content` |
| documents | `local_search`, `index_documents` |
| github | `github_repo` |
| sheets | `sheet_info`, `sheet_read`, `sheet_csv` |
| office | `write_xlsx`, `write_docx`, `write_pptx` |
| memory | `context_status`, `note_write`, `note_read`, `result_read`, `result_grep` |

**Spreadsheets are DATA, not text.** A workbook generated programmatically
ships its formulas without cached results — the derived columns a question
needs (`=K2+L2`, every Dashboard KPI) read as blanks under a naive
`<v>`-only parser. The `sheets` group is a small Excel semantics engine —
values, formulas, cross-sheet and whole-column references, the function
set real workbooks use, short-circuit `IF`/`IFERROR`, Excel's
comparison rules (a text date is never `< TODAY()`, so a planted defect
survives faithfully instead of being silently "fixed") — that recomputes
what the generator left unevaluated and says so when it cannot.
`sheet_csv` exports a whole sheet with formulas evaluated for bash/python
to aggregate, join and compute over. Parsing + evaluation runs once per
workbook (path, mtime, size — and day: `TODAY()`-dependent cells must not
be served stale), then lives in an in-process cache shared by tools and
the indexer, mirrored to a best-effort disk pickle outside any corpus dir
(`LAVA_SHEETS_CACHE` overrides; any failure — unwritable dir, corrupt
pickle, engine version drift — silently falls back to re-evaluation).

**Deliverables are FILES.** `write_xlsx` / `write_docx` / `write_pptx`
produce real Office packages hand-rolled from the standard library — a
scorecard an evaluator opens in Excel (typed cells, percent and peso
currency formats, highlighted rows, frozen headers), a briefing in Word
(headings, bullets, tables, `**bold**` runs), a deck in PowerPoint
(title + bullet slides) — no dependencies, valid OOXML by construction.

And a report-shaped ask — a summary, an analysis — ends in a file,
whichever brain runs. The agentic loop carries it as a prompt contract
(`config/prompts.yaml`, "DELIVERABLES ARE FILES": pick the format that
fits the content — XLSX for numbers, calculations and tables,
markdown for written reports, the file named in the answer, offered
with `send_file`). The rules path writes the finished answer to the
file after composing it, through the same registry and trace: prose
findings → a markdown report (the ask as its heading, the sources
numbered to match the citations); computed numbers → a real workbook of
the analyzer's stats; a sheet-named ask → a findings workbook, a row
per finding with its citation. The download card lands in the console
and the answer names where the work landed — honest degradation when
there is no browser to offer to (the file stays on disk, the answer
says so) and no file when nothing materialized to report on.

MCP servers add more — see the next section.

## MCP servers

**Model Context Protocol, stdio transport** (`lava/tools/mcp.py`): every
server configured in `config/settings.yaml` under `mcp.servers` is spawned
once at boot, its tools discovered and registered into the agent's catalog
as first-class entries named `mcp_<server>_<tool>`, plus generic
`mcp_list` / `mcp_call` for everything else.

```yaml
mcp:
  servers:                # name: command line (a stdio MCP server)
    weather: uvx mcp-server-fetch
    notes-server: python tools/my_mcp_server.py
```

`LAVA_MCP_SERVERS="name=command; other=command"` overrides from the
environment. Optional by design: no entries, no MCP tools.

## Project layout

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

Run the suite with:

```bash
PYTHONPATH=src python3 -m unittest discover tests -v
```

The suite fakes the endpoints, not the agent: `tests/fake_gemini.py` plays
the Gemini API, `tests/fake_mcp_server.py` a stdio MCP server, and the
integration tests rebuild exactly the wiring `lava serve` runs.

## Design notes

* **Honest degradation, everywhere.** A missing key, package, voice file or
  credential is a warning + a hint — the missing pieces announce
  themselves, the assistant still boots, and answers concede what they
  could not verify.
* **Provenance is vocabulary.** A web answer labels its claims: corroborated
  (a second source's own sentence, quoted and cited), single-source,
  secondary, stale — and dated disagreements are said, never averaged.
* **Truth lives in one place.** The author and version come from
  `pyproject.toml` via `lava.about`, never a second written copy; prompts,
  markup rules and model names live in the YAML, never in Python.
* **The stdlib is the framework.** The parts other projects pin, install
  and audit (PDF parsing, search, a web server, WebSockets, OAuth, an MCP
  client) are here hand-rolled — so the $0/offline story is real and the
  dependency surface for the core is zero.

## Author

**Charrie Anne Nacor**

## License

This project is licensed under the [MIT License](LICENSE).

```
MIT License

Copyright (c) 2026 Charrie Anne Nacor

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
