"""``python -m lava`` — the CLI that wires agent + tools + web UI.

    python -m lava serve --web [--host HOST] [--port PORT] [--data DIR]

``serve`` boots the whole app: the tool registry (the eighteen
built-ins + any configured MCP servers), the chat-scoped
CorpusManager, the notes scratchpad, the conversation history, the
process registry, the file-offer store, the tool-using agent — the
genuine agentic loop (lava.agentic) when a Gemini key is configured,
the deterministic rules otherwise — and the web console on top (static
UI + one WebSocket + the small JSON endpoints — see
lava/web/server.py). The console is the app: every conversation is
typed chat, and a browser that can speak reads its own answers aloud
with its system ``speechSynthesis``.

Stdlib only, still: argparse for flags, no entry_points machinery
beyond a plain ``__main__`` — ``pip install`` is optional,
``PYTHONPATH=src`` or ``pip install -e .`` both work.

What the wiring guarantees (the integration contract with the UI):

* every ``ask`` becomes a tool-using turn with a live ``tool`` trace;
* uploads land in the chat's inbox, ``ingest`` explodes/indexes them,
  and the Sources panel's truth is the corpus manager's manifest;
* a deleted chat's whole footprint (corpus, index, inbox, notes) goes
  with it (``flush_chat``);
* Stop interrupts the running turn (agent.interrupt -> cancel event);
* send_file offers resolve at GET /files/<token>.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from lava import __version__
from lava.agent import Agent
from lava.config import Config
from lava.corpus import CorpusManager
from lava.history import ConversationHistory
from lava.llm import LLMGateway
from lava.offers import FileOffers
from lava.tools import build_registry
from lava.tools import shell as shell_tools
from lava.tools.memory import NoteStore
from lava.utils import get_logger, install_logging
from lava.web.events import EventBus
from lava.web.server import WebServer

log = get_logger("lava.cli")


def build_app(data_dir: Path, host: str, port: int, *, static_dir=None,
              config: Config | None = None) -> tuple[WebServer, Agent]:
    """Wire the app together; returns (webserver, agent).

    One place that owns every constructor — the tests rebuild exactly
    this, so what they exercise is what ``lava serve`` runs.
    """
    data_dir = Path(data_dir).resolve()
    config = config or Config.from_env()
    for sub in ("workspace", "media", "files", "notes", "history", "inbox"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    bus = EventBus()
    notes = NoteStore(data_dir / "notes")
    history = ConversationHistory(data_dir / "history")
    corpus = CorpusManager(data_dir, notes=notes,
                           upload_root=data_dir / "inbox")
    processes = shell_tools.registry_for(data_dir)
    offers = FileOffers()
    gateway = LLMGateway(config)
    agent = Agent(
        build_registry(config=config), bus, corpus,
        workspace=data_dir / "workspace", notes=notes,
        processes=processes, offers=offers,
        gateway=gateway, config=config, history=history,
    )

    def hello() -> dict:
        """The hello payload: the agent's extras (planner, tools,
        auth) — what the console greets with."""
        return agent.hello()

    def flush_chat(chat_id: str) -> dict:
        """A deleted chat leaves NOTHING behind: its corpus, indexes,
        uploads, caches, notes — and its conversation history."""
        result = corpus.flush_chat(chat_id)
        history.purge(chat_id)
        return result

    server = WebServer(
        bus, host=host, port=port,
        hello=hello,
        interrupt=agent.interrupt,
        ask=agent.ask,
        ingest=corpus.ingest,
        delete_source=corpus.delete_source,
        flush_chat=flush_chat,
        sources=corpus.sources,
        upload_dir=data_dir / "inbox",
        static_dir=static_dir,
        file_offers=offers,
    )
    return server, agent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lava",
        description="lava — a tool-using document agent with a web console")
    parser.add_argument("--version", action="version",
                        version=f"lava {__version__}")
    sub = parser.add_subparsers(dest="cmd")
    serve = sub.add_parser("serve", help="run the assistant")
    serve.add_argument("--web", action="store_true",
                       help="serve the web console (required for this build)")
    serve.add_argument("--host", default="0.0.0.0",
                       help="bind address (default 0.0.0.0; 127.0.0.1 is safer)")
    serve.add_argument("--port", type=int, default=8000,
                       help="bind port (default 8000)")
    serve.add_argument("--data", default="data", type=Path,
                       help="data root: corpora, indexes, uploads, notes "
                            "(default ./data)")
    serve.add_argument("-v", "--verbose", action="store_true")
    fdx = sub.add_parser(
        "fdx", help="run the Full-Duplex voice server (Pipecat)")
    fdx.add_argument("--config", default=None, type=Path,
                     help="fdx.yaml override (default config/fdx.yaml)")
    fdx.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    install_logging(args.verbose)
    if args.cmd == "fdx":
        from lava.fdx.server import run_fdx
        return run_fdx(args.config)
    if args.cmd != "serve":
        parser.print_help()
        return 2
    if not args.web:
        print("lava serve --web is the mode this build ships; the web "
              "console is the app — type your questions there",
              file=sys.stderr)
        return 2

    data_dir: Path = args.data
    config = Config.from_env()
    server, agent = build_app(data_dir, args.host, args.port, config=config)
    port = server.start()
    stack = config.stack_summary()
    llm = stack["llm"]
    print(f"lava {__version__} — web console: {server.url}")
    print(f"  data root: {data_dir.resolve()}")
    print(f"  tools: {len(agent.tools)}")
    print(f"  planner: {agent.planner_kind} · "
          f"LLM: {llm['primary']} (temp {llm['temperature']}) with "
          f"{llm['fallback']} as fallback"
          + ("" if llm["configured"] else " — no key: rule planner"))
    print(f"  search: {stack['search']['provider']} "
          f"(fallback: duckduckgo)")

    print("  Ctrl-C stops")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\nstopping…")
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
