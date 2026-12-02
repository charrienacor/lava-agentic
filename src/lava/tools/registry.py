"""The tool registry: one envelope, one exec path, every tool.

Everything ``tools-plan.txt`` lists lands here as a ``Tool``:

* a name and a one-line description (what the agent plans against, and
  what the UI's tool trace shows);
* a ``params`` schema — each (name, type, required, default, help) — so
  ``context_status`` and the hello payload can advertise the toolkit
  without introspecting source;
* a ``run(tool_input, ctx) -> ToolResult`` handler.

The envelope (``ToolResult``) is the load-bearing part: oversized
results are STORED (``ResultStore``) with a stable id and only a digest
rides into the transcript; ``result_read`` / ``result_grep`` page them
back in. That is how a 40k-character grep over a corpus never floods
the context window — by construction, not by discipline.

``ToolContext`` is what a handler may touch: its workspace, the corpus
it may search, the notes store, the result store, the event sink (the
live tool trace in the web UI) and the cancel event (a Stop click must
cut a long bash run, not just the next tool call). Handlers are plain
functions of (input, ctx) — no framework, no decorators-with-magic.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from lava.defaults import CONTEXT_BUDGET_CHARS, RESULT_INLINE_CHARS
from lava.utils import get_logger

log = get_logger("lava.tools")


# --------------------------------------------------------------------------- #
# the result envelope                                                          #
# --------------------------------------------------------------------------- #

@dataclass
class ToolResult:
    """One tool call's outcome.

    ``data`` is JSON-serialisable; when its rendering exceeds the
    inline cap it is stored whole in the ResultStore and the transcript
    carries ``digest`` + ``result_id`` instead. ``ok`` false means the
    tool RAN and reported failure (bad path, no network, bad args) —
    the agent surfaces that, it does not crash.
    """

    tool: str
    ok: bool
    data: Any = None
    summary: str = ""              # one line, for the UI tool trace
    result_id: str | None = None
    truncated: bool = False
    elapsed_s: float = 0.0

    def render(self, limit: int = RESULT_INLINE_CHARS) -> str:
        """Text rendering, capped; oversized tails live in the store
        (``run`` stored them and set ``result_id`` — the digest points
        at the id ``result_read`` pages back in)."""
        text = self.data if isinstance(self.data, str) else _dumps(self.data)
        if self.result_id:
            pointer = f"\n[full output stored: result_read {self.result_id}]"
            if len(text) + len(pointer) <= limit:
                return text + pointer
            return text[: max(0, limit - len(pointer))] + "…" + pointer
        if len(text) <= limit:
            return text
        return text[:limit] + f"\n… [{len(text) - limit} more chars]"


def _dumps(value: Any) -> str:
    import json
    try:
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        return str(value)


class ResultStore:
    """Oversized results by id — the backbone of result_read/result_grep.

    Bounded (the oldest evict first: a session's huge greps should not
    cost RAM forever) and thread-safe: tools run on worker threads while
    the web loop pages old results back in.
    """

    def __init__(self, cap: int = 64) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, str] = {}
        self._order: list[str] = []
        self._cap = cap
        self._n = 0

    def put(self, text: str) -> str:
        with self._lock:
            self._n += 1
            rid = f"result-{self._n}"
            self._store[rid] = text
            self._order.append(rid)
            while len(self._order) > self._cap:
                self._store.pop(self._order.pop(0), None)
            return rid

    def get(self, rid: str) -> str | None:
        with self._lock:
            return self._store.get(rid)

    def ids(self) -> list[str]:
        with self._lock:
            return list(self._store)


# --------------------------------------------------------------------------- #
# the context                                                                  #
# --------------------------------------------------------------------------- #

@dataclass(eq=False)
class ToolContext:
    """Everything a handler may touch. One per running turn, shared by
    its tool calls (the transcript, notes and result store must be the
    same objects across the turn's calls — that is the whole point of
    paged results and notes).

    ``emit``    (event dict) -> None — the live tool trace into the web
                UI's bus (chat-scoped: the caller stamps chat_id).
    ``cancel``  a threading.Event set by the UI's Stop: long-running
                tools check it between units of work.
    """

    workspace: Path                       # bash cwd, relative-path root
    chat_id: str | None = None            # the chat scope tools act in
    results: ResultStore = field(default_factory=ResultStore)
    transcript: list[tuple[str, str]] = field(default_factory=list)
    notes: "NoteStore | None" = None     # set by the app wiring
    corpus: Any = None                    # CorpusManager (indexer tools)
    offers: Any = None                    # FileOffers (send_file download cards)
    processes: Any = None                 # ProcessRegistry (the serve tool)
    gateway: Any = None                   # LLMGateway (view_image's eyes)
    config: Any = None                    # lava.config.Config (the model stack)
    emit: Callable[[dict], None] | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    budget_chars: int = CONTEXT_BUDGET_CHARS

    # -- transcript bookkeeping -------------------------------------- #

    def record(self, tool: str, rendered: str) -> None:
        """A rendered result enters the transcript (its size counts
        against the budget context_status reports)."""
        self.transcript.append((tool, rendered))
        # keep the newest ~budget chars: oldest entries drop first
        total = 0
        keep_from = len(self.transcript)
        for i in range(len(self.transcript) - 1, -1, -1):
            total += len(self.transcript[i][1])
            if total > self.budget_chars:
                keep_from = i + 1
                break
        if keep_from:
            del self.transcript[:keep_from]

    def used_chars(self) -> int:
        return sum(len(t) for _n, t in self.transcript)

    def check_cancel(self) -> None:
        """Raise if the user pressed Stop — tools call this between
        units of work (a bash loop, an ingest batch)."""
        if self.cancel.is_set():
            raise InterruptedError("turn interrupted")


# --------------------------------------------------------------------------- #
# the registry                                                                 #
# --------------------------------------------------------------------------- #

@dataclass
class Param:
    name: str
    type: str = "string"
    required: bool = False
    default: Any = None
    help: str = ""


@dataclass
class Tool:
    name: str
    description: str
    params: list[Param]
    handler: Callable[[dict, ToolContext], Any]
    group: str = ""

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "group": self.group,
            "params": [
                {"name": p.name, "type": p.type, "required": p.required,
                 "default": p.default, "help": p.help}
                for p in self.params
            ],
        }


class ToolRegistry:
    """Every tool the agent can call, by name.

    ``run`` is the single exec path: params are validated and defaulted,
    the handler runs, and whatever it returns is wrapped in the
    envelope — a handler returning a ``ToolResult`` passes through
    untouched (tools that need control over summary/result_id), a
    handler returning anything else becomes an ok result with that data,
    a raised ``ValueError`` becomes a NOT-ok result (bad arguments are
    the tool's message, not a crash), and anything else raises as a 500
    would: the turn loop catches it and the trace shows the error.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._lock = threading.Lock()

    def register(self, tool: Tool) -> None:
        with self._lock:
            self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def validate(self, name: str, raw: dict) -> tuple[dict, str | None]:
        """(defaulted args, error) for a proposed call — the check
        ``run`` performs, factored out for planners that vet a plan
        BEFORE running it (the LLM planner drops steps that fail this
        instead of running them into the ground)."""
        tool = self._tools.get(name)
        if tool is None:
            return raw, f"unknown tool: {name}"
        return _validate(tool, raw or {})

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict]:
        return [self._tools[n].schema() for n in sorted(self._tools)]

    def schema(self, name: str) -> dict | None:
        """One tool's schema, or None when the name is not a tool —
        the dropped-call repair path's lookup: the loop tells a failed
        call what the tool ACTUALLY takes, straight from the same
        schema the catalog is built from."""
        tool = self._tools.get(name)
        return tool.schema() if tool is not None else None

    def run(self, name: str, tool_input: dict, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(name, False, None, f"unknown tool: {name}")
        args, err = _validate(tool, tool_input or {})
        if err:
            return ToolResult(name, False, {"error": err}, err)
        t0 = time.monotonic()
        try:
            out = tool.handler(args, ctx)
        except ValueError as exc:              # bad arguments: a clean no
            result = ToolResult(name, False, {"error": str(exc)}, str(exc))
        else:
            if isinstance(out, ToolResult):
                result = out
            else:
                summary = _auto_summary(out)
                result = ToolResult(name, True, out, summary)
        result.elapsed_s = round(time.monotonic() - t0, 3)
        # oversized results never enter a transcript whole: the store
        # holds them, the digest carries the id (unless the handler
        # already stored its own full output — bash does, with the
        # uncapped stream)
        if result.result_id is None:
            text = result.data if isinstance(result.data, str) \
                else _dumps(result.data)
            if len(text) > RESULT_INLINE_CHARS:
                result.result_id = ctx.results.put(text)
                result.truncated = True
        return result


def _validate(tool: Tool, raw: dict) -> tuple[dict, str | None]:
    """Unknown keys and type checks — fail LOUD, not in the handler."""
    known = {p.name for p in tool.params}
    unknown = [k for k in raw if k not in known]
    if unknown:
        return raw, f"unknown parameters: {', '.join(sorted(unknown))}"
    args: dict = {}
    for p in tool.params:
        if p.name in raw and raw[p.name] is not None:
            args[p.name] = raw[p.name]
        elif p.required:
            return raw, f"missing required parameter: {p.name}"
        else:
            args[p.name] = p.default
    return args, None


def _auto_summary(data: Any) -> str:
    """A one-line summary for the UI trace out of an arbitrary result."""
    if isinstance(data, str):
        first = data.strip().splitlines()[0] if data.strip() else ""
        return (first[:70] + "…") if len(first) > 70 else first
    if isinstance(data, list):
        return f"{len(data)} items"
    if isinstance(data, dict):
        keys = ", ".join(list(data)[:5])
        return f"{{{keys}}}"
    return str(data)[:70]
