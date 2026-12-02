"""Memory & context: context_status, note_write, note_read, result_read,
result_grep.

The context half of ``tools-plan.txt``:

* ``context_status`` — how full the context window is + what notes
  exist. The transcript the turn loop feeds lives on ToolContext; this
  tool reports its fill against the budget (the agent's "working
  memory"), the notes that survive turns, and the paged results.
* ``note_write`` / ``note_read`` — the scratchpad that SURVIVES context
  summarization (and turns): persisted to notes.json per chat scope, so
  "as we discussed two chats ago" still resolves. Notes are key→value;
  writing an existing key overwrites (a note is a fact, not a log).
* ``result_read`` / ``result_grep`` — paged reads and pattern searches
  over oversized tool results (the store's whole point: the transcript
  holds a digest, the full text waits in the ResultStore until someone
  pages it back — line-numbered so grep hits and read windows address
  the same result consistently).

``NoteStore`` is the shared object the app wires into every
ToolContext; the ResultStore rides on the context already (see
registry.ToolContext).
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from lava.tools.registry import (Param, Tool, ToolContext, ToolResult,
                                 ResultStore)
from lava.utils import get_logger

log = get_logger("lava.tools.memory")

_MAX_NOTE_CHARS = 8_000        # a note is a fact, not a document
_PAGE_DEFAULT = 120             # result_read lines per page


class NoteStore:
    """Key→value notes per chat scope, persisted to notes.json.

    Thread-safe (worker threads write while the web loop reads). One
    JSON file per chat under ``notes/`` — the file IS the surviving
    store; the object is a typed cache in front of it.
    """

    def __init__(self, notes_dir: Path) -> None:
        self.dir = notes_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._scopes: dict[str, dict] = {}

    def _path(self, scope: str | None) -> Path:
        return self.dir / (f"{scope}.json" if scope else "default.json")

    def _load(self, scope: str | None) -> dict:
        key = scope or ""
        with self._lock:
            if key in self._scopes:
                return self._scopes[key]
        try:
            data = json.loads(self._path(scope).read_text("utf-8"))
        except (OSError, ValueError):
            data = {}
        with self._lock:
            self._scopes.setdefault(key, data)
        return self._scopes[key]

    def write(self, key: str, value: str, scope: str | None = None) -> None:
        notes = self._load(scope)
        with self._lock:
            notes[key] = value[:_MAX_NOTE_CHARS]
            self._path(scope).write_text(
                json.dumps(notes, ensure_ascii=False, indent=1), "utf-8")

    def read(self, key: str, scope: str | None = None) -> str | None:
        return self._load(scope).get(key)

    def keys(self, scope: str | None = None) -> list[str]:
        return sorted(self._load(scope))

    def drop(self, scope: str | None) -> None:
        """flush_chat: a deleted chat's notes go with its corpus."""
        with self._lock:
            self._scopes.pop(scope or "", None)
        try:
            self._path(scope).unlink()
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# tool handlers                                                                #
# --------------------------------------------------------------------------- #

def _scope(ctx: ToolContext) -> str | None:
    return ctx.chat_id or None


def _notes(ctx: ToolContext) -> NoteStore | None:
    return getattr(ctx, "notes", None)


def _run_context_status(args: dict, ctx: ToolContext) -> ToolResult:
    used = ctx.used_chars()
    budget = ctx.budget_chars
    notes = _notes(ctx)
    keys = notes.keys(_scope(ctx)) if notes else []
    processes = getattr(ctx, "processes", None)
    data = {
        "context_used_chars": used,
        "context_budget_chars": budget,
        "context_fill": f"{round(100 * used / budget, 1)}%" if budget else "0%",
        "transcript_items": len(ctx.transcript),
        "notes": keys,
        "results_paged": ctx.results.ids(),
        "running_processes": len(processes.list()) if processes else 0,
        "chat": _scope(ctx) or "shared default scope",
    }
    if notes:
        for key in keys[:20]:
            data[f"note:{key}"] = (notes.read(key, _scope(ctx)) or "")[:120]
    return ToolResult("context_status", True, data,
                      summary=f"context {data['context_fill']} full, "
                              f"{len(keys)} note(s)")


def _run_note_write(args: dict, ctx: ToolContext) -> ToolResult:
    notes = _notes(ctx)
    if notes is None:
        return ToolResult("note_write", False,
                          {"error": "notes are not wired on this instance"},
                          "notes not wired")
    key = str(args["key"]).strip()
    value = str(args["value"])
    if not key:
        return ToolResult("note_write", False, {"error": "key required"},
                          "key required")
    notes.write(key, value, _scope(ctx))
    return ToolResult("note_write", True,
                      {"key": key, "chars": len(value)},
                      summary=f"noted {key}")


def _run_note_read(args: dict, ctx: ToolContext) -> ToolResult:
    notes = _notes(ctx)
    if notes is None:
        return ToolResult("note_read", False,
                          {"error": "notes are not wired on this instance"},
                          "notes not wired")
    keys = notes.keys(_scope(ctx))
    if args["key"]:
        value = notes.read(str(args["key"]).strip(), _scope(ctx))
        if value is None:
            return ToolResult("note_read", False,
                              {"error": f"no note: {args['key']}",
                               "notes": keys},
                              f"no note: {args['key']}")
        return ToolResult("note_read", True,
                          {"key": args["key"], "value": value},
                          summary=f"{args['key']}: {len(value)} chars")
    listing = {k: (notes.read(k, _scope(ctx)) or "")[:200] for k in keys}
    return ToolResult("note_read", True, {"notes": listing},
                      summary=f"{len(listing)} note(s)")


def _stored(ctx: ToolContext, rid: str) -> str | None:
    return ctx.results.get(rid)


def _run_result_read(args: dict, ctx: ToolContext) -> ToolResult:
    rid = str(args["result_id"]).strip()
    text = _stored(ctx, rid)
    if text is None:
        return ToolResult("result_read", False,
                          {"error": f"no such result: {rid}",
                           "available": ctx.results.ids()},
                          f"no such result: {rid}")
    lines = text.splitlines()
    offset = max(0, int(args["offset"] or 0))
    limit = int(args["limit"] or _PAGE_DEFAULT)
    window = lines[offset:offset + limit]
    numbered = "\n".join(f"{offset + i + 1}: {ln}" for i, ln in enumerate(window))
    return ToolResult("result_read", True,
                      {"result_id": rid, "total_lines": len(lines),
                       "offset": offset, "returned": len(window),
                       "lines": numbered,
                       "truncated": offset + len(window) < len(lines)},
                      summary=f"{rid}: lines {offset + 1}–"
                              f"{offset + len(window)} of {len(lines)}")


def _run_result_grep(args: dict, ctx: ToolContext) -> ToolResult:
    rid = str(args["result_id"]).strip()
    text = _stored(ctx, rid)
    if text is None:
        return ToolResult("result_grep", False,
                          {"error": f"no such result: {rid}",
                           "available": ctx.results.ids()},
                          f"no such result: {rid}")
    try:
        pattern = re.compile(args["pattern"],
                             re.IGNORECASE if args["ignore_case"] else 0)
    except re.error as exc:
        return ToolResult("result_grep", False, {"error": f"bad regex: {exc}"},
                          f"bad regex: {exc}")
    hits: list[str] = []
    for i, line in enumerate(text.splitlines(), 1):
        if pattern.search(line):
            hits.append(f"{i}: {line[:300]}")
        if len(hits) >= int(args["max_hits"]):
            break
    return ToolResult("result_grep", True,
                      {"result_id": rid, "pattern": args["pattern"],
                       "hits": len(hits), "lines": hits},
                      summary=f"{rid}: {len(hits)} hit(s)")


# --------------------------------------------------------------------------- #
# registration                                                                 #
# --------------------------------------------------------------------------- #

def register(registry) -> None:
    registry.register(Tool(
        "context_status", "how full the context window is + what notes "
        "exist", [], _run_context_status, group="memory"))
    registry.register(Tool(
        "note_write", "write a note to the scratchpad that survives "
        "context summarization (key→value; overwrite on repeat)", [
            Param("key", "string", True, None, "the note's key"),
            Param("value", "string", True, None, "the note's content"),
        ], _run_note_write, group="memory"))
    registry.register(Tool(
        "note_read", "read the scratchpad (one key, or list all notes)", [
            Param("key", "string", False, None,
                  "the note's key (omit: list all)"),
        ], _run_note_read, group="memory"))
    registry.register(Tool(
        "result_read", "paged read over an oversized tool result", [
            Param("result_id", "string", True, None, "the stored result's id"),
            Param("offset", "integer", False, 0, "first line (0-based)"),
            Param("limit", "integer", False, 120, "lines per page"),
        ], _run_result_read, group="memory"))
    registry.register(Tool(
        "result_grep", "pattern search over a stored tool result", [
            Param("result_id", "string", True, None, "the stored result's id"),
            Param("pattern", "string", True, None, "regex to search for"),
            Param("ignore_case", "boolean", False, True, None),
            Param("max_hits", "integer", False, 50, None),
        ], _run_result_grep, group="memory"))
