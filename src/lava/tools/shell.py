"""Shell & processes: bash and serve.

Straight from ``tools-plan.txt``: ``bash`` runs any shell command with a
≤300 s ceiling and captured output; ``serve`` is the long-running sibling
— launch / poll / stop background processes with NO time limit, logs on
disk (an ``ls``-able trail), and a registry that survives the turn that
started it (the user's ``python -m http.server`` must still be up three
chats later).

Safety posture: this is the plan's documented escape hatch — any CLI
tool, on purpose, on the appliance's own box, reached over the LAN from
the owner's browser. The guard rails are timeouts, output caps and
cancel; a malicious command is the user's own command. Output is capped
twice over: what returns inline, and the whole log that result_read
pages back.

``bash`` state: one persistent cwd per turn context (a ``cd`` sticks for
the next call, like a shell), PATH inherited from the host so
``pandoc``/``ffmpeg``/OCR work when installed.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import threading
import time
import weakref
from pathlib import Path

from lava.tools.registry import Param, Tool, ToolContext, ToolResult
from lava.utils import get_logger

log = get_logger("lava.tools.shell")

_BASH_TIMEOUT_S = 300          # the plan's ceiling for a single command
_BASH_INLINE_CHARS = 12_000     # inline output cap (the rest -> result store)
_SERVE_LOG_BYTES = 262_144     # per-process log cap on disk (256 KiB)

# one cwd per context, shared by every bash call in the turn — a `cd`
# sticks, like a real shell. Weak-keyed: contexts are per-turn objects,
# and a plain id() map could alias a freed context into a new turn's
# cwd (CPython reuses ids after collection)
_CWDS: "weakref.WeakKeyDictionary[ToolContext, str]" = \
    weakref.WeakKeyDictionary()


def _cwd(ctx: ToolContext) -> Path:
    return Path(_CWDS.get(ctx, ctx.workspace))


def _set_cwd(ctx: ToolContext, new_cwd: Path) -> None:
    _CWDS[ctx] = str(new_cwd)


# --------------------------------------------------------------------------- #
# bash                                                                         #
# --------------------------------------------------------------------------- #

def _run_bash(args: dict, ctx: ToolContext) -> ToolResult:
    command = str(args["command"]).strip()
    if not command:
        return ToolResult("bash", False, {"error": "empty command"},
                          "empty command")
    cwd = _cwd(ctx)
    t0 = time.monotonic()
    # cancel event -> a "timeout" kill: the wait loop below polls it so a
    # Stop click cuts a long ffmpeg run, not just the next tool call
    proc = subprocess.Popen(
        ["/bin/bash", "-lc", command], cwd=str(cwd),
        stdin=subprocess.DEVNULL,   # a filter with no file arg (jq, cat,
        stdout=subprocess.PIPE,     # python) hits EOF, not a 300s hang
        stderr=subprocess.PIPE,
        text=True, errors="replace", start_new_session=True)
    deadline = t0 + _BASH_TIMEOUT_S
    while proc.poll() is None:
        if ctx.cancel.is_set():
            proc.kill()
            try:
                proc.communicate(timeout=2)   # reap: no zombies behind
            except subprocess.TimeoutExpired:  # an interrupted kill
                pass
            return ToolResult("bash", False,
                              {"error": "interrupted", "command": command,
                               "returncode": None},
                              "interrupted")
        if time.monotonic() > deadline:
            proc.kill()
            try:
                out, err = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                out, err = "", ""
            return ToolResult(
                "bash", False,
                {"error": f"command exceeded {_BASH_TIMEOUT_S}s and was killed",
                 "command": command, "stdout": out, "stderr": err},
                summary="timeout after 300s")
        time.sleep(0.1)
    out, err = proc.communicate()
    elapsed = round(time.monotonic() - t0, 2)
    _follow_cd(ctx, command, cwd)
    ok = proc.returncode == 0
    if not ok and proc.returncode in (126, 127):
        # the command itself could not run — 127: not installed on this
        # host (macOS ships without ripgrep/pdftotext/jq/…), 126: found
        # but not executable. Say WHICH binary and what to do instead:
        # an opaque "exit 127" sends the agent looping into the same
        # wall, and a missing binary is exactly what the built-in tools
        # cover (grep/search_document for text, read_file for content).
        missing = _missing_binary(command, err or out)
        code_desc = "not installed on this host" if proc.returncode == 127 \
            else "not executable here"
        data = {
            "command": command, "returncode": proc.returncode,
            "cwd": str(cwd), "elapsed_s": elapsed,
            "error": f"{missing}: {code_desc} (exit {proc.returncode})",
            "hint": ("the built-in tools cover it without the binary — "
                     "grep(pattern) sweeps files, search_document(path, "
                     "pattern) searches one document, read_file(path) "
                     "reads it; a chat's indexed sources are addressable "
                     "by name, and local_search(query) retrieves across "
                     "all of them"),
            "stdout": (out or "")[:2000], "stderr": (err or "")[:2000],
        }
        log.info("bash: %s (exit %d)", data["error"], proc.returncode)
        return ToolResult("bash", False, data,
                          summary=f"command not found: {missing}")
    combined = (out or "") + (err or "")
    inline = combined[:_BASH_INLINE_CHARS]
    data = {
        "command": command, "returncode": proc.returncode,
        "cwd": str(cwd), "elapsed_s": elapsed,
        "stdout": inline,
        "truncated": len(combined) > len(inline),
        "more_chars": max(0, len(combined) - len(inline)),
    }
    result = ToolResult(
        "bash", ok, data,
        summary=f"exit {proc.returncode} in {elapsed}s"
                + (f", {len(combined) - len(inline)} chars truncated" if
                   len(combined) > len(inline) else ""))
    if data["truncated"]:
        # the WHOLE stream is paged back in via result_read/result_grep —
        # set the ENVELOPE's result_id so registry.run does not store a
        # second (JSON-rendered) copy of the already-capped digest
        data["result_id"] = result.result_id = ctx.results.put(combined)
    return result


_NOT_FOUND_RE = re.compile(r"([^\s:]+):\s+(?:command not found|not found"
                           r"|Permission denied|is not executable)",
                           re.I)


def _missing_binary(command: str, stderr: str) -> str:
    """Which binary the shell could not run. bash's own message names
    it ("bash: line 1: pdftotext: command not found") — parse that
    first; fall back to the command line's first word; last resort,
    say "command" (a compound line whose failing piece is unclear)."""
    m = _NOT_FOUND_RE.search(stderr or "")
    if m and "/" not in m.group(1):
        return m.group(1)
    for part in command.replace("&&", ";").replace("|", ";").split(";"):
        tokens = shlex.split(part) if part.strip() else []
        if tokens:
            return Path(tokens[0]).name
    return "command"


def _follow_cd(ctx: ToolContext, command: str, cwd: Path) -> None:
    """A ``cd dir && ...`` sticks for the NEXT bash call, like a shell —
    resolved and validated after the run (a failed cd must not move us)."""
    parts = [p.strip() for p in command.split("&&")]
    for part in parts:
        tokens = shlex.split(part) if part else []
        if len(tokens) >= 2 and tokens[0] == "cd" and ";" not in tokens[1]:
            target = Path(tokens[1]).expanduser()
            new_cwd = target if target.is_absolute() else (cwd / target)
            if new_cwd.is_dir():
                _set_cwd(ctx, new_cwd.resolve())
            return           # only the LAST cd in an && chain matters


# --------------------------------------------------------------------------- #
# serve                                                                        #
# --------------------------------------------------------------------------- #

class ProcessRegistry:
    """Long-running processes by id: launch, poll, read logs, stop.

    Logs go to per-process files under ``<data>/proc/`` capped in size,
    so an hours-old server's output is still inspectable — and the tail
    returns inline without loading the whole file. Registry access is
    lock-guarded: the web's worker threads start/stop while others poll.
    """

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._procs: dict[str, dict] = {}
        self._n = 0

    def launch(self, name: str, command: str, cwd: Path) -> dict:
        with self._lock:
            self._n += 1
            pid = f"p{int(time.time() * 1000)}-{self._n}"
            display = name or " ".join(shlex.split(command)[:2]) or pid
            logpath = self.log_dir / f"{pid}.log"
            fh = open(logpath, "ab")
            proc = subprocess.Popen(
                ["/bin/bash", "-lc", command], cwd=str(cwd),
                stdout=fh, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
            self._procs[pid] = {"proc": proc, "fh": fh, "command": command,
                                "name": display, "log": logpath,
                                "started": time.time()}
        return {"id": pid, "name": display, "command": command,
                "pid": proc.pid, "log": str(logpath),
                "state": "running", "started": time.time()}

    def _alive(self, entry: dict) -> bool:
        return entry["proc"].poll() is None

    def status(self, pid: str) -> dict | None:
        with self._lock:
            entry = self._procs.get(pid)
            if entry is None:
                return None
            return self._status_locked(pid, entry)

    def _status_locked(self, pid: str, entry: dict) -> dict:
        """status() with the lock HELD — list() calls this per entry
        (calling status() from inside the lock would deadlock: a plain
        Lock is not reentrant)."""
        alive = entry["proc"].poll() is None
        return {
            "id": pid, "name": entry["name"],
            "command": entry["command"],
            "state": "running" if alive else f"exited ({entry['proc'].returncode})",
            "pid": entry["proc"].pid,
            "uptime_s": round(time.time() - entry["started"], 1),
            "log": str(entry["log"]),
        }

    def list(self) -> list[dict]:
        with self._lock:
            return [self._status_locked(pid, entry)
                    for pid, entry in sorted(self._procs.items())]

    def tail(self, pid: str, chars: int) -> str:
        with self._lock:
            entry = self._procs.get(pid)
        if entry is None:
            return ""
        try:
            data = entry["log"].read_bytes()
        except OSError:
            return ""
        if len(data) > _SERVE_LOG_BYTES:       # cap the on-disk trail
            with open(entry["log"], "wb") as fh:
                fh.write(data[-_SERVE_LOG_BYTES:])
            data = data[-_SERVE_LOG_BYTES:]
        return data.decode("utf-8", "replace")[-chars:]

    def stop(self, pid: str) -> str:
        with self._lock:
            entry = self._procs.get(pid)
        if entry is None:
            return "no such process"
        proc = entry["proc"]
        if proc.poll() is None:
            try:                                # kill the process group
                os.killpg(os.getpgid(proc.pid), 15)
                for _ in range(30):              # TERM, then KILL
                    if proc.poll() is not None:
                        break
                    time.sleep(0.1)
                if proc.poll() is None:
                    os.killpg(os.getpgid(proc.pid), 9)
                    proc.wait(timeout=5)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        entry["fh"].close()
        return f"stopped {pid} ({entry['name']})"


# one registry per app instance (processes outlive turns); lazy so tests
# without a data dir can construct their own
_registries: dict[str, ProcessRegistry] = {}
_registries_lock = threading.Lock()


def registry_for(data_dir: Path) -> ProcessRegistry:
    key = str(data_dir)
    with _registries_lock:
        if key not in _registries:
            _registries[key] = ProcessRegistry(data_dir / "proc")
        return _registries[key]


# --------------------------------------------------------------------------- #
# handlers                                                                     #
# --------------------------------------------------------------------------- #

def _registry(ctx: ToolContext) -> ProcessRegistry | None:
    return getattr(ctx, "processes", None)


def _run_serve(args: dict, ctx: ToolContext) -> ToolResult:
    reg = _registry(ctx)
    if reg is None:
        return ToolResult("serve", False,
                          {"error": "process management not wired on this host"},
                          "process management not wired")
    action = args["action"]
    if action == "launch":
        command = str(args["command"]).strip()
        if not command:
            return ToolResult("serve", False, {"error": "empty command"},
                              "empty command")
        cwd = _cwd(ctx)
        info = reg.launch(str(args["name"] or ""), command, cwd)
        return ToolResult(
            "serve", True, info,
            summary=f"launched {info['name']} ({info['id']})")
    if action == "status":
        info = reg.status(str(args["id"]))
        if info is None:
            return ToolResult("serve", False, {"error": f"no such process: {args['id']}"},
                              f"no such process: {args['id']}")
        log_tail = reg.tail(str(args["id"]), int(args["tail_chars"]))
        info = dict(info)
        info["output_tail"] = log_tail
        return ToolResult("serve", True, info,
                          summary=f"{info['name']}: {info['state']}")
    if action == "list":
        items = reg.list()
        return ToolResult("serve", True,
                          {"processes": items},
                          summary=f"{len(items)} process(es)")
    if action == "stop":
        msg = reg.stop(str(args["id"]))
        ok = not msg.startswith("no such")
        return ToolResult("serve", ok,
                          {"id": args["id"], "message": msg}, summary=msg)
    return ToolResult("serve", False, {"error": f"unknown action: {action}"},
                      f"unknown action: {action}")


# --------------------------------------------------------------------------- #
# registration                                                                 #
# --------------------------------------------------------------------------- #

def register(registry) -> None:
    registry.register(Tool(
        "bash", "run any shell command (≤300 s, output captured and capped)",
        [Param("command", "string", True, None, "the command line to run")],
        _run_bash, group="shell"))
    registry.register(Tool(
        "serve", "launch/poll/stop long-running or background processes "
        "(no time limit; logs on disk)", [
            Param("action", "string", True, "launch",
                  "launch | status | list | stop"),
            Param("command", "string", False, None,
                  "command line (launch)"),
            Param("name", "string", False, None,
                  "friendly name (launch)"),
            Param("id", "string", False, None,
                  "process id (status/stop)"),
            Param("tail_chars", "integer", False, 2000,
                  "log tail characters (status)"),
        ], _run_serve, group="shell"))
