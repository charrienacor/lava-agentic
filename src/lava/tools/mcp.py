"""MCP — the Model Context Protocol client, stdio transport.

The agent's toolkit is not closed: any stdio MCP server configured in
``settings.yaml`` (``mcp.servers: name: command``) or the environment
(``LAVA_MCP_SERVERS="name=command; other=command2"``) becomes part of
the agent's catalog. At boot each configured server is spawned, the
MCP handshake runs (``initialize`` → ``notifications/initialized`` →
``tools/list``), and every tool it exposes is registered as a
FIRST-CLASS tool:

    mcp_<server>_<tool>(<its own parameters>)

so the agentic loop (and the deterministic planner) plan against MCP
tools exactly like the built-ins — same registry, same validation,
same trace chips, same result envelope. Two generic companions cover
the rest: ``mcp_list`` (what's connected) and ``mcp_call`` (any tool
on a connected server, arguments as JSON).

The wire protocol is JSON-RPC 2.0, one message per line on the
server's stdin/stdout — the whole client is stdlib: ``Popen`` a
process, a reader thread per server, requests matched by id with a
deadline. A server that hangs times out; one that dies reports its
death as a failed tool result; a misconfigured entry is skipped at
boot with a log line — an optional extension never bricks the
appliance.

Everything here degrades honestly: no servers configured means no
MCP tools registered (``mcp_list`` reports none, nothing else exists).
"""

from __future__ import annotations

import atexit
import json
import queue
import shlex
import subprocess
import threading
import time
from pathlib import Path

from lava.tools.registry import Param, Tool, ToolResult
from lava.utils import get_logger

log = get_logger("lava.tools.mcp")

_INIT_TIMEOUT_S = 15         # the handshake must not hang the boot
_CALL_TIMEOUT_S = 60         # one tool call's deadline
_READ_POLL_S = 1.0           # how the request wait chunks its deadline

_PROTOCOL_VERSION = "2024-11-05"

# MCP servers may send requests of their own (sampling, roots...).
# This client speaks tools only — those get a clean method-not-found
# error, never a hang waiting for a response we will never send.
_UNSUPPORTED = -32601


class MCPError(ValueError):
    """The server answered with an error (surfaced as a failed tool
    result — the agentic loop reads it and adapts). Subclasses
    ``ValueError`` deliberately: that is the registry's "the tool ran
    and reported failure" contract (see registry.run), so an MCP-level
    error becomes a NOT-ok ToolResult instead of a crashed turn."""


class MCPTimeout(MCPError):
    """The deadline passed without the server's response."""


def _safe_name(text: str) -> str:
    """Tool/server names become registry names: keep them tame."""
    import re
    return re.sub(r"[^a-z0-9_]+", "_", (text or "").lower()).strip("_")


# --------------------------------------------------------------------------- #
# one stdio MCP server                                                         #
# --------------------------------------------------------------------------- #

class MCPClient:
    """One spawned MCP server: request/response over its stdio.

    A reader thread pumps its stdout into a queue (notifications drop,
    responses wait for their id); ``_request`` writes one JSON-RPC line
    and waits for the matching response until the deadline. Requests
    are serialized per server — stdio is one conversation.
    """

    def __init__(self, name: str, command: str, *,
                 init_timeout_s: float = _INIT_TIMEOUT_S) -> None:
        self.name = name
        self.command = command
        self.proc: subprocess.Popen | None = None
        self.tools: list[dict] = []
        self.server_info: dict = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        self._id = 0
        self._dead = False
        argv = shlex.split(command)
        if not argv:
            raise MCPError(f"mcp server {name!r}: empty command")
        try:
            self.proc = subprocess.Popen(
                argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                errors="replace", bufsize=1)
        except OSError as exc:
            raise MCPError(f"mcp server {name!r} failed to start "
                           f"({command!r}): {exc}") from exc
        self._reader = threading.Thread(target=self._pump, daemon=True,
                                        name=f"mcp-{name}")
        self._reader.start()
        # the handshake, with a deadline: a server that never answers
        # initialize never becomes a tool
        result = self._request(
            "initialize",
            {"protocolVersion": _PROTOCOL_VERSION, "capabilities": {},
             "clientInfo": {"name": "lava", "version": "1.0"}},
            timeout_s=init_timeout_s)
        self.server_info = result if isinstance(result, dict) else {}
        self._notify("notifications/initialized")
        try:
            self.tools = self._list_tools()
        except MCPError:
            self.close()
            raise
        log.info("mcp server %s: %d tool(s) (%s)", name, len(self.tools),
                 command[:80])

    # ------------------------------------------------------------------ #
    # the wire                                                            #
    # ------------------------------------------------------------------ #

    def _pump(self) -> None:
        """Reader thread: stdout lines -> parsed messages on the queue.
        A dead pipe ends the pump; requests wait out their deadline."""
        assert self.proc is not None and self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    self._queue.put(json.loads(line))
                except ValueError:
                    log.debug("mcp %s: non-JSON stdout line: %.80s",
                              self.name, line)
        except (OSError, ValueError):
            pass
        finally:
            self._dead = True

    def _write(self, message: dict) -> None:
        if self.proc is None or self.proc.stdin is None or self._dead:
            raise MCPError(f"mcp server {self.name!r} is not running")
        try:
            self.proc.stdin.write(json.dumps(message, ensure_ascii=False)
                                  + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise MCPError(f"mcp server {self.name!r} pipe broke: {exc}") \
                from exc

    def _notify(self, method: str, params: dict | None = None) -> None:
        """A notification: no id, no response expected."""
        message: dict = {"jsonrpc": "2.0", "method": method}
        if params:
            message["params"] = params
        with self._lock:
            self._write(message)

    def _request(self, method: str, params: dict, *,
                 timeout_s: float = _CALL_TIMEOUT_S) -> dict:
        """One request/response round trip, deadline-guarded."""
        with self._lock:
            self._id += 1
            rid = self._id
            self._write({"jsonrpc": "2.0", "id": rid,
                         "method": method, "params": params})
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                try:
                    item = self._queue.get(timeout=min(_READ_POLL_S,
                                                       deadline -
                                                       time.monotonic()))
                except queue.Empty:
                    if self._dead:
                        raise MCPError(
                            f"mcp server {self.name!r} died mid-request")
                    continue
                if not isinstance(item, dict) or item.get("id") != rid:
                    self._handle_other(item)
                    continue
                if "error" in item:
                    err = item["error"] or {}
                    raise MCPError(f"{method}: {err.get('message') or err}")
                return item.get("result") or {}
            raise MCPTimeout(f"{method}: no response in {timeout_s:.0f}s "
                             f"from mcp server {self.name!r}")

    def _handle_other(self, item: dict) -> None:
        """Everything that is not our response: the server's own
        requests get a clean unsupported error; notifications drop."""
        if not isinstance(item, dict):
            return
        if "method" in item and "id" in item:
            try:
                self._write({"jsonrpc": "2.0", "id": item["id"],
                             "error": {"code": _UNSUPPORTED,
                                       "message": "lava speaks MCP "
                                                  "tools only"}})
            except MCPError:
                pass                        # the pipe died with our turn
        # notifications (no id): logged at debug, never answered

    # ------------------------------------------------------------------ #
    # the tools face                                                     #
    # ------------------------------------------------------------------ #

    def _list_tools(self) -> list[dict]:
        result = self._request("tools/list", {})
        tools = result.get("tools") if isinstance(result, dict) else None
        return [t for t in (tools or [])
                if isinstance(t, dict) and t.get("name")]

    def call(self, tool: str, args: dict, *,
             timeout_s: float = _CALL_TIMEOUT_S) -> str:
        """One tool call -> its text output. A tool-level error (the
        server answered ``isError``) raises MCPError — the registry
        turns it into a failed ToolResult the agent reads and adapts
        to."""
        result = self._request("tools/call", {"name": tool,
                                              "arguments": args or {}},
                                timeout_s=timeout_s)
        if not isinstance(result, dict):
            return json.dumps(result, ensure_ascii=False)
        texts = [str(part.get("text", "")) for part in
                 (result.get("content") or [])
                 if isinstance(part, dict) and part.get("type") == "text"]
        output = "\n".join(t for t in texts if t)
        if not output:
            output = json.dumps(result.get("structuredContent") or result,
                                ensure_ascii=False, default=str)
        if result.get("isError"):
            raise MCPError(output or f"{tool} failed")
        return output

    def close(self) -> None:
        """Shut the server down; idempotent (atexit calls it too)."""
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            proc.stdin and proc.stdin.close()
        except OSError:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
            except OSError:
                pass


# --------------------------------------------------------------------------- #
# registration: configured servers -> first-class tools                        #
# --------------------------------------------------------------------------- #

_LIVE_CLIENTS: list[MCPClient] = []


def attach(registry, config) -> dict:
    """Probe every configured server; register its tools.

    One bad server (won't start, hangs the handshake, dies) is a log
    line and a skip — the rest attach. Returns the live clients (kept
    module-side too, closed at exit).
    """
    servers: dict[str, str] = dict(getattr(config, "mcp_servers", None) or {})
    clients: dict[str, MCPClient] = {}
    for name, command in servers.items():
        try:
            client = MCPClient(str(name), str(command))
        except MCPError as exc:
            log.warning("mcp server %s skipped: %s", name, exc)
            continue
        clients[str(name)] = client
    if not clients:
        log.info("mcp: no servers connected (configure mcp.servers in "
                 "settings.yaml or LAVA_MCP_SERVERS)")
        return clients
    _register_generic(registry, clients)
    for name, client in clients.items():
        _register_wrappers(registry, name, client)
    _LIVE_CLIENTS.extend(clients.values())
    atexit.register(_close_all)
    return clients


def _close_all() -> None:
    while _LIVE_CLIENTS:
        _LIVE_CLIENTS.pop().close()


def _tool_group_summary(client: MCPClient) -> str:
    info = client.server_info.get("serverInfo") or {}
    who = info.get("name") if isinstance(info, dict) else ""
    return f"mcp:{client.name}" + (f" ({who})" if who else "")


def _register_generic(registry, clients: dict) -> None:
    """``mcp_list`` and ``mcp_call``: the generic face — what's
    connected, and any tool on it, without a wrapper."""

    def _list(args, ctx):
        servers = []
        for name, client in clients.items():
            servers.append({
                "name": name,
                "info": (client.server_info.get("serverInfo") or {}).get(
                    "name", "") if isinstance(
                    client.server_info.get("serverInfo"), dict) else "",
                "tools": [{"name": t.get("name"),
                           "description": (t.get("description") or "")[:120]}
                          for t in client.tools],
            })
        return {"servers": servers}

    def _call(args, ctx):
        server = str(args.get("server") or "").strip()
        client = clients.get(server)
        if client is None:
            raise ValueError(f"unknown mcp server: {server!r} "
                             f"(connected: {', '.join(sorted(clients))})")
        tool = str(args.get("tool") or "").strip()
        raw = str(args.get("args") or "{}").strip() or "{}"
        try:
            arguments = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"args must be a JSON object: {exc}") from exc
        if not isinstance(arguments, dict):
            raise ValueError("args must be a JSON object, e.g. "
                              '{"city": "Berlin"}')
        output = client.call(tool, arguments)
        return {"server": server, "tool": tool, "output": output}

    registry.register(Tool(
        "mcp_list", "list the connected MCP servers and the tools they "
        "expose", [], _list, group="mcp"))
    registry.register(Tool(
        "mcp_call", "call a tool on a connected MCP server (mcp_list "
        "names them)", [
            Param("server", "string", True, None, "the MCP server's name"),
            Param("tool", "string", True, None, "the tool's name"),
            Param("args", "string", False, "{}",
                  "the tool's arguments as a JSON object string"),
        ], _call, group="mcp"))


def _register_wrappers(registry, server: str, client: MCPClient) -> None:
    """Every discovered MCP tool, as a first-class registry tool named
    ``mcp_<server>_<tool>`` with its own parameters (a flat
    string/number/boolean schema maps to real params; anything nested
    becomes one ``arguments`` JSON-string param). The agent plans
    against MCP tools exactly like the built-ins."""
    for spec in client.tools:
        tool_name = str(spec.get("name") or "")
        if not tool_name:
            continue
        registry_name = f"mcp_{_safe_name(server)}_{_safe_name(tool_name)}"
        params, is_json = _params_from_schema(spec.get("inputSchema"))
        description = str(spec.get("description")
                          or f"MCP tool {tool_name!r} on server {server!r}"
                          ).strip()[:200]

        def _make(client=client, tool_name=tool_name, params=params,
                  is_json=is_json, registry_name=registry_name):
            def handler(args, ctx):
                arguments = _build_arguments(args, params, is_json)
                output = client.call(tool_name, arguments)
                # the trace chip deserves the output's first line, not
                # a dict's key list
                summary = (output.strip().splitlines() or [""])[0][:80]
                return ToolResult(
                    registry_name, True,
                    {"server": client.name, "tool": tool_name,
                     "output": output}, summary)
            return handler

        registry.register(Tool(
            registry_name, f"[{_tool_group_summary(client)}] {description}",
            params, _make(), group="mcp"))
        log.info("mcp tool registered: %s", registry_name)


def _params_from_schema(schema) -> tuple[list[Param], bool]:
    """An inputSchema -> registry params.

    Flat string/number/integer/boolean properties become typed params
    (required where the schema says so); anything else (nested
    objects, arrays, oneOf...) collapses to one ``arguments`` param
    that takes the whole JSON object — the model still calls it
    naturally, it just spells the arguments as JSON.
    """
    schema = schema if isinstance(schema, dict) else {}
    props = schema.get("properties") or {}
    if not isinstance(props, dict) or not props:
        return [], False
    required = {str(r) for r in (schema.get("required") or [])}
    params: list[Param] = []
    for pname, pschema in props.items():
        pschema = pschema if isinstance(pschema, dict) else {}
        ptype = pschema.get("type")
        if ptype not in ("string", "number", "integer", "boolean"):
            return [Param("arguments", "string", False, "{}",
                          "the tool's arguments as a JSON object string, "
                          "e.g. {\"city\": \"Berlin\"}")], True
        params.append(Param(
            str(pname), ptype, str(pname) in required, None,
            str(pschema.get("description") or "")[:100]))
    return params, False


def _build_arguments(args: dict, params: list[Param],
                     is_json: bool) -> dict:
    """Validated params -> the server's arguments object."""
    if is_json:
        raw = str(args.get("arguments") or "{}").strip() or "{}"
        try:
            value = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"arguments must be a JSON object: {exc}") \
                from exc
        if not isinstance(value, dict):
            raise ValueError("arguments must be a JSON object")
        return value
    out: dict = {}
    for p in params:
        value = args.get(p.name)
        if value is not None:
            out[p.name] = _coerce(value, p.type)
    return out


def _coerce(value, ptype: str):
    """Registry params arrive as strings more often than not; the
    server's schema says what they should be."""
    if ptype == "integer":
        try:
            return int(str(value))
        except (TypeError, ValueError):
            return value
    if ptype == "number":
        try:
            return float(str(value))
        except (TypeError, ValueError):
            return value
    if ptype == "boolean":
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    return value
