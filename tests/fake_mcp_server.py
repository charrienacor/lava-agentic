#!/usr/bin/env python3
"""A tiny stdio MCP server for the test suite.

Speaks enough of the Model Context Protocol (JSON-RPC 2.0, one message
per line on stdin/stdout) to be a REAL server for lava's client:

* ``initialize`` → the handshake result, then it expects
  ``notifications/initialized``;
* ``tools/list`` → three tools: ``add`` (two required ints),
  ``echo`` (a string + an optional boolean flag), and ``notes_list``
  (a COMPLEX schema — nested objects — which lava must collapse into
  one ``arguments`` JSON param);
* ``tools/call`` → real results (``add`` sums, ``echo`` echoes, and
  ``boom`` answers ``isError`` — a tool-level failure the client must
  surface as a failed result, not a crash).

Run as ``python tests/fake_mcp_server.py``; it exits when stdin does.
"""

from __future__ import annotations

import json
import sys

SERVER_INFO = {"name": "fake-mcp", "version": "1.0"}

TOOLS = [
    {
        "name": "add",
        "description": "Add two integers",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "integer", "description": "left"},
                           "b": {"type": "integer", "description": "right"}},
            "required": ["a", "b"],
        },
    },
    {
        "name": "echo",
        "description": "Echo text back, optionally uppercased",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"},
                          "upper": {"type": "boolean"}},
            "required": ["text"],
        },
    },
    {
        "name": "notes_list",
        "description": "List notes matching a nested filter",
        "inputSchema": {
            "type": "object",
            "properties": {
                "filter": {
                    "type": "object",
                    "properties": {"tag": {"type": "string"}},
                },
            },
        },
    },
    {
        "name": "boom",
        "description": "Always fails with isError",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def reply(rid, result):
    sys.stdout.write(json.dumps(
        {"jsonrpc": "2.0", "id": rid, "result": result}) + "\n")
    sys.stdout.flush()


def error(rid, code, message):
    sys.stdout.write(json.dumps(
        {"jsonrpc": "2.0", "id": rid,
         "error": {"code": code, "message": message}}) + "\n")
    sys.stdout.flush()


def text_result(rid, text, is_error=False):
    body = {"content": [{"type": "text", "text": text}],
            "isError": is_error}
    reply(rid, body)


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue                     # chatter, not protocol
        rid = msg.get("id")
        method = msg.get("method", "")
        if method == "initialize":
            reply(rid, {"protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": SERVER_INFO})
        elif method == "tools/list":
            reply(rid, {"tools": TOOLS})
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "add":
                text_result(rid, str(int(args.get("a", 0))
                                     + int(args.get("b", 0))))
            elif name == "echo":
                text = str(args.get("text", ""))
                if args.get("upper"):
                    text = text.upper()
                text_result(rid, text)
            elif name == "notes_list":
                tag = ((args.get("filter") or {}).get("tag") or "all")
                text_result(rid, f"notes for {tag}: alpha, beta")
            elif name == "boom":
                text_result(rid, "the tool exploded", is_error=True)
            else:
                error(rid, -32602, f"unknown tool: {name}")
        elif method and rid is not None:
            error(rid, -32601, f"method not found: {method}")
        # notifications (no id): accepted silently


if __name__ == "__main__":
    main()
