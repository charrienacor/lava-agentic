"""MCP: discovery, first-class registration, calls, honest failures.

Exercised against a REAL stdio MCP server (``tests/fake_mcp_server.py``,
a true JSON-RPC subprocess — no mocks of the protocol itself).
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from lava.tools import build_registry
from lava.tools.mcp import MCPClient, MCPError
from lava.tools.registry import ToolRegistry

FAKE_SERVER = str(Path(__file__).resolve().parent / "fake_mcp_server.py")
FAKE_COMMAND = f"{sys.executable} {FAKE_SERVER}"


def registry_with_fake(*, probe_timeout: float = 15.0):
    registry = ToolRegistry()
    clients = None
    from lava.tools import mcp
    clients = mcp.attach(
        registry,
        SimpleNamespace(mcp_servers={"fake": FAKE_COMMAND},
                        _probe_timeout=probe_timeout))
    return registry, clients


class MCPClientTest(unittest.TestCase):
    def test_handshake_and_discovery(self):
        client = MCPClient("fake", FAKE_COMMAND)
        try:
            self.assertEqual(client.server_info["serverInfo"]["name"],
                             "fake-mcp")
            self.assertEqual({t["name"] for t in client.tools},
                             {"add", "echo", "notes_list", "boom"})
        finally:
            client.close()

    def test_call_roundtrip(self):
        client = MCPClient("fake", FAKE_COMMAND)
        try:
            self.assertEqual(client.call("add", {"a": 2, "b": 3}), "5")
            self.assertEqual(client.call("echo", {"text": "hey"}), "hey")
        finally:
            client.close()

    def test_tool_level_error_raises(self):
        client = MCPClient("fake", FAKE_COMMAND)
        try:
            with self.assertRaises(MCPError):
                client.call("boom", {})
        finally:
            client.close()

    def test_bad_command_is_an_mcp_error(self):
        with self.assertRaises(MCPError):
            MCPClient("nope", "definitely-not-a-real-binary-xyz")

    def test_hung_server_times_out(self):
        hung = f"{sys.executable} -c \"import time; time.sleep(120)\""
        with self.assertRaises(MCPError):
            MCPClient("hung", hung, init_timeout_s=2.0)


class MCPRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.registry, self.clients = registry_with_fake()

    def tearDown(self):
        from lava.tools import mcp
        for client in list(mcp._LIVE_CLIENTS):
            client.close()
        mcp._LIVE_CLIENTS.clear()

    def _run(self, name, args):
        tool = self.registry.get(name)
        self.assertIsNotNone(tool, f"{name} not registered")
        result = self.registry.run(name, args, _ctx())
        return result

    def test_mcp_tools_registered_first_class(self):
        names = self.registry.names()
        for expected in ("mcp_fake_add", "mcp_fake_echo",
                         "mcp_fake_notes_list", "mcp_list", "mcp_call"):
            self.assertIn(expected, names)
        add = self.registry.get("mcp_fake_add")
        self.assertEqual(add.group, "mcp")
        # the wrapper carries the real schema: two required integer params
        self.assertEqual([p.name for p in add.params], ["a", "b"])
        self.assertTrue(all(p.required for p in add.params))

    def test_wrapped_call_coerces_strings(self):
        result = self._run("mcp_fake_add", {"a": "2", "b": "3"})
        self.assertTrue(result.ok)
        self.assertIn("5", str(result.data["output"]))

    def test_wrapped_call_with_complex_schema(self):
        result = self._run("mcp_fake_notes_list",
                           {"arguments": '{"filter": {"tag": "ideas"}}'})
        self.assertTrue(result.ok)
        self.assertIn("ideas", result.data["output"])

    def test_generic_mcp_call(self):
        result = self._run("mcp_call",
                           {"server": "fake", "tool": "echo",
                            "args": '{"text": "generic", "upper": true}'})
        self.assertTrue(result.ok)
        self.assertEqual(result.data["output"], "GENERIC")

    def test_generic_mcp_list(self):
        result = self._run("mcp_list", {})
        self.assertTrue(result.ok)
        servers = result.data["servers"]
        self.assertEqual(servers[0]["name"], "fake")
        self.assertEqual({t["name"] for t in servers[0]["tools"]},
                         {"add", "echo", "notes_list", "boom"})

    def test_unknown_server_is_a_clean_value_error(self):
        result = self._run("mcp_call",
                           {"server": "ghost", "tool": "echo",
                            "args": "{}"})
        self.assertFalse(result.ok)

    def test_bad_arguments_json_is_a_clean_value_error(self):
        result = self._run("mcp_call",
                           {"server": "fake", "tool": "echo",
                            "args": "not json"})
        self.assertFalse(result.ok)
        self.assertIn("JSON", str(result.data.get("error")))

    def test_tool_error_wraps_as_failed_result(self):
        result = self._run("mcp_fake_boom", {})
        self.assertFalse(result.ok)

    def test_no_mcp_config_registers_nothing(self):
        registry = build_registry()          # no config: no mcp tools
        self.assertNotIn("mcp_list", registry.names())
        self.assertNotIn("mcp_call", registry.names())


def _ctx():
    import tempfile
    from lava.tools.registry import ToolContext
    workspace = Path(tempfile.mkdtemp())
    return ToolContext(workspace=workspace)


if __name__ == "__main__":
    unittest.main()
