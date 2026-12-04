"""End to end: the whole app over real HTTP + WebSocket.

``build_app`` (the exact wiring ``lava serve --web`` runs — real
registry, real corpus, real web server) with ONE
substitution: the LLM endpoint is a local fake speaking Gemini's wire
format, scripted per test. What rides the wire is the real thing —
the handshake, the ask, the live tool and progress events, the
answer, the interrupt, uploads and ingestion, the sources listing.
"""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from lava.cli import build_app
from lava.config import Config, load_prompts
from tests.fake_gemini import FakeGemini
from tests.wsclient import WSClient

WRITE_STEP = ('{"thought": "Writing the file.", "tool": "write_file", '
             '"args": {"path": "hello.txt", "content": "hi from lava"}}')
READ_STEP = ('{"thought": "Reading it back to verify.", "tool": "bash", '
             '"args": {"command": "cat hello.txt"}}')
SLOW_STEP = ('{"thought": "Starting something slow.", "tool": "bash", '
             '"args": {"command": "sleep 12"}}')
SEND_STEP = ('{"thought": "Shipping the file over.", "tool": "send_file", '
             '"args": {"path": "hello.txt"}}')


def responder(body: dict) -> str:
    """A scripted 'model': reads the conversation lava sent — the
    question and how many observations came back — and answers with the
    next decision."""
    texts = [p.get("text", "") for c in body.get("contents", [])
             for p in c.get("parts", [])]
    obs = sum(1 for t in texts if t.startswith("OBSERVATION"))
    question = ""
    for t in texts:
        if t.startswith("NEW REQUEST: "):
            question = t[len("NEW REQUEST: "):].lower()
    if "slow" in question:
        return SLOW_STEP
    if "ship" in question or "send" in question:
        if obs == 0:
            return WRITE_STEP
        return SEND_STEP
    if "create" in question or "write" in question:
        if obs == 0:
            return WRITE_STEP
        if obs == 1:
            return READ_STEP
        return '{"answer": "Done — the file says hi from lava."}'
    if "what did" in question:
        return '{"answer": "It said: hi from lava."}'
    return '{"answer": "understood"}'


class E2ETest(unittest.TestCase):
    """One app per class; one WS connection per test."""

    @classmethod
    def setUpClass(cls):
        cls.fake = FakeGemini()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.tmp.name)
        config = Config(llm_api_key="test-key",
                        llm_api_url=cls.fake.url_template)
        cls.server, cls.agent = build_app(cls.data, "127.0.0.1", 0,
                                          config=config)
        cls.port = cls.server.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        cls.fake.close()
        cls.tmp.cleanup()

    def setUp(self):
        self.fake.reset()
        for _ in range(40):                # the scripted model, refilled
            self.fake.replies.put(responder)
        self.ws = WSClient(self.port)
        hello = self.ws.recv_json()
        self.assertEqual(hello["type"], "hello")
        self.hello = hello
        self.ws.drain(0.4)     # the bus replays earlier tests' history

    def tearDown(self):
        self.ws.close()

    # -- the ask flow ----------------------------------------------------- #

    def test_hello_announces_the_agentic_stack(self):
        hello = self.hello
        self.assertEqual(hello["planner"], "agentic")
        self.assertGreaterEqual(len(hello["tools"]), 18)
        self.assertIn("bash", hello["tools"])
        # the greeting is prompts.yaml's, read per connect — the wire
        # carries the file's sentence, never a string baked into the
        # Python (the mtime cache means an edit reaches the next tab)
        self.assertEqual(hello["greeting"], load_prompts()["greeting"])

    def test_agentic_turn_over_the_wire(self):
        """ask → user → progress narration → two tool events → the
        composed answer; the file the loop wrote really exists."""
        self.ws.send_json({"type": "ask",
                           "question": "create hello.txt with hi from lava, "
                                       "then verify it",
                           "chat_id": "c1"})
        user = self.ws.wait_for(lambda e: e.get("type") == "user")
        self.assertIn("hello", user["text"])
        progress = self.ws.wait_for(
            lambda e: e.get("type") == "agent_progress")
        self.assertIn("Writing", progress["text"])
        tool = self.ws.wait_for(
            lambda e: e.get("type") == "tool"
            and e.get("name") == "write_file"
            and e.get("status") == "done")
        self.assertIn("hello", tool["summary"].lower())
        self.ws.wait_for(
            lambda e: e.get("type") == "tool" and e.get("name") == "bash"
            and e.get("status") == "done")
        answer = self.ws.wait_for(lambda e: e.get("type") == "answer")
        self.assertEqual(answer["planner"], "agentic")
        self.assertEqual(answer["text"],
                         "Done — the file says hi from lava.")
        self.assertEqual(len(answer["tools"]), 2)
        self.assertEqual([t["name"] for t in answer["tools"]],
                         ["write_file", "bash"])
        # the loop's tool ACTUALLY ran in the app's workspace
        self.assertTrue((self.data / "workspace" / "hello.txt")
                        .read_text().startswith("hi from lava"))

    def test_follow_up_resolves_over_history(self):
        self.ws.send_json({"type": "ask",
                           "question": "create hello.txt with hi from lava, "
                                       "then verify it",
                           "chat_id": "c1"})
        self.ws.wait_for(lambda e: e.get("type") == "answer")
        # the follow-up: no tools needed, the history carries the file
        self.ws.send_json({"type": "ask",
                           "question": "what did the file say?",
                           "chat_id": "c1"})
        answer = self.ws.wait_for(lambda e: e.get("type") == "answer")
        self.assertEqual(answer["text"], "It said: hi from lava.")
        self.assertEqual(answer["tools"], [])
        # the model really saw the earlier dialogue in its context
        texts = [p.get("text", "") for c in
                 self.fake.requests[-1].get("contents", [])
                 for p in c.get("parts", [])]
        self.assertTrue(any("create hello.txt" in t for t in texts))

    def test_interrupt_cuts_a_running_turn(self):
        self.ws.send_json({"type": "ask",
                           "question": "run something slow", "chat_id": "c1"})
        run = self.ws.wait_for(
            lambda e: e.get("type") == "tool" and e.get("status") == "run")
        self.assertEqual(run["name"], "bash")
        self.ws.send_json({"type": "interrupt"})
        cut = self.ws.wait_for(lambda e: e.get("type") == "interrupted",
                               timeout=15)
        self.assertEqual(cut.get("chat_id"), "c1")

    def test_stop_before_the_turn_starts_still_cuts_it(self):
        """The chatbox Stop must stop the turn even when the response
        hasn't started generating: the click rides the socket right
        behind the ask — no waiting for a tool event, before the
        model's first word — and the turn still ends interrupted. The
        cancel event is born at DISPATCH, before the worker thread
        exists, so the click can never race past the handoff (it used
        to be dropped there, and the turn ran to completion)."""
        self.ws.send_json({"type": "ask",
                           "question": "run something slow", "chat_id": "c9"})
        self.ws.send_json({"type": "interrupt"})   # the immediate click
        cut = self.ws.wait_for(lambda e: e.get("type") == "interrupted",
                               timeout=15)
        self.assertEqual(cut.get("chat_id"), "c9")
        # and the turn is dead: no answer event follows the cut
        with self.assertRaises(AssertionError):
            self.ws.wait_for(lambda e: e.get("type") == "answer",
                             timeout=1.5)

    def test_a_greeting_reaches_the_model_with_no_name_to_volunteer(self):
        """The author's name is gated to identity asks, on the wire:
        "hi there" is small talk the loop answers itself, and the
        system prompt sent with it carries NO author (a name riding
        every prompt gets volunteered at every hello); "who built
        you" ASKED, so its prompt carries the name — from the
        packaging, never hardcoded here."""
        from lava import about

        self.ws.send_json({"type": "ask", "question": "hi there",
                           "chat_id": "c5"})
        self.ws.wait_for(lambda e: e.get("type") == "answer")
        system = self.fake.requests[-1]["systemInstruction"]["parts"][0]["text"]
        self.assertNotIn(about.author(), system)
        self.assertNotIn("created by", system)

        self.ws.send_json({"type": "ask", "question": "who built you",
                           "chat_id": "c5"})
        self.ws.wait_for(lambda e: e.get("type") == "answer")
        system = self.fake.requests[-1]["systemInstruction"]["parts"][0]["text"]
        self.assertIn(f"You were created by {about.author()}", system)

    def test_markup_rules_are_served_as_data(self):
        """The chat's rich-text rules ride /markup.json — data the
        page's generic engine renders, never rules written in the JS.
        Over real HTTP, byte-for-byte what the loader loaded from
        config/markup.yaml, and a rule that can actually render."""
        import json as _json
        from lava.config import load_markup
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/markup.json",
                timeout=5) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(r.headers.get("Content-Type"),
                             "application/json")
            served = _json.loads(r.read().decode("utf-8"))
        self.assertEqual(served, load_markup())
        rules = served["rules"]
        self.assertTrue(rules, "the app ships markup rules")
        self.assertTrue(any(r["name"] == "bold" and r["tag"] == "strong"
                            for r in rules))
        # and the page the browser loads actually loads the engine
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/", timeout=5) as r:
            page = r.read().decode("utf-8")
        self.assertIn("markup.js", page)

    def test_send_file_offer_lands_as_a_download_card(self):
        self.ws.send_json({"type": "ask",
                           "question": "ship the file over", "chat_id": "c1"})
        offer = self.ws.wait_for(lambda e: e.get("type") == "file_offer")
        self.assertEqual(offer["name"], "hello.txt")
        self.assertIn("/files/", offer["url"])
        # and the token resolves over real HTTP
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}{offer['url']}",
                timeout=5) as r:
            self.assertEqual(r.status, 200)
            self.assertIn(b"hi from lava", r.read())

    # -- the sources pipeline ---------------------------------------------- #

    def test_healthz(self):
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/healthz", timeout=5) as r:
            self.assertEqual(json.loads(r.read()), {"ok": True})

    def test_static_index(self):
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/", timeout=5) as r:
            body = r.read().decode("utf-8")
            self.assertIn("lava", body.lower())
        with open(Path(__file__).resolve().parents[1]
                  / "src/lava/web/static/lava.css") as fh:
            self.assertIn("agent-progress", fh.read())

    def test_upload_ingest_sources_roundtrip(self):
        boundary = "lavaunittest"
        content = b"The revenue for Q3 was 42 million dollars.\n"
        body = (f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; '
                'filename="note.txt"\r\n'
                "Content-Type: text/plain\r\n"
                "\r\n").encode("utf-8") + content + \
            f"\r\n--{boundary}--\r\n".encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/upload?chat=c2", data=body,
            headers={"Content-Type":
                     f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertTrue(json.loads(r.read())["ok"])
        # the corpus indexes it on request…
        self.ws.send_json({"type": "ingest", "file": "note.txt",
                           "chat_id": "c2"})
        done = self.ws.wait_for(
            lambda e: e.get("type") == "ingest_done"
            and e.get("chat_id") == "c2", timeout=30)
        self.assertGreater(done["chunks"], 0)
        # …and the sources endpoint tells the truth
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/sources?chat=c2",
                timeout=5) as r:
            sources = json.loads(r.read())["sources"]
        self.assertTrue(any(s["file"] == "note.txt" for s in sources))
        # chat scoping: c1's listing does not include c2's file
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/sources?chat=c1",
                timeout=5) as r:
            self.assertFalse(any(s["file"] == "note.txt" for s in
                                 json.loads(r.read())["sources"]))


if __name__ == "__main__":
    unittest.main()


class MCPAppTest(unittest.TestCase):
    """The full app WITH an MCP server configured: the agentic
    loop plans an MCP tool call end to end — discovery at boot,
    first-class registration, the call, the observation, the answer."""

    @classmethod
    def setUpClass(cls):
        import sys
        cls.fake = FakeGemini()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.tmp.name)
        server = str(Path(__file__).resolve().parent / "fake_mcp_server.py")
        config = Config(llm_api_key="test-key",
                        llm_api_url=cls.fake.url_template,
                        mcp_servers={"fake": f"{sys.executable} {server}"})
        cls.server, cls.agent = build_app(cls.data, "127.0.0.1", 0,
                                          config=config)
        cls.port = cls.server.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        cls.fake.close()
        cls.tmp.cleanup()

    def setUp(self):
        self.fake.reset()

        def responder(body: dict) -> str:
            texts = [p.get("text", "") for c in body.get("contents", [])
                     for p in c.get("parts", [])]
            obs = sum(1 for t in texts if t.startswith("OBSERVATION"))
            if obs == 0:
                return ('{"thought": "Adding it up.", "tool": '
                        '"mcp_fake_add", "args": {"a": 2, "b": 3}}')
            return '{"answer": "The sum is 5."}'

        for _ in range(10):
            self.fake.replies.put(responder)
        self.ws = WSClient(self.port)
        hello = self.ws.recv_json()
        self.assertEqual(hello["type"], "hello")
        self.assertIn("mcp_fake_add", hello["tools"])
        self.assertIn("mcp_call", hello["tools"])
        self.ws.drain(0.3)

    def tearDown(self):
        self.ws.close()

    def test_mcp_tool_called_by_the_loop_end_to_end(self):
        self.ws.send_json({"type": "ask",
                           "question": "add two and three with the fake "
                                       "calculator", "chat_id": "m1"})
        tool = self.ws.wait_for(
            lambda e: e.get("type") == "tool"
            and e.get("name") == "mcp_fake_add"
            and e.get("status") == "done")
        self.assertIn("5", tool["summary"])
        answer = self.ws.wait_for(lambda e: e.get("type") == "answer")
        self.assertEqual(answer["text"], "The sum is 5.")
        self.assertEqual(answer["planner"], "agentic")
        self.assertEqual(len(answer["tools"]), 1)


class StopBeforeStartTest(unittest.TestCase):
    """The Stop that beat the turn's start, deterministically: the ask
    is dispatched, the click lands while the worker thread has not yet
    begun the turn — and the turn is still cut. The cancel event is
    BORN at dispatch (on the web thread, before the worker exists), so
    the click always has something to set; the turn adopts that same
    object, already set, and ends before it plans a single call."""

    @classmethod
    def setUpClass(cls):
        import threading

        from lava.web.events import EventBus
        from lava.web.server import WebServer

        cls.tmp = tempfile.TemporaryDirectory()
        cls.bus = EventBus()
        cls.cancels = []
        cls.interrupted = []

        def ask(question, chat_id=None, cancel=None):
            cls.cancels.append(cancel)
            # the turn runs until its Stop lands on the event — the
            # one the web thread set at dispatch (pre-start) or while
            # we wait (live): one object, every path
            stopped = cancel is not None and cancel.wait(10)
            return ({"type": "interrupted", "chat_id": chat_id} if stopped
                    else {"type": "answer", "text": "never stopped",
                          "chat_id": chat_id})

        def interrupt():
            cls.interrupted.append(True)

        cls.server = WebServer(cls.bus, host="127.0.0.1", port=0,
                               hello=lambda: {},
                               interrupt=interrupt, ask=ask)
        cls.port = cls.server.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        cls.tmp.cleanup()

    def setUp(self):
        self.ws = WSClient(self.port)
        self.assertEqual(self.ws.recv_json()["type"], "hello")
        self.ws.drain(0.4)

    def tearDown(self):
        self.ws.close()

    def test_the_click_that_beats_the_turn_still_cuts_it(self):
        self.ws.send_json({"type": "ask", "question": "anything",
                           "chat_id": "c1"})
        self.ws.send_json({"type": "interrupt"})   # immediately — the
        # click does not wait for any tool or progress event first
        cut = self.ws.wait_for(lambda e: e.get("type") == "interrupted")
        self.assertEqual(cut.get("chat_id"), "c1")
        # the turn's own event was set — before the turn started or
        # while it waited, the same object either way — and the agent
        # bridge was fired as well (the live-turn cut, belt and braces)
        self.assertEqual(len(self.cancels), 1)
        self.assertTrue(self.cancels[0].is_set(),
                        "the click never reached the turn's event")
        self.assertEqual(self.interrupted, [True])
