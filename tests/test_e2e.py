"""End to end: the whole appliance over real HTTP + WebSocket.

``build_app`` (the exact wiring ``lava serve --web`` runs — real
registry, real corpus, real web server, real duplex probe) with ONE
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
from lava.config import Config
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
    """One appliance per class; one WS connection per test."""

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
        self.assertFalse(hello["tts"])          # no piper on this host
        self.assertNotEqual(hello.get("duplex"), "server")

    def test_agentic_turn_over_the_wire(self):
        """ask → user → progress narration → two tool events → the
        composed answer; the file the loop wrote really exists."""
        self.ws.send_json({"type": "ask",
                           "question": "create hello.txt with hi from lava, "
                                       "then verify it",
                           "chat_id": "c1"})
        user = self.ws.wait_for(lambda e: e.get("type") == "user")
        self.assertEqual(user["via"], "chat")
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
        # the loop's tool ACTUALLY ran in the appliance's workspace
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

    # -- the honest degradations ------------------------------------------- #

    def test_duplex_without_audio_stack_declines_cleanly(self):
        self.ws.send_json({"type": "duplex_start", "chat_id": "c1"})
        event = self.ws.wait_for(
            lambda e: e.get("type") == "duplex_unavailable")
        self.assertIn("voice stack", event["reason"])

    def test_tts_endpoint_is_honest_without_piper(self):
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/tts?text=hello", timeout=5)
            self.fail("expected 503")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 503)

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
    """The full appliance WITH an MCP server configured: the agentic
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


class DuplexWireTest(unittest.TestCase):
    """The full-duplex wiring over the REAL websocket — the seam "Full
    Duplex mode is not fully connected to the UI" hides in: the
    browser's binary mic frames IN (opcode 0x2 -> session.feed), the
    streaming ASR events and the streamed answer audio BACK OUT. The
    audio stack is the tests' fakes (this host has no Silero/Groq/
    Piper), but the wire, the framing, the session and the state
    machine are the production ones — the exact path the browser's
    AudioWorklet rides."""

    @classmethod
    def setUpClass(cls):
        import threading

        from lava.config import Config
        from lava.web.duplex import DuplexServer
        from lava.web.events import EventBus
        from lava.web.server import WebServer
        from tests.fakes import FakeASR, FakeTTS, FakeVAD

        cls.tmp = tempfile.TemporaryDirectory()
        cls.bus = EventBus()
        cls.interrupted = []
        cls.started = threading.Event()
        cls.release = threading.Event()

        def ask(question, chat_id=None):
            cls.started.set()
            cls.release.wait(10)
            return {"type": "answer", "text": "One. Two. Three.",
                    "chat_id": chat_id}

        def interrupt():
            cls.interrupted.append(True)

        cls.tts = FakeTTS()
        stack = (FakeVAD(), FakeASR("what is up"), cls.tts)
        cls.duplex = DuplexServer(ask=ask, interrupt=interrupt, bus=cls.bus,
                                  config=Config(), stack=stack)
        cls.server = WebServer(
            cls.bus, host="127.0.0.1", port=0,
            hello=lambda: {"tts": True},     # the cli wiring's honest flag
            interrupt=interrupt, ask=ask, duplex=cls.duplex)
        cls.port = cls.server.start()
        cls._threading = threading

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        cls.tmp.cleanup()

    SPEECH = b"\x11" * 1024
    SILENCE = b"\x00" * 1024

    def _wait_json(self, predicate, timeout: float = 20.0):
        """wait_for that steps OVER binary audio frames — a streamed
        answer interleaves tts_chunk events with their WAV bytes, and
        a text-only reader dies on the second sentence."""
        import time
        deadline = time.monotonic() + timeout
        self.ws.sock.settimeout(max(0.1, min(5.0,
                                            deadline - time.monotonic())))
        while time.monotonic() < deadline:
            try:
                opcode, payload = self.ws.recv()
            except (TimeoutError, OSError):
                continue          # a quiet slice: keep waiting to deadline
            if opcode != 0x1:
                self.audio_frames += 1     # streamed TTS, counted not read
                continue
            event = json.loads(payload.decode("utf-8"))
            if predicate(event):
                return event
        raise AssertionError("no matching event in time")

    def _connect(self, vad):
        """A fresh connection + a primed VAD script + a live session."""
        self.audio_frames = 0
        self.duplex.vad = vad
        self.started.clear()
        self.release.clear()        # the previous test's release must not
        self.interrupted.clear()   # unblock THIS turn's ask early
        self.tts.synthesized.clear()   # the shared synth's log is per-test
        self.ws = WSClient(self.port)
        hello = self.ws.recv_json()
        self.assertEqual(hello.get("duplex"), "server",
                         "the host must announce the streaming stack")
        self.assertTrue(hello.get("tts"))
        self.ws.send_json({"type": "duplex_start", "chat_id": "d1"})
        ready = self._wait_json(lambda e: e.get("type") == "duplex_ready")
        self.assertEqual(ready["mode"], "server")
        return hello

    def tearDown(self):
        try:
            self.release.set()          # unblock any stranded ask
        except Exception:
            pass
        self.ws.close()

    def _say(self, speech=12, silence=25):
        for _ in range(speech):
            self.ws.send_bytes(self.SPEECH)
        for _ in range(silence):
            self.ws.send_bytes(self.SILENCE)

    def test_mic_frames_stream_asr_and_answer_audio(self):
        """Click-the-mic, over the wire: speech frames in -> a live
        partial -> the final -> the turn -> streamed answer audio back
        as binary frames -> listening again."""
        from tests.fakes import FakeVAD
        self._connect(FakeVAD(script=[True] * 12 + [False] * 40))
        self._say()
        partial = self._wait_json(
            lambda e: e.get("type") == "asr_partial")
        self.assertEqual(partial["text"], "what is up")
        final = self._wait_json(lambda e: e.get("type") == "asr_final")
        self.assertEqual(final["text"], "what is up")
        self.assertTrue(self.started.wait(5), "the turn never dispatched")
        self.release.set()
        chunk = self._wait_json(
            lambda e: e.get("type") == "tts_chunk" and e.get("seq") == 1)
        self.assertFalse(chunk.get("progress"))
        opcode, payload = self.ws.recv()      # the streamed sentence
        self.assertEqual(opcode, 2, "the answer audio must be BINARY")
        self.assertTrue(payload.startswith(b"RIFF"))
        self.audio_frames += 1
        # the whole answer streamed: a chunk per sentence, then done
        done = self._wait_json(lambda e: e.get("type") == "tts_done")
        self.assertGreaterEqual(done["seq"], 1)
        self._wait_json(lambda e: e.get("type") == "duplex_state"
                        and e.get("state") == "listening")
        self.assertEqual(self.audio_frames, done["seq"],
                         "one binary WAV per streamed sentence")
        # the turn rode the bus like any other (the mirror path)
        self.assertTrue(any(e.get("type") == "user"
                            and e.get("via") == "voice"
                            for e in self.bus.recent()))

    def test_sustained_speech_barges_in_over_the_wire(self):
        """Speech DURING the turn, over the wire: the interrupt fires,
        the barge_in event streams back, the client's transcript
        clears — and the answer the interrupted turn would have
        spoken never streams."""
        from tests.fakes import FakeVAD
        # the script counts exactly: _say pops 12 speech + 25 silence
        # (22 to the endpoint + 3 trailing), then the barge-in speaks
        self._connect(FakeVAD(script=[True] * 12 + [False] * 25
                             + [True] * 20 + [False] * 10))
        self._say()
        self.assertTrue(self.started.wait(5), "the turn never dispatched")
        self._wait_json(lambda e: e.get("type") == "duplex_state"
                        and e.get("state") == "turning")
        for _ in range(10):              # ~320 ms: past the confirm bar
            self.ws.send_bytes(self.SPEECH)
        self._wait_json(lambda e: e.get("type") == "barge_in")
        self.assertTrue(self.interrupted, "the turn was never interrupted")
        self.release.set()
        self._wait_json(lambda e: e.get("type") == "duplex_state"
                        and e.get("state") == "listening")
        # the interrupted turn's answer never speaks
        self.ws.drain(0.5)
        self.assertFalse(self.tts.synthesized,
                         "the barge-in'd turn still synthesized")
