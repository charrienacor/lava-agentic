"""CloudASR — the cloud-only transcriber (Groq multipart, Gemini
inline), exercised against a local fake endpoint speaking the same
wire formats as the real APIs. No network, no keys, no local models —
the same code paths the real Groq/Gemini endpoints drive."""

from __future__ import annotations

import base64
import json
import queue
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from lava.config import Config
from lava.voice import CloudASR

WAV = (b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
       b"\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00")
# a tiny valid WAV header — the transcriber only ships it along


class FakeASRCloud:
    """Both cloud transcription endpoints on 127.0.0.1:<ephemeral>:
    Groq's multipart ``/audio/transcriptions`` and Gemini's JSON
    ``:generateContent``. Replies are scripted per request — a dict
    payload (a 200), or an int (that HTTP status, a failure) — and
    every request is recorded (path, auth headers, raw body) so the
    tests can assert on the exact bytes the client sent."""

    def __init__(self) -> None:
        self.replies: queue.Queue = queue.Queue()
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        handler = self._make_handler()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self._server.serve_forever,
                                       daemon=True)
        self.thread.start()
        self.port = self._server.server_address[1]

    @property
    def groq_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/openai/v1/audio/transcriptions"

    @property
    def gemini_url_template(self) -> str:
        return (f"http://127.0.0.1:{self.port}/v1beta/models/"
                f"{{model}}:generateContent")

    def reply(self, payload) -> None:
        self.replies.put(payload)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):      # quiet under tests
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                with outer._lock:
                    outer.requests.append({
                        "path": self.path,
                        "authorization": self.headers.get("Authorization"),
                        "api_key": self.headers.get("x-goog-api-key"),
                        "content_type": self.headers.get("Content-Type"),
                        "body": body})
                try:
                    reply = outer.replies.get_nowait()
                except queue.Empty:
                    reply = 500
                if isinstance(reply, int):     # fail with this status
                    self.send_response(reply)
                    self.end_headers()
                    self.wfile.write(b'{"error": "fake"}')
                    return
                data = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler


def groq_config(fake: FakeASRCloud, **over) -> Config:
    """A config that routes Groq at the fake (no Gemini key)."""
    cfg = dict(groq_key="gsk-test", llm_api_key="",
               asr_model="whisper-large-v3-turbo",
               asr_url=fake.groq_url,
               asr_gemini_url=fake.gemini_url_template)
    cfg.update(over)
    return Config(**cfg)


def gemini_config(fake: FakeASRCloud, **over) -> Config:
    """A config that routes Gemini at the fake (no Groq key)."""
    cfg = dict(groq_key="", llm_api_key="gem-test",
               asr_gemini_model="gemini-2.5-flash",
               asr_url=fake.groq_url,
               asr_gemini_url=fake.gemini_url_template)
    cfg.update(over)
    return Config(**cfg)


class CloudASRTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeASRCloud()

    def tearDown(self):
        self.fake.close()

    # -- Groq: the multipart upload --------------------------------- #

    def test_groq_multipart_upload_and_transcript(self):
        self.fake.reply({"text": "hello lava"})
        asr = CloudASR(groq_config(self.fake))
        self.assertTrue(asr.available)
        self.assertEqual(asr.transcribe(WAV), "hello lava")
        req = self.fake.requests[-1]
        self.assertIn("/audio/transcriptions", req["path"])
        self.assertEqual(req["authorization"], "Bearer gsk-test")
        self.assertIn("multipart/form-data", req["content_type"])
        self.assertIn(b'name="model"\r\n\r\nwhisper-large-v3-turbo',
                      req["body"])
        self.assertIn(WAV, req["body"])          # the WAV rides the form
        self.assertEqual(asr.label, "groq whisper-large-v3-turbo")

    # -- Gemini: the inline audio ------------------------------------ #

    def test_gemini_inline_audio_transcript(self):
        self.fake.reply({"candidates": [
            {"content": {"parts": [{"text": "hello from gemini"}]}}]})
        asr = CloudASR(gemini_config(self.fake))
        self.assertTrue(asr.available)
        self.assertEqual(asr.transcribe(WAV), "hello from gemini")
        req = self.fake.requests[-1]
        self.assertIn("/models/gemini-2.5-flash:generateContent",
                      req["path"])
        self.assertEqual(req["api_key"], "gem-test")
        body = json.loads(req["body"])
        part = body["contents"][0]["parts"][1]
        self.assertEqual(part["inline_data"]["mime_type"], "audio/wav")
        self.assertEqual(base64.b64decode(part["inline_data"]["data"]), WAV)
        self.assertEqual(asr.label, "gemini gemini-2.5-flash")

    # -- provider choice --------------------------------------------- #

    def test_groq_wins_when_both_keys_present(self):
        self.fake.reply({"text": "groq it"})
        asr = CloudASR(gemini_config(self.fake, groq_key="gsk-test"))
        self.assertEqual(asr.transcribe(WAV), "groq it")
        self.assertIn("/audio/transcriptions",
                      self.fake.requests[-1]["path"])

    def test_provider_pin_selects_gemini(self):
        self.fake.reply({"candidates": [
            {"content": {"parts": [{"text": "pinned"}]}}]})
        asr = CloudASR(groq_config(self.fake, llm_api_key="gem-test",
                                   asr_provider="gemini"))
        self.assertEqual(asr.transcribe(WAV), "pinned")
        self.assertIn(":generateContent", self.fake.requests[-1]["path"])

    def test_env_pin_without_its_key_is_unavailable(self):
        with patch.dict("os.environ", {"LAVA_ASR_PROVIDER": "groq"}):
            asr = CloudASR(gemini_config(self.fake))
        self.assertFalse(asr.available)     # pinned groq, no groq key
        self.assertEqual(asr.transcribe(WAV), "")
        self.assertEqual(self.fake.requests, [])

    def test_no_keys_is_unavailable(self):
        asr = CloudASR(Config(groq_key="", llm_api_key=""))
        self.assertFalse(asr.available)
        self.assertEqual(asr.transcribe(WAV), "")

    # -- from_env: where the keys come from --------------------------- #

    def test_from_env_resolves_the_groq_key(self):
        with patch.dict("os.environ", {"GROQ_API_KEY": "gsk-env",
                                       "LAVA_DOTENV": "off"}):
            self.assertEqual(Config.from_env().groq_key, "gsk-env")

    def test_from_env_groq_key_alias(self):
        with patch.dict("os.environ", {"LAVA_GROQ_KEY": "gsk-alias",
                                       "LAVA_DOTENV": "off"}):
            self.assertEqual(Config.from_env().groq_key, "gsk-alias")

    def test_from_env_without_keys_resolves_empty(self):
        # regression: the alias must never leak the literal key NAME as
        # a value (a bogus key would pass availability and 401 at use)
        with patch.dict("os.environ", {"LAVA_DOTENV": "off"}, clear=True):
            config = Config.from_env()
        self.assertEqual(config.groq_key, "")
        self.assertEqual(config.llm_api_key, "")

    # -- failures: one retry, then silence ---------------------------- #

    def test_server_error_retries_once(self):
        self.fake.reply(500)
        self.fake.reply({"text": "second try"})
        asr = CloudASR(groq_config(self.fake))
        self.assertEqual(asr.transcribe(WAV), "second try")
        self.assertEqual(len(self.fake.requests), 2)

    def test_client_error_fails_fast(self):
        self.fake.reply(401)
        asr = CloudASR(groq_config(self.fake))
        self.assertEqual(asr.transcribe(WAV), "")
        self.assertEqual(len(self.fake.requests), 1)   # a 401 never retries

    def test_rate_limit_retries_once(self):
        """429 is a blip like a 5xx (a shared quota, a burst of
        partials), not an auth failure like a 401 — the retry serves."""
        self.fake.reply(429)
        self.fake.reply({"text": "after the limit"})
        asr = CloudASR(groq_config(self.fake))
        self.assertEqual(asr.transcribe(WAV), "after the limit")
        self.assertEqual(len(self.fake.requests), 2)

    def test_gemini_blocked_reply_is_silence(self):
        self.fake.reply({"candidates": []})
        asr = CloudASR(gemini_config(self.fake))
        self.assertEqual(asr.transcribe(WAV), "")      # not a crash


if __name__ == "__main__":
    unittest.main()
