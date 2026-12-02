"""The vision path — extract, then analyze.

The guide this implements: an agent that can LOOK at images —
describe them, read their text, answer questions about them — and
can get the images out of the documents that carry them, because
documents are containers:

* an office document (docx/pptx/xlsx) IS a zip archive with its
  media in a predictable folder (word/media/, ppt/media/, xl/media/)
  — read_file's images mode walks it (PDFs already worked);
* view_image is the eyes: one image (a file on disk, or a URL), one
  ask, answered by the VISION chain — llm.vlm_models in settings.yaml
  (LAVA_VLM_MODELS overrides; empty rides llm.models: no vision
  model name lives in the code);
* the gateway carries the image as an inlineData part (base64), the
  same chain mechanics as every other call;
* the default ask's WORDS live in prompts.yaml (view_image_prompt) —
  the no-hardcode proof rewords the key and the ask follows.
"""

from __future__ import annotations

import base64
import tempfile
import unittest
import unittest.mock
import zipfile
from pathlib import Path

from lava.agent import Agent
from lava.config import PROMPT_KEYS, Config, load_prompts
from lava.llm import LLMGateway, LLMUnavailable
from lava.tools import build_registry
from lava.tools.registry import ToolContext
from tests.fakes import FakeGateway
from tests.fake_gemini import FakeGemini

# a real 1x1 red PNG — magic bytes AND a decodable image, both
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDw"
    "AEhQGAhKmMIQAAAABJRU5ErkJggg==")


def make_zip(path: Path, media_dir: str, files: dict) -> Path:
    """A container the way the office formats lay one out: content
    xml plus the media folder, exactly as the guide maps it."""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(media_dir.rsplit("/", 1)[0] + "/content.xml",
                    "<doc/>")
        for name, data in files.items():
            zf.writestr(f"{media_dir}{name}", data)
    return path


class VisionFakeGateway(FakeGateway):
    """The scripted eyes: record the ask and the images, answer."""

    def __init__(self, text: str = "a single red pixel") -> None:
        super().__init__()
        self.vision_text = text
        self.saw: tuple[str, list] | None = None

    def vision(self, prompt, images, *, system="", max_tokens=2048):
        self.saw = (prompt, [(m, d) for m, d in images])
        return self.vision_text


class ZipExtractionTest(unittest.TestCase):
    """Documents are containers: the media folder comes out."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name) / "workspace"
        self.ws.mkdir()
        self.registry = build_registry()
        self.ctx = ToolContext(workspace=self.ws)

    def tearDown(self):
        self.tmp.cleanup()

    def _extract(self, doc: Path):
        return self.registry.run(
            "read_file", {"path": str(doc), "mode": "images"}, self.ctx)

    def test_docx_media_folder_comes_out(self):
        doc = make_zip(self.ws / "report.docx", "word/media/",
                       {"red.png": PNG, "chart.jpg": b"\xff\xd8\xff junk"})
        result = self._extract(doc)
        self.assertTrue(result.ok)
        self.assertEqual(result.data["count"], 2)
        saved = {Path(p).name: Path(p).read_bytes()
                 for p in result.data["images"]}
        self.assertEqual(saved["red.png"], PNG)
        self.assertEqual(saved["chart.jpg"], b"\xff\xd8\xff junk")

    def test_pptx_and_xlsx_have_their_own_media_folders(self):
        for name, media in (("deck.pptx", "ppt/media/"),
                            ("book.xlsx", "xl/media/")):
            with self.subTest(name=name):
                doc = make_zip(self.ws / name, media, {"red.png": PNG})
                result = self._extract(doc)
                self.assertTrue(result.ok)
                self.assertEqual(result.data["count"], 1)
                self.assertEqual(Path(result.data["images"][0]).name,
                                 "red.png")
                self.assertEqual(Path(result.data["images"][0])
                                 .read_bytes(), PNG)

    def test_non_image_media_is_skipped(self):
        doc = make_zip(self.ws / "report.docx", "word/media/",
                       {"red.png": PNG, "image1.emf": b"emf-bytes",
                        "notes.xml": b"<n/>"})
        result = self._extract(doc)
        self.assertTrue(result.ok)
        self.assertEqual(result.data["count"], 1)

    def test_other_formats_error_honestly(self):
        (self.ws / "plain.txt").write_text("hi", encoding="utf-8")
        result = self._extract(self.ws / "plain.txt")
        self.assertFalse(result.ok)
        self.assertIn("docx/pptx/xlsx", result.data["error"])


class ViewImageTest(unittest.TestCase):
    """One image, one ask, one answer — the eyes themselves."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name) / "workspace"
        self.ws.mkdir()
        (self.ws / "red.png").write_bytes(PNG)
        self.registry = build_registry()
        self.gw = VisionFakeGateway("A single red pixel.")

    def tearDown(self):
        self.tmp.cleanup()

    # module-level sentinel: "no gateway given" — distinct from an
    # explicit gateway=None, which must pass through as None
    _DEFAULT_GW = object()

    def _run(self, args: dict, gateway=_DEFAULT_GW):
        ctx_gateway = self.gw if gateway is ViewImageTest._DEFAULT_GW \
            else gateway
        ctx = ToolContext(workspace=self.ws, gateway=ctx_gateway)
        return self.registry.run("view_image", args, ctx)

    def test_describe_a_file_on_disk(self):
        result = self._run({"path": "red.png", "prompt": "what color?"})
        self.assertTrue(result.ok)
        self.assertEqual(result.data["mime"], "image/png")
        self.assertEqual(result.data["description"],
                         "A single red pixel.")
        # the ask and the exact bytes are what the model received
        self.assertEqual(self.gw.saw[0], "what color?")
        self.assertEqual(self.gw.saw[1], [("image/png", PNG)])

    def test_default_ask_comes_from_prompts_yaml(self):
        """THE no-hardcode proof: the default ask's words are the
        file's words — reword the key and the ask follows."""
        result = self._run({"path": "red.png"})
        self.assertTrue(result.ok)
        self.assertEqual(self.gw.saw[0],
                         load_prompts()["view_image_prompt"].strip())
        with unittest.mock.patch(
                "lava.tools.files.load_prompts",
                return_value={"view_image_prompt":
                              "WORDS OF THE FILE ({})"}):
            result = self._run({"path": "red.png"})
        self.assertEqual(self.gw.saw[0], "WORDS OF THE FILE ({})")

    def test_a_url_is_fetched_then_viewed(self):
        with unittest.mock.patch(
                "lava.tools.web._http_get",
                return_value=(PNG, "image/png; charset=binary")):
            result = self._run({"url": "https://example.com/red.png"})
        self.assertTrue(result.ok)
        self.assertEqual(result.data["source"],
                         "https://example.com/red.png")
        self.assertEqual(self.gw.saw[1], [("image/png", PNG)])

    def test_content_type_hint_wins_when_sniffing_cant(self):
        exotic = b"exotic-bytes-with-no-known-magic"
        with unittest.mock.patch(
                "lava.tools.web._http_get",
                return_value=(exotic, "image/heic")):
            result = self._run({"url": "https://example.com/pic.heic"})
        self.assertTrue(result.ok)
        self.assertEqual(self.gw.saw[1], [("image/heic", exotic)])

    def test_exactly_one_of_path_or_url(self):
        self.assertFalse(self._run({}).ok)
        self.assertFalse(self._run({"path": "red.png",
                                    "url": "https://x/y.png"}).ok)

    def test_no_gateway_is_an_honest_error(self):
        result = self._run({"path": "red.png"}, gateway=None)
        self.assertFalse(result.ok)
        self.assertIn("vision model is not configured", result.summary)

    def test_oversized_image_is_refused_with_the_cap_named(self):
        big = PNG + b"\x00" * (12_000_001 - len(PNG))
        (self.ws / "big.png").write_bytes(big)
        result = self._run({"path": "big.png"})
        self.assertFalse(result.ok)
        self.assertIn("too large to view inline", result.summary)

    def test_not_an_image_is_named_honestly(self):
        (self.ws / "note.txt").write_text("hello", encoding="utf-8")
        result = self._run({"path": "note.txt"})
        self.assertFalse(result.ok)
        self.assertIn("not a recognizable image", result.summary)

    def test_a_dead_vision_chain_is_contained(self):
        class Dead(VisionFakeGateway):
            def vision(self, prompt, images, **kw):
                raise LLMUnavailable("vision-a: HTTP 503; "
                                     "vision-b: timed out")
        result = self._run({"path": "red.png"}, gateway=Dead())
        self.assertFalse(result.ok)
        self.assertIn("vision chain failed: vision-a: HTTP 503",
                      result.summary)


class VisionGatewayTest(unittest.TestCase):
    """llm.py's vision call: the wire format and the chain."""

    @classmethod
    def setUpClass(cls):
        cls.fake = FakeGemini()

    @classmethod
    def tearDownClass(cls):
        cls.fake.close()

    def setUp(self):
        self.fake.reset()

    def test_the_request_carries_the_image_inline(self):
        self.fake.reply("It is red.")
        config = Config(llm_api_key="test-key",
                        llm_api_url=self.fake.url_template,
                        llm_models=("text-model",),
                        llm_vlm_models=("vision-model",))
        gateway = LLMGateway(config)
        out = gateway.vision("what is it?", [("image/png", PNG)])
        self.assertEqual(out, "It is red.")
        body = self.fake.requests[-1]
        parts = body["contents"][0]["parts"]
        self.assertEqual(parts[0], {"text": "what is it?"})
        self.assertEqual(
            parts[1]["inlineData"]["mimeType"], "image/png")
        self.assertEqual(
            base64.b64decode(parts[1]["inlineData"]["data"]), PNG)

    def test_vision_rides_the_vision_chain_not_the_text_chain(self):
        config = Config(llm_api_key="k", llm_models=("text-m",),
                        llm_vlm_models=("vision-m",))
        gateway = LLMGateway(config)
        seen: list[str] = []
        with unittest.mock.patch.object(
                gateway, "_call",
                side_effect=lambda model, *a, **k:
                    seen.append(model) or "ok"):
            self.assertEqual(gateway.vision("ask",
                                            [("image/png", b"x")]),
                             "ok")
        self.assertEqual(seen, ["vision-m"])
        # and an empty vision chain rides the text chain
        config2 = Config(llm_api_key="k", llm_models=("text-m",))
        gateway2 = LLMGateway(config2)
        seen2: list[str] = []
        with unittest.mock.patch.object(
                gateway2, "_call",
                side_effect=lambda model, *a, **k:
                    seen2.append(model) or "ok"):
            gateway2.vision("ask", [("image/png", b"x")])
        self.assertEqual(seen2, ["text-m"])

    def test_the_prompt_key_is_validated_at_boot(self):
        self.assertIn("view_image_prompt", PROMPT_KEYS)
        self.assertTrue(load_prompts()["view_image_prompt"].strip())


class ExtractThenAnalyzeLoopTest(unittest.TestCase):
    """The whole guide in one turn: pull the image out of the
    document, then look at it — the loop's own tool chain."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name) / "workspace"
        self.ws.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_loop_extracts_then_analyzes(self):
        make_zip(self.ws / "report.docx", "word/media/", {"red.png": PNG})
        gateway = VisionFakeGateway("A single red pixel on white.")

        class LoopGateway(VisionFakeGateway):
            """The scripted loop eyes: the chat decisions in order."""

            def __init__(self):
                super().__init__()
                self.replies = [
                    '{"thought": "Pulling the picture out.", '
                    '"tool": "read_file", '
                    '"args": {"path": "report.docx", '
                    '"mode": "images"}}',
                    '{"thought": "Looking at the picture.", '
                    '"tool": "view_image", '
                    '"args": {"path": "media/report/red.png", '
                    '"prompt": "what color is it?"}}',
                    '{"answer": "The picture is a single red pixel '
                    'on white."}',
                ]

            def chat(self, messages, **kw):
                return self.replies.pop(0)

        from lava.web.events import EventBus
        agent = Agent(build_registry(), EventBus(), None,
                      workspace=self.ws, gateway=LoopGateway())
        answer = agent.ask("what does the picture in report.docx show",
                           "c1")
        self.assertEqual(answer["planner"], "agentic")
        self.assertEqual(
            [t["name"] for t in answer["tools"]],
            ["read_file", "view_image"])
        self.assertTrue(all(t["status"] == "done"
                            for t in answer["tools"]))
        self.assertEqual(answer["text"],
                         "The picture is a single red pixel on white.")
        # the eyes received the extracted bytes, not the container
        self.assertEqual(agent.gateway.saw[0], "what color is it?")
        self.assertEqual(agent.gateway.saw[1], [("image/png", PNG)])


if __name__ == "__main__":
    unittest.main()
