"""The author — read from the package's OWN metadata, never written in
the code. pyproject.toml is the single source of truth; these tests
prove the whole chain reads it:

* ``about.author()`` (and ``lava.__author__``, which delegates) names
  exactly what the packaging says — verified by parsing pyproject.toml
  IN THE TEST, not by a name copied into it;
* every answer built on the author — the meta answer's "created by"
  line, the agentic system prompt's identity fact — follows the
  metadata: point the reader at DIFFERENT metadata and every answer
  changes with it (the no-hardcode proof);
* the reader's two routes agree (tomllib and the 3.10 line reader), and
  email-shaped author fields clean to the name alone;
* the related identity shapes ("who is your creator", "who developed
  you") triage as meta — they answer from metadata, not from a store.
"""

from __future__ import annotations

import tempfile
import tomllib
import unittest
import unittest.mock
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import lava.about as about
from lava import __version__  # noqa: F401  (package import side effects)
from lava.agent import _SELF_RE, _is_meta, _meta_answer
from lava.tools import build_registry
from lava.web.events import EventBus

_ROOT = Path(__file__).resolve().parents[1]


def _pyproject_author() -> str:
    """The author straight from the packaging — the test's own read,
    independent of the code under test."""
    with (_ROOT / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)["project"]
    for entry in project.get("authors") or []:
        if isinstance(entry, dict) and entry.get("name"):
            return entry["name"].strip()
    return ""


ALT_PYPROJECT = """\
[project]
name = "lava"
version = "0.2.0"
authors = [{ name = "Somebody Else Entirely" }]
"""


@contextmanager
def metadata_pointing_at(pyproject_text: str):
    """Point the reader at different packaging: the installed route is
    stubbed out and the checkout route reads the given text instead."""
    before = about._PYPROJECT
    with tempfile.TemporaryDirectory() as tmp:
        alt = Path(tmp) / "pyproject.toml"
        alt.write_text(pyproject_text, encoding="utf-8")
        about._PYPROJECT = alt
        about.author.cache_clear()
        try:
            with unittest.mock.patch.object(
                    about, "_from_installed_metadata",
                    return_value=""):
                yield
        finally:
            about._PYPROJECT = before
            about.author.cache_clear()


class AboutAuthorTest(unittest.TestCase):
    """The reader: whatever the packaging says, and nothing else."""

    def test_author_is_what_the_packaging_says(self):
        # the test parses pyproject.toml itself — a chain check, not a
        # copied string: change the packaging, this still passes
        self.assertEqual(about.author(), _pyproject_author())
        self.assertTrue(about.author())      # the packaging names one

    def test_dunder_author_delegates_to_the_same_read(self):
        import lava
        self.assertEqual(lava.__author__, about.author())

    def test_the_author_follows_the_metadata_not_the_code(self):
        """THE no-hardcode proof: different packaging, different author
        — the code has no name of its own to fall back on."""
        with metadata_pointing_at(ALT_PYPROJECT):
            self.assertEqual(about.author(), "Somebody Else Entirely")
            import lava
            self.assertEqual(lava.__author__, "Somebody Else Entirely")

    def test_no_author_named_is_no_author_claimed(self):
        with metadata_pointing_at("[project]\nname = \"lava\"\n"):
            self.assertEqual(about.author(), "")

    def test_the_3_10_line_reader_agrees_with_tomllib(self):
        text = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertEqual(about._authors_from_the_line(text),
                         _pyproject_author())
        # the multi-author shape too, first named entry wins
        multi = ('[project]\nauthors = [{ name = "One Person" }, '
                 '{ name = "Two Person" }]\n')
        self.assertEqual(about._authors_from_the_line(multi), "One Person")

    def test_email_shaped_authors_clean_to_the_name(self):
        self.assertEqual(about._clean("Name Behind <who@where>"), "Name Behind")
        self.assertEqual(about._clean("  Plain Name  "), "Plain Name")
        self.assertEqual(about._clean(""), "")


class CreatorQuestionTest(unittest.TestCase):
    """Who-created-you and its relatives: triaged as meta (zero tools)
    and answered with the metadata's author."""

    def setUp(self):
        self.agent = SimpleNamespace(registry=None, tools=[])
        self.ctx = None

    def answer(self, question: str) -> str:
        return _meta_answer({"via": "chat"}, self.ctx, self.agent,
                            question)["text"]

    def test_the_creator_shapes_are_identity_asks(self):
        for q in ("who created you", "who made you", "who built you",
                  "who designed you", "who developed you", "who wrote you",
                  "who is your creator", "who's your maker",
                  "who was your developer", "who are you",
                  "what's your name", "tell me about yourself",
                  "are you a bot"):
            self.assertTrue(_SELF_RE.search(q), q)
            self.assertTrue(_is_meta(q), q)

    def test_a_content_question_is_not_an_identity_ask(self):
        for q in ("what did you find about the revenue",
                  "who are the signers of the lease",
                  "what is your deductible in policy.pdf"):
            self.assertFalse(_SELF_RE.search(q), q)

    def test_the_creator_is_named_from_the_metadata(self):
        text = self.answer("who created you")
        self.assertIn(f"I was created by {about.author()}.", text)

    def test_a_bare_greeting_keeps_the_short_intro(self):
        # the creator is named when asked about, not at every hello
        text = self.answer("hi")
        self.assertNotIn("created by", text)

    def test_the_answer_follows_the_metadata_not_the_code(self):
        """Swap the packaging and the spoken answer swaps with it —
        the composer has no name of its own to say."""
        with metadata_pointing_at(ALT_PYPROJECT):
            text = self.answer("who created you")
        self.assertIn("I was created by Somebody Else Entirely.", text)
        self.assertNotIn("Nacor", text)

    def test_no_author_named_no_creator_claimed(self):
        # honest degradation: nothing to cite means no line at all,
        # never an invented name
        with metadata_pointing_at("[project]\nname = \"lava\"\n"):
            text = self.answer("who created you")
        self.assertNotIn("created by", text)


class AgenticPromptAuthorTest(unittest.TestCase):
    """The LLM path: the system prompt carries the author as a runtime
    fact from the same metadata — the loop states what the packaging
    says, never a name it invented."""

    def setUp(self):
        from lava.agent import Agent
        from lava.agentic import AgenticLoop
        from lava.tools.registry import ToolContext
        self.workspace = tempfile.mkdtemp()
        agent = Agent(build_registry(), EventBus(), None,
                      workspace=Path(self.workspace), gateway=None)
        self.loop = AgenticLoop(agent)
        self.ctx = ToolContext(workspace=Path(self.workspace),
                               chat_id=None, corpus=None)

    def test_the_prompt_states_the_metadata_author(self):
        prompt = self.loop._system_prompt(self.ctx)
        self.assertIn(f"you were created by {about.author()}", prompt)

    def test_the_prompt_follows_the_metadata_not_the_code(self):
        with metadata_pointing_at(ALT_PYPROJECT):
            prompt = self.loop._system_prompt(self.ctx)
        self.assertIn("you were created by Somebody Else Entirely",
                      prompt)
        self.assertNotIn("Nacor", prompt)

    def test_no_author_named_no_prompt_claim(self):
        with metadata_pointing_at("[project]\nname = \"lava\"\n"):
            prompt = self.loop._system_prompt(self.ctx)
        self.assertNotIn("created by", prompt)


if __name__ == "__main__":
    unittest.main()
