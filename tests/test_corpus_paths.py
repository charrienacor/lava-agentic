"""The corpus-name fix, end to end.

The bug: the LLM loop's system prompt lists this chat's indexed
sources by NAME only, and the read tools resolved relative paths
against the workspace alone — so a model that tried to address "the
sources" ("" or ".") got a nameless ``no such file: `` and a wrong
guess (``notes.txt``) missed the chat's corpus dir entirely.

The fix under test:

* read tools (read_file, grep, search_document, send_file) resolve a
  bare source name against the chat's CORPUS dir (workspace wins a
  collision; writers stay out of the corpus);
* a bad or empty path fails with the addressable names + the
  local_search hint, so the loop self-corrects next step;
* the agentic system prompt says HOW to address a source.
"""

import tempfile
import unittest
from pathlib import Path

from lava.agent import Agent
from lava.agentic import AgenticLoop
from lava.corpus import CorpusManager
from lava.tools import build_registry
from lava.tools.registry import ToolContext
from lava.web.events import EventBus


NOTES = """# release notes

The Q3 revenue figure is 4.2M, up from 3.9M in Q2.
The churn study ran across 12 regions.
"""

POLICY = """# policy

Deductible: 500 per incident. Coverage caps at 2M aggregate.
"""


class CorpusNameTest(unittest.TestCase):
    """A real chat corpus (staged upload, real ingest) + the real
    registry: the read tools address sources by bare name."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data = root / "data"
        inbox = self.data / "inbox" / "c1"
        inbox.mkdir(parents=True)
        (inbox / "notes.txt").write_text(NOTES, encoding="utf-8")
        (inbox / "policy.md").write_text(POLICY, encoding="utf-8")
        self.corpus = CorpusManager(self.data)
        for name in ("notes.txt", "policy.md"):
            event = self.corpus.ingest(name, "c1")
            self.assertEqual(event["type"], "ingest_done", event)
        self.workspace = root / "workspace"
        self.workspace.mkdir()
        self.registry = build_registry()
        self.ctx = ToolContext(workspace=self.workspace, chat_id="c1",
                               corpus=self.corpus)

    def tearDown(self):
        self.tmp.cleanup()

    # -- the resolver: bare names find the corpus --------------------- #

    def test_search_document_by_bare_name(self):
        res = self.registry.run(
            "search_document", {"path": "notes.txt", "pattern": "revenue"},
            self.ctx)
        self.assertTrue(res.ok, res.summary)
        self.assertEqual(res.data["matches"], 1)
        self.assertTrue(res.data["path"].endswith("notes.txt"))
        self.assertIn("chats/c1/corpus", res.data["path"].replace("\\", "/"))

    def test_read_file_by_bare_name(self):
        res = self.registry.run(
            "read_file", {"path": "policy.md"}, self.ctx)
        self.assertTrue(res.ok, res.summary)
        self.assertIn("Deductible", res.data["content"])

    def test_grep_a_single_corpus_file(self):
        res = self.registry.run(
            "grep", {"pattern": "churn", "path": "notes.txt",
                     "context": 0}, self.ctx)
        self.assertTrue(res.ok, res.summary)
        self.assertEqual(res.data["hits"], 1)

    def test_workspace_wins_a_name_collision(self):
        (self.workspace / "notes.txt").write_text(
            "workspace copy — nothing searchable in here", encoding="utf-8")
        res = self.registry.run(
            "search_document", {"path": "notes.txt", "pattern": "revenue"},
            self.ctx)
        # the workspace copy is the one addressed — and it has no match
        self.assertTrue(res.ok, res.summary)
        self.assertEqual(res.data["matches"], 0)
        self.assertIn("workspace", res.data["path"])

    # -- the failure the user saw: empty / '.' path ------------------- #

    def test_empty_path_names_the_sources_and_the_hint(self):
        res = self.registry.run(
            "search_document", {"path": "", "pattern": "revenue"}, self.ctx)
        self.assertFalse(res.ok)
        self.assertIn("path was empty", res.data["error"])
        self.assertIn("notes.txt", res.data["hint"])
        self.assertIn("policy.md", res.data["hint"])
        self.assertIn("local_search", res.data["hint"])
        self.assertTrue(res.summary.strip())          # never a nameless
        self.assertIn("notes.txt", res.summary)       # 'no such file: '

    def test_dot_path_gets_the_same_fix(self):
        res = self.registry.run(
            "search_document", {"path": ".", "pattern": "revenue"}, self.ctx)
        self.assertFalse(res.ok)
        self.assertIn("path was empty", res.data["error"])
        self.assertIn("local_search", res.data["hint"])

    def test_wrong_name_lists_what_is_addressable(self):
        res = self.registry.run(
            "read_file", {"path": "missing-report.pdf"}, self.ctx)
        self.assertFalse(res.ok)
        self.assertIn("no such file: missing-report.pdf", res.data["error"])
        self.assertIn("notes.txt", res.data["hint"])
        self.assertIn("policy.md", res.data["hint"])

    def test_no_corpus_wired_still_fails_cleanly(self):
        bare = ToolContext(workspace=self.workspace, chat_id=None,
                           corpus=None)
        res = self.registry.run(
            "search_document", {"path": "", "pattern": "x"}, bare)
        self.assertFalse(res.ok)
        self.assertIn("path was empty", res.data["error"])
        self.assertIn("no sources indexed", res.data["hint"])

    # -- writers stay out of the corpus -------------------------------- #

    def test_edit_file_does_not_reach_the_corpus(self):
        res = self.registry.run(
            "edit_file", {"path": "notes.txt", "find": "Q3",
                          "replace": "Q4"}, self.ctx)
        self.assertFalse(res.ok)
        self.assertIn("no such file", res.data["error"])
        # and the corpus copy is untouched
        still = self.registry.run(
            "read_file", {"path": "notes.txt"}, self.ctx)
        self.assertIn("Q3 revenue", still.data["content"])

    # -- the system prompt teaches the addressing ---------------------- #

    def test_agentic_prompt_names_sources_and_how_to_use_them(self):
        agent = Agent(self.registry, EventBus(), self.corpus,
                      workspace=self.workspace, gateway=None)
        prompt = AgenticLoop(agent)._system_prompt(self.ctx)
        self.assertIn("This chat's indexed sources:", prompt)
        self.assertIn("notes.txt", prompt)
        self.assertIn("policy.md", prompt)
        self.assertIn("local_search", prompt)
        self.assertIn('path "notes.txt"', prompt)
        self.assertIn("Never invent a path", prompt)


class BashNotFoundTest(unittest.TestCase):
    """exit 127 (the command isn't installed on this host) says WHICH
    binary and WHAT TO DO INSTEAD — an opaque 'exit 127' sends the
    agent loop back into the same wall."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name) / "ws"
        self.workspace.mkdir()
        self.registry = build_registry()
        self.ctx = ToolContext(workspace=self.workspace)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, command: str):
        return self.registry.run("bash", {"command": command}, self.ctx)

    def test_127_names_the_binary_and_the_alternatives(self):
        res = self._run("definitely-not-a-real-binary-xyz --version")
        self.assertFalse(res.ok)
        self.assertIn("definitely-not-a-real-binary-xyz",
                      res.data["error"])
        self.assertIn("not installed", res.data["error"])
        self.assertIn("grep", res.data["hint"])
        self.assertIn("local_search", res.data["hint"])
        self.assertTrue(res.summary.startswith("command not found:"))

    def test_127_in_a_compound_line_names_the_right_piece(self):
        # the failing piece is the SECOND command; bash's own stderr
        # names it and the parser reads that, not the first word
        res = self._run("echo ok && not-a-real-tool-abc file.txt")
        self.assertFalse(res.ok)
        self.assertIn("not-a-real-tool-abc", res.data["error"])

    def test_successful_command_unchanged(self):
        res = self._run("echo specific")
        self.assertTrue(res.ok)
        self.assertIn("specific", res.data["stdout"])


class SpecificExtractionTest(unittest.TestCase):
    """The extraction path stays SPECIFIC: whole chunks out of
    local_search (a 400-char cut truncated answer sentences mid-word),
    and a value question's answer leads with the value."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        data = root / "data"
        inbox = data / "inbox" / "c1"
        inbox.mkdir(parents=True)
        # the answer sentence sits PAST the old 400-char cut, at the
        # tail of a long lead-in paragraph — the specificity trap
        filler = ("The quarterly review covers product lines, regional "
                  "performance, hiring plans, roadmap items, and the "
                  "usual forward-looking statements. ") * 6
        (inbox / "report.md").write_text(
            f"# report\n\n{filler}\n\nThe Q3 revenue figure is exactly "
            f"4.2M USD, up from 3.9M in Q2.\n", encoding="utf-8")
        self.corpus = CorpusManager(data)
        event = self.corpus.ingest("report.md", "c1")
        self.assertEqual(event["type"], "ingest_done", event)
        self.workspace = root / "workspace"
        self.workspace.mkdir()
        self.registry = build_registry()
        self.ctx = ToolContext(workspace=self.workspace, chat_id="c1",
                               corpus=self.corpus)

    def tearDown(self):
        self.tmp.cleanup()

    def test_local_search_returns_whole_chunks(self):
        res = self.registry.run(
            "local_search", {"query": "revenue figure", "limit": 3},
            self.ctx)
        self.assertTrue(res.ok)
        self.assertTrue(res.data["hits"])
        for hit in res.data["hits"]:
            # the whole chunk (chunks are ~900 by construction), not a
            # 400-char cut that can end mid-sentence
            self.assertLessEqual(len(hit["text"]), 1000)

    def test_answer_sentence_survives_the_extraction(self):
        # the digit-carrying sentence lives past char 400: the hit must
        # still carry it whole, or the composer can never quote it
        res = self.registry.run(
            "local_search", {"query": "Q3 revenue", "limit": 3}, self.ctx)
        self.assertTrue(res.ok)
        joined = " ".join(h["text"] for h in res.data["hits"])
        self.assertIn("4.2M USD", joined)


if __name__ == "__main__":
    unittest.main()
