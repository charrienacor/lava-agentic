"""Deliverables are files — a report-shaped ask ends in an artifact,
in both planners, through the same registry and the same trace:

* the CONTRACT (lava.decompose): a summary / analysis / report ask
  parses to a "document" contract — the answer's shape is a FILE — and
  the sharper explicit contracts still win their overlaps ("list the
  report's findings" wants a list, "cite the sources for the report"
  wants citations);
* the PLAN keeps the subject: "give me a summary of the guide" is a
  content ask (retrieve, compose, THEN write the file — the deliverable
  step runs post-composition), while the subjectless "send me the
  report" stays the manifest send it always was;
* the RULES path's deliverable step writes the finished answer as a
  real file — prose → a markdown report (the ask verbatim as its
  heading, the sources numbered to match the answer's [n] markers); the
  analyzer's computed numbers → a real workbook of the stats; a
  sheet-named ask → a findings workbook, one row per finding with its
  citation in the next column — then send_file offers it, and the
  answer NAMES the file (the person must know where the work landed
  without reading the trace);
* honest degradation: a turn that already delivered its file never
  writes a second one; a gap ask ships no file; a send with no browser
  leaves the file on disk and says so; a plain fact question is
  answered in chat;
* the LOOP path carries the same policy as words — prompts.yaml's
  agentic_system owns the "DELIVERABLES ARE FILES" section, and the
  closing lines the rules path appends live there too (config is the
  single source of tone, checked at boot by PROMPT_KEYS).
"""

from __future__ import annotations

import json
import tempfile
import unittest
import unittest.mock
import zipfile
from pathlib import Path

from lava.agent import Agent, plan_tools
from lava.config import PROMPT_KEYS, load_prompts
from lava.corpus import CorpusManager
from lava.decompose import decompose
from lava.history import ConversationHistory
from lava.offers import FileOffers
from lava.tools import build_registry
from lava.tools.registry import ToolContext
from lava.web.events import EventBus
from tests.fakes import FakeGateway

POLICY = """# Benefits guide

The Family plan deductible is $1500 per plan year. The Family plan
covers four members and includes dental cleanings twice per year. In
2023 the plan denied 47 claims for missing prior authorization.
"""

CLAIMS = "region,amount,denied\nNorth,1200,yes\nSouth,950,no\n" \
         "East,2200,yes\nWest,1750,no\n"


class DocumentContractTest(unittest.TestCase):
    """The contract slot: a report ask's answer shape is a document."""

    def test_report_summary_and_analysis_asks_are_documents(self):
        for question in ("summarize the benefits guide",
                         "give me a summary of the guide",
                         "analyze the data",
                         "write a report on the claims",
                         "give me an analysis of the numbers as a spreadsheet"):
            self.assertEqual(decompose(question).contract, "document",
                             msg=question)

    def test_sharper_contracts_win_their_overlaps(self):
        # the document check runs LAST of the explicit shapes: an ask
        # that names a sharper contract keeps it
        self.assertEqual(decompose("list the report's findings").contract,
                         "list")
        self.assertEqual(
            decompose("cite the sources for the report").contract,
            "citation")

    def test_fact_asks_are_not_documents(self):
        for question in ("what is the deductible",
                         "how many claims were denied",
                         "is there a vision benefit"):
            self.assertNotEqual(decompose(question).contract, "document",
                               msg=question)


class ThePlanKeepsTheSubjectTest(unittest.TestCase):
    """The send branch's guard: a delivery verb over a SUBJECT is a
    content ask whose file is written after composition — the
    subjectless delivery keeps the manifest send."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "data").mkdir(parents=True, exist_ok=True)
        (root / "data" / "policy.md").write_text(POLICY, encoding="utf-8")
        self.corpus = CorpusManager(root / "data")
        self.corpus.ingest("policy.md", "c1")
        self.workspace = root / "workspace"
        self.workspace.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _ctx(self) -> ToolContext:
        return ToolContext(workspace=self.workspace, chat_id="c1",
                           corpus=self.corpus)

    def _names(self, question: str) -> list[str]:
        return [name for name, _ in plan_tools(question, self._ctx())]

    def test_a_delivery_verb_over_a_subject_is_a_content_ask(self):
        # retrieve and read first — the file is written AFTER
        # composition, from the finished answer
        self.assertEqual(
            self._names("give me a summary of the guide"),
            ["local_search", "read_file"])

    def test_a_summary_ask_plans_the_retrieval_not_the_write(self):
        self.assertEqual(
            self._names("summarize the benefits guide"),
            ["local_search", "read_file"])

    def test_the_subjectless_delivery_keeps_the_manifest_send(self):
        self.assertEqual(self._names("send me the report"),
                         ["write_file", "send_file"])

    def test_a_named_file_still_ships_as_itself(self):
        (self.workspace / "red.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        self.assertEqual(self._names("send me the file red.png"),
                         ["send_file"])
        # a document-contract delivery still ships the named artifact:
        # the format words never hijack the file the ask names
        self.assertEqual(self._names("send me red.png as a file"),
                         ["send_file"])


class _DeliverableAgentTest(unittest.TestCase):
    """The shared stage: a real rules agent over a real corpus, real
    registry, real offers — hermetic web (a public miss escalates to
    the real engines otherwise), like the triage suite's own stage."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "data").mkdir(parents=True, exist_ok=True)
        (self.root / "data" / "policy.md").write_text(POLICY,
                                                     encoding="utf-8")
        self.corpus = CorpusManager(self.root / "data")
        self.corpus.ingest("policy.md", "c1")
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.offers = FileOffers()
        self.agent = self._agent(self.root / "hist", self.offers)
        # hermetic web: anything that slips past the corpus must fail
        # fast, exactly as an unreachable network would
        for target in ("lava.tools.web._http_get",
                       "lava.tools.web._tavily_search"):
            patcher = unittest.mock.patch(target,
                                          side_effect=OSError("offline"))
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def _agent(self, hist_dir=None, offers=None) -> Agent:
        return Agent(build_registry(), EventBus(), self.corpus,
                     workspace=self.workspace, gateway=None,
                     history=ConversationHistory(hist_dir or
                                                  self.root / "hist"),
                     offers=offers)

    def _names(self, answer: dict) -> list[str]:
        return [t["name"] for t in answer.get("tools") or []]


class MarkdownDeliverableTest(_DeliverableAgentTest):
    """Prose findings → a markdown report, offered and named."""

    def test_the_summary_ask_ends_in_a_named_markdown_report(self):
        answer = self.agent.ask("summarize the benefits guide", "c1")
        # the file was written and offered through the real registry —
        # the work is in the trace like any other tool call
        self.assertEqual(self._names(answer),
                         ["local_search", "read_file",
                          "write_file", "send_file"])
        # the answer still carries the extractive sentences, then names
        # where the work landed
        self.assertEqual(answer["type"], "answer")
        self.assertIn("benefits-guide-report.md", answer["text"])
        self.assertIn("download card", answer["text"])
        # the report stands alone in a reader: the ask as its heading,
        # the answer's own sentences, the sources numbered to match
        report = self.workspace / "benefits-guide-report.md"
        self.assertTrue(report.is_file())
        body = report.read_text(encoding="utf-8")
        self.assertTrue(body.startswith("# summarize the benefits guide"))
        self.assertIn("$1500", body)
        self.assertIn("## Sources", body)
        self.assertIn("1. policy.md", body)

    def test_a_repeated_report_ask_replaces_its_file(self):
        self.agent.ask("summarize the benefits guide", "c1")
        # same slug, different words: no replay — and the write must not
        # refuse against the file the first ask left (overwrite=true)
        answer = self.agent.ask("summarize the benefits guide please",
                                "c1")
        writes = [t for t in answer.get("tools") or []
                  if t["name"] == "write_file"]
        self.assertEqual(len(writes), 1)      # not a refusal, not two
        self.assertTrue((self.workspace / "benefits-guide-report.md")
                        .is_file())

    def test_a_plain_question_is_answered_in_chat(self):
        answer = self.agent.ask(
            "what is the deductible on the family plan", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertNotIn("write_file", self._names(answer))
        self.assertNotIn("write_xlsx", self._names(answer))
        self.assertNotIn("send_file", self._names(answer))
        self.assertEqual(sorted(p.name for p in self.workspace.iterdir()),
                         [])

    def test_a_gap_ask_ships_no_file(self):
        answer = self.agent.ask("summarize the quantum flux", "c1")
        self.assertEqual(answer["verdict"], "UNSUPPORTED")
        self.assertNotIn("write_file", self._names(answer))
        self.assertNotIn("write_xlsx", self._names(answer))
        self.assertNotIn("send_file", self._names(answer))
        self.assertEqual(sorted(p.name for p in self.workspace.iterdir()),
                         [])


class AnalysisWorkbookTest(_DeliverableAgentTest):
    """Computed numbers → a real workbook of the analyzer's stats."""

    def setUp(self):
        super().setUp()
        (self.root / "data" / "claims.csv").write_text(CLAIMS,
                                                       encoding="utf-8")
        self.corpus.ingest("claims.csv", "c2")
        self.agent = self._agent(self.root / "hist-csv", self.offers)

    def test_the_analysis_lands_as_a_real_workbook(self):
        answer = self.agent.ask("analyze the data", "c2")
        self.assertEqual(answer["type"], "answer")
        self.assertIn("write_xlsx", self._names(answer))
        self.assertIn("send_file", self._names(answer))
        self.assertIn("data-analysis.xlsx", answer["text"])
        # a REAL workbook, not a text dump wearing the name: the
        # analyzer's computed stats as cells
        path = self.workspace / "data-analysis.xlsx"
        with zipfile.ZipFile(path) as zf:
            self.assertIn("[Content_Types].xml", zf.namelist())
            sheet = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        self.assertIn("Item", sheet)          # the header row
        self.assertIn("region", sheet)
        self.assertIn("numeric", sheet)        # the computed kind
        self.assertIn("mean", sheet)           # the computed stat


class FindingsWorkbookTest(_DeliverableAgentTest):
    """A sheet-named ask → a findings workbook, a row per finding with
    its citation in the next column."""

    def test_a_sheet_named_ask_gets_the_findings_as_cells(self):
        answer = self.agent.ask(
            "summarize the deductible findings in a spreadsheet", "c1")
        self.assertIn("write_xlsx", self._names(answer))
        self.assertIn("deductible-findings-analysis.xlsx", answer["text"])
        with zipfile.ZipFile(
                self.workspace / "deductible-findings-analysis.xlsx") \
                as zf:
            sheet = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        self.assertIn("Finding", sheet)       # the header row
        self.assertIn("Source", sheet)
        self.assertIn("deductible", sheet)     # the finding, verbatim
        self.assertIn("policy.md", sheet)      # its citation, same row


class HonestDegradationTest(_DeliverableAgentTest):
    """The seams degrade honestly: no browser, no dead turn."""

    def test_no_browser_still_leaves_the_file_and_says_so(self):
        agent = self._agent(self.root / "hist-bare", offers=None)
        answer = agent.ask("summarize the benefits guide", "c1")
        # the file is real, the offer is not — and the answer says both
        self.assertTrue((self.workspace / "benefits-guide-report.md")
                        .is_file())
        self.assertIn("benefits-guide-report.md", answer["text"])
        self.assertIn("workspace", answer["text"])

    def test_a_turn_that_already_delivered_never_writes_a_second(self):
        answer = self.agent.ask("send me the report", "c1")
        # the manifest send IS the deliverable; a second writer would
        # overwrite the delivery, not supplement it
        self.assertEqual(self._names(answer), ["write_file", "send_file"])
        self.assertEqual(sorted(p.name for p in self.workspace.iterdir()),
                         ["report.md"])
        body = (self.workspace / "report.md").read_text(encoding="utf-8")
        self.assertTrue(body.startswith("# corpus report"))


class LoopDeliverablePlumbingTest(_DeliverableAgentTest):
    """The agentic path: the loop's contract ends a report ask in a
    file too — scripted here, because the loop's mechanics are the
    model's to obey and the prompt's to teach (test_deliverables'
    prompt test pins the words); what this proves is the PLUMBING: a
    write and a send through the real registry land the file and the
    download card, and the loop's answer names where the work landed."""

    def test_the_loop_delivers_the_file_and_names_it(self):
        agent = Agent(build_registry(), EventBus(), self.corpus,
                      workspace=self.workspace,
                      gateway=FakeGateway([
                          json.dumps({"thought": "Searching the guide.",
                                      "tool": "local_search",
                                      "args": {"query":
                                               "benefits guide"}}),
                          json.dumps({"thought": "Reading the passage.",
                                      "tool": "read_file",
                                      "args": {"path": "policy.md"}}),
                          json.dumps({"thought": "Writing the report.",
                                      "tool": "write_file",
                                      "args": {
                                          "path": "guide-report.md",
                                          "content": "# guide report\n\n"
                                                    "The deductible is "
                                                    "$1500.\n",
                                          "overwrite": True}}),
                          json.dumps({"thought": "Offering it.",
                                      "tool": "send_file",
                                      "args": {"path":
                                               "guide-report.md"}}),
                          '{"answer": "The full report is in '
                          'guide-report.md — the download card is in '
                          'the log."}',
                      ]),
                      history=ConversationHistory(
                          self.root / "hist-loop"), offers=self.offers)
        self.assertEqual(agent.planner_kind, "agentic")
        answer = agent.ask("summarize the guide", "c1")
        names = self._names(answer)
        self.assertIn("write_file", names)
        self.assertIn("send_file", names)
        self.assertIn("guide-report.md", answer["text"])
        self.assertTrue((self.workspace / "guide-report.md").is_file())
        body = (self.workspace / "guide-report.md").read_text(
            encoding="utf-8")
        self.assertIn("$1500", body)


class PromptCarriesThePolicyTest(unittest.TestCase):
    """The loop path's contract is words, and they live in prompts.yaml
    (config is the single source of tone; the loader checks at boot)."""

    def test_the_loops_system_prompt_names_the_discipline(self):
        system = load_prompts()["agentic_system"]
        self.assertIn("DELIVERABLES ARE FILES", system)
        self.assertIn("write_xlsx", system)     # the format guidance
        self.assertIn("download card", system)  # the offer step

    def test_the_closing_lines_are_prompts_not_code(self):
        prompts = load_prompts()
        for key in ("deliverable_offered", "deliverable_written",
                    "deliverable_failed"):
            self.assertIn(key, PROMPT_KEYS)
            self.assertTrue(prompts[key].strip(), msg=key)


if __name__ == "__main__":            # pragma: no cover
    unittest.main()
