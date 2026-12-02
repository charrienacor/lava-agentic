"""Gate 1 — the five-gate triage, deterministic half, tested where it
lives: the rows the rules path can decide on signals alone, through the
REAL planner, REAL registry, REAL corpus and index, and REAL history —

* row one — meta / greeting / small talk: answer directly, ZERO tool
  calls (a greeting plans nothing; the composer describes what lava can
  do right now, built from the live registry and the chat's sources);
* row two — INTERNAL facts stay in the corpus, web markers or not (a
  named document, ours-words, or the corpus's own terms covering the
  ask — and an explicit 'search the web' outranks all of it);
* row one's conversation half — a repeat of an answered ask replays its
  answer with zero calls, and a refusal never replays (the chat may
  have changed since);
* row five — a bare reference with nothing behind it gets exactly one
  clarifying question, and a reference WITH history resolves the
  normal way.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lava.agent import (_needs_clarification, Agent, plan_tools)
from lava.corpus import CorpusManager
from lava.history import ConversationHistory
from lava.tools import build_registry
from lava.tools.registry import ToolContext
from lava.web.events import EventBus

POLICY = """# Benefits guide

The Family plan deductible is $1500 per plan year. The Family plan
covers four members and includes dental cleanings twice per year. In
2023 the plan denied 47 claims for missing prior authorization.
"""


class TriageAgentTest(unittest.TestCase):
    """The triage rows against the real rules agent: a corpus with a
    policy, a history that persists, the real registry."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "data").parent.mkdir(parents=True, exist_ok=True)
        (root / "data").mkdir(exist_ok=True)
        (root / "data" / "policy.md").write_text(POLICY, encoding="utf-8")
        self.corpus = CorpusManager(root / "data")
        self.corpus.ingest("policy.md", "c1")
        self.workspace = root / "workspace"
        self.workspace.mkdir()
        self.history = ConversationHistory(root / "hist")
        self.bus = EventBus()
        self.events: list[dict] = []
        self.bus.subscribe(self.events.append)
        self.agent = Agent(build_registry(), self.bus, self.corpus,
                           workspace=self.workspace, gateway=None,
                           history=self.history)
        self.assertEqual(self.agent.planner_kind, "rules")

    def tearDown(self):
        self.tmp.cleanup()

    def _tools(self, answer: dict) -> list[str]:
        return [t["name"] for t in answer.get("tools") or []]

    # -- row one: meta / greeting — zero tool calls ------------------- #

    def test_greetings_and_identity_asks_plan_nothing(self):
        for question in ("hi", "hello!", "thanks", "how are you?",
                         "who made you?", "what are you?"):
            self.assertEqual(plan_tools(question, self._ctx()), [],
                             msg=question)

    def test_greeting_answers_directly_with_zero_tool_calls(self):
        answer = self.agent.ask("hi", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(answer["tools"], [])          # zero calls
        self.assertEqual(answer["outcome"], "ANSWERED")
        # the direct answer describes the live toolkit and this chat's
        # sources — it is never a gap answer about a question nobody asked
        self.assertNotIn("I searched", answer["text"])
        self.assertIn("policy.md", answer["text"])      # the real source
        # and no tool event ever fired on the bus
        self.assertEqual([e for e in self.events
                          if e.get("type") == "tool"], [])

    def test_a_real_question_is_never_meta(self):
        # wrong only in the safe direction: content words, a predicate
        # or constraints mean a real ask, however short
        for question in ("what is a deductible", "how many claims",
                         "is there a vision benefit",
                         "what is the deductible in policy.pdf"):
            self.assertNotEqual(plan_tools(question, self._ctx()), [],
                                msg=question)

    # -- row two: internal facts stay in the corpus -------------------- #

    def test_recency_markers_do_not_steal_internal_facts_to_the_web(self):
        # 'latest' + 'plan'/'year'/'deductible' — all corpus terms: the
        # index actually talks about this subject, so the corpus wins
        plan = plan_tools("what is the latest plan year deductible",
                          self._ctx())
        self.assertEqual([name for name, _ in plan],
                         ["local_search", "read_file"])

    def test_ours_phrasing_stays_in_the_corpus(self):
        plan = plan_tools("what is our latest deductible", self._ctx())
        self.assertEqual(plan[0][0], "local_search")

    def test_a_doc_name_stays_in_the_corpus(self):
        plan = plan_tools("what is the latest deductible in policy.pdf",
                          self._ctx())
        self.assertEqual(plan[0][0], "local_search")
        self.assertEqual(plan[0][1]["file"], "policy.pdf")

    def test_public_questions_with_no_overlap_still_go_to_the_web(self):
        plan = plan_tools("what is the latest stable python version",
                          self._ctx())
        self.assertEqual([name for name, _ in plan],
                         ["search", "fetch_content"])
        self.assertEqual(plan[0][1]["engine"], "news")  # 'latest' moves

    def test_an_explicit_web_request_outranks_the_internal_signals(self):
        plan = plan_tools("search the web for the family plan deductible",
                          self._ctx())
        self.assertEqual(plan[0][0], "search")           # an instruction
        #                                   # beats an inference

    def test_no_corpus_means_nothing_is_internal(self):
        bare = ToolContext(workspace=self.workspace, chat_id="c1",
                           corpus=None)
        plan = plan_tools("what is the latest plan year deductible", bare)
        self.assertEqual(plan[0][0], "search")

    # -- row one, conversation half: the replay ------------------------ #

    def test_a_repeat_replays_the_answer_with_zero_calls(self):
        first = self.agent.ask("how many claims were denied in 2023", "c1")
        self.assertEqual(first["planner"], "rules")
        self.assertIn("47", first["text"])
        self.events.clear()
        repeat = self.agent.ask("how many claims were denied in 2023?", "c1")
        self.assertEqual(repeat["type"], "answer")
        self.assertEqual(repeat["planner"], "replay")
        self.assertEqual(repeat["tools"], [])            # zero calls
        self.assertEqual([e for e in self.events
                          if e.get("type") == "tool"], [])
        self.assertIn("47", repeat["text"])             # the real answer
        self.assertIn("earlier in this chat", repeat["text"])

    def test_a_refusal_never_replays(self):
        # a 'no sources yet' refusal over a chat that has sources now
        # would freeze a stale state — the repeat re-plans normally
        bare = self._bare_agent()
        first = bare.ask("what is the ceo compensation philosophy", "c8")
        self.assertEqual(first["outcome"], "REFUSED")
        second = bare.ask("what is the ceo compensation philosophy", "c8")
        self.assertNotEqual(second["planner"], "replay")
        self.assertNotIn("From earlier", second["text"])

    # -- row five: the one clarifying question ------------------------- #

    def test_bare_reference_patterns(self):
        for question in ("what about the second one?", "make it a pdf",
                         "that file", "what is it?", "run it"):
            self.assertTrue(_needs_clarification(question), msg=question)
        # ordinary questions that merely contain 'it' never trip it
        for question in ("is it per year?", "what is a deductible",
                         "how many claims were denied in 2023",
                         "create hello.txt, then verify it"):
            self.assertFalse(_needs_clarification(question), msg=question)

    def test_a_lone_reference_gets_exactly_one_question_back(self):
        answer = self.agent.ask("what about the second one?", "c9")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(answer["tools"], [])           # zero calls
        self.assertEqual(answer["planner"], "triage")
        # exactly one question, naming the reference and the way out
        self.assertTrue(answer["text"].endswith("?"))
        self.assertIn("the second one", answer["text"])

    def test_a_reference_with_history_resolves_normally(self):
        self.agent.ask("how many claims were denied in 2023", "c1")
        answer = self.agent.ask("what about the second one?", "c1")
        self.assertNotEqual(answer["planner"], "triage")
        self.assertTrue(answer["tools"])                # it planned

    # -- helpers -------------------------------------------------------- #

    def _ctx(self) -> ToolContext:
        return ToolContext(workspace=self.workspace, chat_id="c1",
                           corpus=self.corpus)

    def _bare_agent(self) -> Agent:
        # a chat with NO sources: the composer refuses honestly
        return Agent(build_registry(), EventBus(), None,
                     workspace=self.workspace, gateway=None,
                     history=ConversationHistory(
                         Path(self.tmp.name) / "hist-bare"))


if __name__ == "__main__":
    unittest.main()
