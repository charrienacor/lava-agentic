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

import os
import shutil
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from lava.agent import (_needs_clarification, Agent, plan_tools)
from lava.config import config_dir
from lava.corpus import CorpusManager
from lava.history import ConversationHistory
from lava.tools import build_registry, indexer
from lava.tools.registry import (Param, Tool, ToolContext, ToolRegistry)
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
        # hermetic web: the public-arm/escalation behavior reaches for
        # the REAL web when the corpus misses a public ask — and this
        # checkout's .env carries live keys (Tavily answers without ever
        # touching _http_get; offline, the engine hand-off costs 15 s of
        # DNS silence per attempt). Both paths are patched to fail
        # instantly, which the tool reports exactly as a real
        # unreachable network would (test_view_image's own precedent)
        self._web = unittest.mock.patch(
            "lava.tools.web._http_get", side_effect=OSError("offline"))
        self._web.start()
        self.addCleanup(self._web.stop)
        self._tavily = unittest.mock.patch(
            "lava.tools.web._tavily_search",
            side_effect=OSError("offline"))
        self._tavily.start()
        self.addCleanup(self._tavily.stop)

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
        self.assertEqual(plan[0][0], "search")
        self.assertEqual(plan[0][1]["engine"], "news")  # 'latest' moves
        # the cross-reference: the two fetches form a fork (concurrent)
        self.assertEqual(plan[1][0], "fork")
        self.assertEqual([name for name, _ in plan[1][1]],
                         ["fetch_content", "fetch_content"])

    def test_public_asks_with_nothing_indexed_go_straight_to_the_web(self):
        # the claim-verification fork's public arm: no corpus at all, the
        # ask not internal — a public fact, the web is where it lives
        bare = ToolContext(workspace=self.workspace, chat_id="c7",
                           corpus=None)
        stable = plan_tools("how does a TLS handshake work", bare)
        self.assertEqual(stable[0][0], "search")
        self.assertEqual(stable[0][1]["engine"], "web")   # stable fact
        changing = plan_tools("who is the CEO of OpenAI right now", bare)
        self.assertEqual(changing[0][1]["engine"], "news")  # moves

    def test_internal_claims_stay_with_the_workhorse_even_with_no_corpus(self):
        # ours-words: internal even with NOTHING indexed — the web is
        # irrelevant to the user's own documents; the miss is a named gap
        bare = ToolContext(workspace=self.workspace, chat_id="c7",
                           corpus=None)
        plan = plan_tools("what is our refund policy", bare)
        self.assertEqual([name for name, _ in plan],
                         ["local_search", "read_file"])

    def test_the_marker_vocabulary_is_data_not_code(self):
        """The no-hardcode proof for the routing vocabulary: swap the
        config dir for one whose triage markers say 'zebra' and NOT
        'latest' — and the planner follows the FILE (a zebra ask goes to
        the web; a 'latest' ask stays with the corpus), never a list
        baked into the Python."""
        with tempfile.TemporaryDirectory() as cfg_dir:
            cfg = Path(cfg_dir)
            for name in ("settings.yaml", "prompts.yaml", "markup.yaml"):
                source = config_dir() / name
                if source.is_file():
                    shutil.copy(source, cfg / name)
            (cfg / "settings.yaml").write_text(
                "llm:\n"
                "  models:\n"
                "    - m\n"
                "  temperature: 0.02\n"
                "  api_url: https://x/{model}\n"
                "search:\n"
                "  tavily_url: https://t\n"
                "  ddg_url: https://d\n"
                "  news_url: https://n\n"
                "  bing_news_url: https://bn\n"
                "  user_agent: 'UA/1'\n"
                "  accept_language: en-US,en;q=0.9\n"
                "  ddg_kl: us-en\n"
                "  news_hl: en-US\n"
                "  news_gl: US\n"
                "  news_ceid: US:en\n"
                "  time_ranges:\n"
                "    - day\n"
                "  stale_after_days: 7\n"
                "triage:\n"
                "  web_markers:\n"
                "    - zebra\n"
                "    - search the web\n"
                "  news_markers:\n"
                "    - zebra\n"
                "  primary_url_patterns: []\n", encoding="utf-8")
            with unittest.mock.patch.dict(
                    os.environ, {"LAVA_CONFIG_DIR": str(cfg)}):
                plan = plan_tools("what is the zebra migration route",
                                  self._ctx())
                self.assertEqual(plan[0][0], "search")   # the file's marker
                plan = plan_tools("what is the latest stable python "
                                  "version", self._ctx())
                # 'latest' is not in the file's vocabulary: the corpus is
                # the default, markers alone no longer steal the ask
                self.assertEqual(plan[0][0], "local_search")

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


class WebEscalationTest(unittest.TestCase):
    """The claim-verification fork's offline arm, end to end over the
    REAL corpus, REAL planner and REAL composer: the corpus misses a
    PUBLIC ask (retrieval + the re-query round both come back empty,
    and Gate 1 row two never said internal) — and the turn escalates
    to the web, the web answer replacing the named gap, led by where
    it came from. Stub web tools stand in for the network (the real
    search/fetch are the hermetic-offline ones); an INTERNAL miss stays
    the named gap it always was, and a web that fails in turn leaves
    the gap standing."""

    ISO = "what is the ISO 9001 standard"
    OURS = "what is our refund policy"

    PRIMARY = "https://docs.iso.org/iso-9001"
    SECOND = "https://quality.example.com/iso-9001-explained"
    PAGES = {
        PRIMARY: ("ISO 9001 is the international standard for quality "
                   "management systems, published by the ISO.", "2026-10-01"),
        SECOND: ("ISO 9001 is the world's best-known quality management "
                  "standard, used by over a million organizations.",
                 "2026-09-20"),
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        data = root / "data"
        data.mkdir()
        (data / "policy.md").write_text(POLICY, encoding="utf-8")
        self.corpus = CorpusManager(data)
        self.corpus.ingest("policy.md", "c1")
        self.workspace = root / "workspace"
        self.workspace.mkdir()
        self.bus = EventBus()

    def tearDown(self):
        self.tmp.cleanup()

    def _agent(self, registry) -> Agent:
        return Agent(registry, self.bus, self.corpus,
                     workspace=self.workspace, gateway=None,
                     history=ConversationHistory(
                         Path(self.tmp.name) / "hist-esc"))

    def _stub_registry(self) -> ToolRegistry:
        """The real document tools (real local_search over the real
        index), plus web tools that answer from a canned two-page
        world: a primary (the docs. host) and a corroborator on a
        different site, both dated."""

        def fake_search(args, ctx):
            return {"engine": "web", "query": args.get("query"),
                    "results": [
                        {"url": self.PRIMARY, "title": "ISO 9001",
                         "published": "2026-10-01", "snippet": ""},
                        {"url": self.SECOND, "title": "ISO 9001 explained",
                         "published": "2026-09-20", "snippet": ""}]}

        def fake_fetch(args, ctx):
            url = str(args.get("url"))
            text, published = self.PAGES.get(url, ("", ""))
            if not text:
                return {"url": url, "error": "HTTP 404", "kind": "html"}
            return {"url": url, "kind": "html", "text": text,
                    "published": published}

        registry = ToolRegistry()
        indexer.register(registry)          # the REAL local_search
        registry.register(Tool("search", "web search", [
            Param("query", "string", True, None, None),
            Param("engine", "string", False, "web", None),
            Param("depth", "string", False, "basic", None),
            Param("max_results", "integer", False, 8, None)], fake_search,
            group="web"))
        registry.register(Tool("fetch_content", "fetch a page", [
            Param("url", "string", True, None, None)], fake_fetch,
            group="web"))
        return registry

    def _trace(self, answer: dict, name: str) -> int:
        return sum(1 for step in answer.get("tools") or []
                   if step["name"] == name)

    def test_a_public_corpus_miss_escalates_and_the_lead_says_so(self):
        agent = self._agent(self._stub_registry())
        answer = agent.ask(self.ISO, "c1")
        # the corpus tried (twice: the ask and the re-query round), the
        # web answered: the escalation's tools really ran
        self.assertEqual(self._trace(answer, "local_search"), 2)
        self.assertEqual(self._trace(answer, "search"), 1)
        self.assertEqual(self._trace(answer, "fetch_content"), 2)
        # the gap did not survive as the answer; the web answer did
        self.assertEqual(answer["outcome"], "WEB_ANSWERED")
        self.assertNotIn("covers that", answer["text"])
        # the provenance is said, not implied — the escalation lead
        self.assertTrue(answer["text"].startswith(
            "Not in your indexed sources — from the web: "),
                        msg=answer["text"])
        # extractive from the primary page, corroborated by the second
        self.assertIn("international standard for quality management",
                      answer["text"])
        self.assertIn("second source", answer["text"])
        self.assertEqual(answer["citations"][0], f"{self.PRIMARY} (2026-10-01)")
        self.assertEqual(answer["verdict"], "SUPPORTED")

    def test_an_internal_miss_stays_the_named_gap(self):
        # ours-words: the web is irrelevant to the user's own documents
        agent = self._agent(self._stub_registry())
        answer = agent.ask(self.OURS, "c1")
        self.assertEqual(answer["verdict"], "UNSUPPORTED")
        self.assertEqual(self._trace(answer, "search"), 0)   # no escalation
        self.assertIn("I searched", answer["text"])

    def test_a_web_that_fails_in_turn_leaves_the_gap_standing(self):
        # offline web tools: the escalation ran and missed too — the
        # honest gap is still the answer (never upgraded into a guess)
        registry = ToolRegistry()
        indexer.register(registry)

        def offline_search(args, ctx):
            # the offline shape the composer's web branch checks
            # (data["offline"]: reachable-check failed — offline)
            return {"error": "search unavailable: offline", "offline": True}

        def offline_fetch(args, ctx):
            return {"error": "fetch failed: offline"}

        registry.register(Tool("search", "web search", [
            Param("query", "string", True, None, None),
            Param("engine", "string", False, "web", None),
            Param("depth", "string", False, "basic", None),
            Param("max_results", "integer", False, 8, None)], offline_search,
            group="web"))
        registry.register(Tool("fetch_content", "fetch a page", [
            Param("url", "string", True, None, None)], offline_fetch,
            group="web"))
        agent = self._agent(registry)
        answer = agent.ask(self.ISO, "c1")
        self.assertEqual(answer["verdict"], "UNSUPPORTED")
        self.assertIn("covers that", answer["text"])
        self.assertEqual(self._trace(answer, "search"), 1)   # it tried


if __name__ == "__main__":
    unittest.main()
