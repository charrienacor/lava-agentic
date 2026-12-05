"""The honest service error — what a turn says when the whole model
chain is down and the offline fallback found nothing it could cite.

The bug this pins closed: the LLM chain dies (503s, timeouts, resets),
the rules path answers instead, its retrieval misses, and the composer
emits the corpus-gap text ("Nothing in this chat's N indexed file(s)
covers that. … Add the document that covers it…") — a claim that
sends the user hunting for a document that is ALREADY indexed, when
the thing that actually failed is the model service. The fix is
structural, tested here from both ends:

* a chain death + a rules miss => the honest ERROR, with every model
  and reason the gateway chain actually reported (runtime facts,
  never a copied string), and NEVER the gap text;
* a chain death + a rules HIT => the cited answer unchanged (the
  swap replaces only the misleading gap, never a real answer);
* no chain to die (a rules-only assistant, gateway=None) => the gap
  answer stays what it always was — that config was never promised a
  model;
* the WORDS live in prompts.yaml (llm_unavailable_answer): reword the
  key and the answer rewords with it — nothing user-facing is written
  in the code;
* a mid-loop death (tools already ran, then the gateway died) gets
  the same honest error via the loop's own degrade path;
* the ERROR never replays: a service outage is transient, and asking
  again must re-run the turn, not quote the outage.
"""

from __future__ import annotations

import tempfile
import unittest
import unittest.mock
from pathlib import Path

from lava.agent import Agent
from lava.config import PROMPT_KEYS, load_prompts
from lava.corpus import CorpusManager
from lava.llm import LLMUnavailable
from lava.tools import build_registry
from lava.web.events import EventBus
from tests.fakes import FakeGateway

POLICY = ("The lease is signed by Dana and expires in March 2027. "
          "The monthly rent is 2400.")

# the failures from a real outage: every model and its reason — what
# the turn must quote verbatim, because the gateway chain said it
CHAIN_DOWN = LLMUnavailable(
    "gemini-4-hydrogen: Remote end closed connection without "
    "response; gemini-3.5-flash-lite: HTTP 503")

UNCOVERED = "what is the capital of France"    # not in POLICY
COVERED = "who signed the lease"               # in POLICY


class LlmDownAnswerTest(unittest.TestCase):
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
        self.down = FakeGateway(replies=[CHAIN_DOWN])
        self.agent = Agent(build_registry(), EventBus(), self.corpus,
                           workspace=self.workspace, gateway=self.down)
        self.assertEqual(self.agent.planner_kind, "agentic")
        # hermetic web: the rules fallback's public gap (UNCOVERED is a
        # public ask) now escalates to the web — and this checkout's
        # .env carries a live Tavily key, so both provider paths are
        # patched to fail instantly, offline exactly as reported
        for target in ("lava.tools.web._http_get",
                       "lava.tools.web._tavily_search"):
            patcher = unittest.mock.patch(target,
                                          side_effect=OSError("offline"))
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    # -- the honest error replaces the gap -------------------------------- #

    def test_chain_down_miss_answers_the_service_error_not_the_gap(self):
        answer = self.agent.ask(UNCOVERED, "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(answer["outcome"], "ERROR")
        self.assertEqual(answer["planner"], "rules")
        self.assertIn("model service is unreachable", answer["text"])
        # the per-model failure details stay out of the chat (log/trace
        # carry them); the gap text's claim is the lie being pinned closed
        self.assertNotIn(str(CHAIN_DOWN), answer["text"])
        self.assertNotIn("covers that", answer["text"])
        self.assertNotIn("Add the document", answer["text"])

    def test_chain_down_hit_keeps_the_cited_answer(self):
        """The fallback genuinely answered: the citations stand, chain
        or no chain — the swap owns only the miss."""
        answer = self.agent.ask(COVERED, "c1")
        self.assertEqual(answer["outcome"], "ANSWERED")
        self.assertEqual(answer["planner"], "rules")
        self.assertIn("Dana", answer["text"])
        self.assertTrue(answer["citations"])

    def test_rules_only_assistant_keeps_its_gap_answer(self):
        """gateway=None was never promised a model: its miss is the
        honest gap it always was, and no swap may touch it."""
        agent = Agent(build_registry(), EventBus(), self.corpus,
                      workspace=self.workspace, gateway=None)
        answer = agent.ask(UNCOVERED, "c1")
        self.assertEqual(answer["outcome"], "ANSWERED")
        self.assertEqual(answer["verdict"], "UNSUPPORTED")
        self.assertIn("covers that", answer["text"])

    # -- nothing user-facing is written in the code ----------------------- #

    def test_the_words_come_from_prompts_yaml(self):
        """THE no-hardcode proof: reword the key, and the answer's
        wording follows — the code has no words of its own."""
        with unittest.mock.patch(
                "lava.agent.load_prompts",
                return_value={"llm_unavailable_answer":
                              "WORDS FROM THE FILE ({failures})"}):
            answer = self.agent.ask(UNCOVERED, "c1")
        self.assertEqual(answer["text"],
                         f"WORDS FROM THE FILE ({CHAIN_DOWN})")

    def test_the_failures_stay_out_of_the_answer(self):
        # the user-facing words carry NO model-service internals: the
        # reasons (model names, HTTP codes, finish reasons) live in the
        # log and the trace — a person reading the chat never sees them
        other = LLMUnavailable("model-x: no completion in response: "
                               "'parts' (finishReason MALFORMED_RESPONSE)")
        agent = Agent(build_registry(), EventBus(), self.corpus,
                      workspace=self.workspace,
                      gateway=FakeGateway(replies=[other]))
        answer = agent.ask(UNCOVERED, "c1")
        self.assertNotIn(str(other), answer["text"])
        self.assertNotIn("model-x", answer["text"])
        self.assertIn("model service is unreachable", answer["text"])

    def test_the_prompt_key_is_validated_at_boot(self):
        # the shipped template carries NO {failures} slot: the
        # user-facing words never expose model-service internals (the
        # runtime still fills the slot if a rewording ever wants it)
        self.assertIn("llm_unavailable_answer", PROMPT_KEYS)
        template = load_prompts()["llm_unavailable_answer"]
        self.assertNotIn("{failures}", template)
        self.assertNotIn("finishReason", template)

    # -- the same honesty on the loop's own degrade path ----------------- #

    def test_mid_loop_death_gets_the_same_error(self):
        """Tools already ran, then the gateway died: the loop's
        degrade path composes from the trace that ran — and if that
        trace left only a gap, the honest service error replaces
        it there too."""
        agent = Agent(
            build_registry(), EventBus(), self.corpus,
            workspace=self.workspace,
            gateway=FakeGateway(replies=[
                '{"thought": "Searching the documents.", '
                '"tool": "local_search", '
                '"args": {"query": "capital of France"}}',
                CHAIN_DOWN]))
        answer = agent.ask(UNCOVERED, "c1")
        self.assertEqual(answer["planner"], "agentic")
        self.assertEqual(answer["outcome"], "ERROR")
        self.assertIn("model service is unreachable", answer["text"])
        self.assertNotIn(str(CHAIN_DOWN), answer["text"])
        self.assertNotIn("Add the document", answer["text"])

    # -- a transient outage must not freeze over a recovered world ------- #

    def test_the_error_never_replays(self):
        first = self.agent.ask(UNCOVERED, "c1")
        self.assertEqual(first["outcome"], "ERROR")
        again = self.agent.ask(UNCOVERED, "c1")
        self.assertNotIn("From earlier in this chat", again["text"])
        self.assertEqual(again["planner"], "rules")
        self.assertEqual(again["outcome"], "ERROR")


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------- #
# full duplex: a new ask preempts the running turn                             #
# --------------------------------------------------------------------------- #

class TurnPreemptionTest(unittest.TestCase):
    """A full-duplex agent cannot refuse a new utterance because a turn
    is still running: the user talked over the answer, the new utterance
    WINS. The running turn's cancel event is set at every seam, it
    unwinds as "interrupted", and the new ask carries the conversation."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "data").mkdir()
        self.corpus = CorpusManager(root / "data")
        self.workspace = root / "workspace"
        self.workspace.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_new_ask_preempts_the_running_turn(self):
        import json as _json
        import threading as _threading
        import time as _time

        class BlockingGateway:
            """First call: blocks until released (the turn is running);
            later calls answer instantly."""

            available = True

            def __init__(self):
                self.entered = _threading.Event()
                self.release = _threading.Event()
                self.calls = 0

            def chat(self, messages, **kw):
                self.calls += 1
                if self.calls == 1:
                    self.entered.set()
                    while not self.release.is_set():
                        _time.sleep(0.02)
                return _json.dumps({"answer": f"reply {self.calls}"})

        gw = BlockingGateway()
        agent = Agent(build_registry(), EventBus(), self.corpus,
                      workspace=self.workspace, gateway=gw)

        first: dict = {}
        t1 = _threading.Thread(
            target=lambda: first.update(agent.ask("old question", "c1")))
        t1.start()
        self.assertTrue(gw.entered.wait(5), "the old turn never started")

        second: dict = {}
        t2 = _threading.Thread(
            target=lambda: second.update(agent.ask("new question", "c1")))
        t2.start()
        _time.sleep(0.4)          # the new ask preempts, waits on the lock
        gw.release.set()          # the old turn's call returns; cancel wins
        t1.join(10)
        t2.join(10)

        self.assertFalse(t1.is_alive() or t2.is_alive())
        self.assertEqual(first.get("type"), "interrupted")
        self.assertEqual(second.get("outcome"), "ANSWERED")
        self.assertIn("reply 2", second.get("text", ""))
