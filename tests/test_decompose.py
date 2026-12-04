"""Question decomposition — the four typed slots and the retrieval
discipline they drive, both in the pure decomposer and end to end
through the RULES planner with the REAL registry, REAL corpus and REAL
index (real ``local_search`` over a real ingest, real ``read_file`` of
the corpus file): predicate-dispatched retrieval (a comparison runs
parallel queries and reads both sides; a procedure reads the fuller
passage), corpus-vocabulary anchoring, the doc-constraint filter, the
Step 4 re-query round, and the named gap — 'I searched X, Y, Z and the
corpus doesn't cover it', never a confident silent fill-in.
"""

from __future__ import annotations

import tempfile
import unittest
import unittest.mock
from pathlib import Path

from lava.agent import (CORPUS_TOP, CORPUS_TOP_1, CORPUS_TOP_2, Agent,
                        plan_tools)
from lava.corpus import CorpusManager
from lava.decompose import (COMPARISON, DEFINITION, EXISTENCE, HARD_NUMBER,
                            PROCEDURE, anchor_terms, decompose, requeries)
from lava.tools import build_registry
from lava.tools.registry import ToolContext
from lava.web.events import EventBus

POLICY = """# Benefits guide

The Family plan deductible is $1500 per plan year. The Family plan
covers four members and includes dental cleanings twice per year. The
Individual plan deductible is $3000 per plan year, and the Individual
plan covers one member only. In 2023 the plan denied 47 claims for
missing prior authorization, and paid 812 claims in full.

## Renewing your policy

The plan renewal has four steps. First, log into the member portal
before March 31 to start the plan renewal. Then upload the current
proof of income for the plan renewal. Next, sign the updated enrollment
form to continue the plan renewal. Finally, wait for the confirmation
email that closes the plan renewal.

## Appeals

Appeals must be filed within 180 days of the denial notice. The
appeals section accepts written appeals by mail only.
"""


class DecomposeTest(unittest.TestCase):
    """Step 1: every ask parses into entity / predicate / constraints /
    contract — the predicate classified first, because it picks the
    retrieval strategy."""

    def test_predicates_classify_first_match_wins(self):
        cases = {
            "what is a deductible": DEFINITION,
            "how many claims were denied in 2023": HARD_NUMBER,
            "what is the total number of appeals": HARD_NUMBER,
            "the family plan vs the individual plan": COMPARISON,
            "what is the difference between HMO and PPO": COMPARISON,
            "PPO compared with HMO": COMPARISON,
            "is there a section about appeals": EXISTENCE,
            "does the corpus mention prior authorization": EXISTENCE,
            "how do I renew my policy": PROCEDURE,
            "what are the steps in the renewal procedure": PROCEDURE,
            "summarize the benefits guide": "open",
        }
        for question, predicate in cases.items():
            self.assertEqual(decompose(question).predicate, predicate,
                            msg=question)

    def test_constraints_slots(self):
        q = decompose("how many claims were denied in 2023 in policy.pdf")
        self.assertEqual(q.constraints["doc"], "policy.pdf")
        self.assertEqual(q.constraints["time"], "2023")
        self.assertEqual(q.predicate, HARD_NUMBER)

    def test_verbatim_and_section_constraints(self):
        q = decompose("quote the exact wording in section 3")
        self.assertTrue(q.constraints["verbatim"])
        self.assertEqual(q.constraints["section"], "3")
        self.assertEqual(q.contract, "citation")

    def test_contracts(self):
        self.assertEqual(decompose("how many claims").contract, "number")
        self.assertEqual(decompose("list all covered services").contract,
                         "list")
        self.assertEqual(decompose("how do I renew").contract, "steps")
        self.assertEqual(decompose("show me the code for the loop").contract,
                         "code")

    def test_comparison_sides_drive_parallel_queries(self):
        q = decompose("what is the difference between the family plan "
                     "and the individual plan")
        self.assertEqual(len(q.sides), 2)
        self.assertIn("family", q.sides[0][1])
        self.assertIn("individual", q.sides[1][1])
        self.assertEqual(len(q.queries), 2)      # one query PER side
        # and a non-comparison runs exactly one query
        self.assertEqual(len(decompose("what is a deductible").queries), 1)

    def test_comparison_with_one_real_side_degrades_to_open(self):
        self.assertEqual(decompose("the plan vs ?!?").predicate, "open")

    def test_anchor_terms_rewrites_to_the_corpus_forms(self):
        q = decompose("what are the losses on each claim")
        vocab = {"loss", "claim", "guide"}       # the corpus's own words
        anchored = anchor_terms(q, vocab)
        self.assertIn("loss", anchored.terms)
        self.assertNotIn("losses", anchored.terms)

    def test_anchor_terms_without_vocabulary_changes_nothing(self):
        q = decompose("what are the losses on each claim")
        self.assertEqual(anchor_terms(q, set()).terms, q.terms)

    def test_requeries_differ_from_every_ran_query(self):
        q = decompose("how many claims were denied in 2023")
        primary = q.queries[0]
        alts = requeries(q, [primary])
        self.assertTrue(alts)                       # at least one try
        for alt in alts:
            self.assertNotEqual(alt, primary)       # never the same again
        # the strongest alternative drops the year: it was the
        # question's guess, not the corpus's
        self.assertNotIn("2023", alts[0].split())
        # a second round never repeats anything that already ran
        self.assertEqual(requeries(q, [primary] + alts), [])

    def test_requeries_flip_inflections(self):
        q = decompose("what are the losses on the policies")
        alts = requeries(q, [q.queries[0]])
        self.assertTrue(alts)
        self.assertTrue(any("loss" in a for a in alts))


class PlannerTest(unittest.TestCase):
    """Step 2: the predicate picks the plan's shape — through the real
    ``plan_tools`` over a corpus with sources indexed (the workhorse's
    shapes are corpus shapes: with nothing indexed and no internal
    signal, an ask is a PUBLIC fact and routes to the web instead)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "data").mkdir(parents=True)
        (root / "data" / "policy.md").write_text(POLICY, encoding="utf-8")
        self.corpus = CorpusManager(root / "data")
        self.corpus.ingest("policy.md", "c1")
        self.ctx = ToolContext(workspace=Path("."), chat_id="c1",
                               corpus=self.corpus)

    def tearDown(self):
        self.tmp.cleanup()

    def test_comparison_runs_parallel_queries_and_reads_both_sides(self):
        plan = plan_tools("the family plan vs the individual plan", self.ctx)
        # the two searches share nothing (no placeholder between them)
        # — a FORK group: they run concurrently; the reads depend on
        # them and wait their turn
        self.assertEqual(plan[0][0], "fork")
        fork_names = [name for name, _args in plan[0][1]]
        self.assertEqual(fork_names, ["local_search", "local_search"])
        self.assertIn("family", plan[0][1][0][1]["query"])
        self.assertIn("individual", plan[0][1][1][1]["query"])
        self.assertEqual(plan[1][0], "read_file")
        self.assertEqual(plan[2][0], "read_file")
        self.assertEqual(plan[1][1]["path"], CORPUS_TOP_1)
        self.assertEqual(plan[2][1]["path"], CORPUS_TOP_2)

    def test_procedure_gets_the_fuller_passage(self):
        plan = plan_tools("how do I do the plan renewal", self.ctx)
        self.assertEqual(plan[0][1]["limit"], 8)     # more hits
        self.assertEqual(plan[1][1]["limit"], 9000)  # fuller passage
        self.assertEqual(plan[1][1]["path"], CORPUS_TOP)

    def test_doc_constraint_filters_the_search(self):
        plan = plan_tools("what is the deductible in policy.pdf", self.ctx)
        self.assertEqual(plan[0][1]["file"], "policy.pdf")
        self.assertEqual(plan[1][1]["limit"], 6000)

    def test_summarize_keeps_the_whole_read(self):
        plan = plan_tools("summarize the benefits guide", self.ctx)
        self.assertNotIn("limit", plan[1][1])


class RulesAgentTest(unittest.TestCase):
    """Steps 2–4 end to end: the REAL registry, a REAL corpus and index,
    the rules planner answering real asks."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "data" / "policy.md").parent.mkdir(parents=True)
        (root / "data" / "policy.md").write_text(POLICY, encoding="utf-8")
        self.corpus = CorpusManager(root / "data")
        self.corpus.ingest("policy.md", "c1")
        self.workspace = root / "workspace"
        self.workspace.mkdir()
        bus = EventBus()
        self.events: list[dict] = []
        bus.subscribe(self.events.append)
        self.agent = Agent(build_registry(), bus, self.corpus,
                           workspace=self.workspace, gateway=None)
        # the rules planner answers (no gateway wired)
        self.assertEqual(self.agent.planner_kind, "rules")
        # hermetic web: a public gap now escalates to the web (the .env's
        # live Tavily key would answer for real) — both provider paths
        # patched to fail instantly, offline exactly as reported
        for target in ("lava.tools.web._http_get",
                       "lava.tools.web._tavily_search"):
            patcher = unittest.mock.patch(target,
                                          side_effect=OSError("offline"))
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def _trace(self, answer: dict, name: str) -> int:
        return sum(1 for step in answer["tools"] if step["name"] == name)

    def test_hard_number_is_copied_verbatim(self):
        answer = self.agent.ask("how many claims were denied in 2023", "c1")
        self.assertIn("47", answer["text"])          # verbatim, no math
        self.assertTrue(answer["citations"])
        self.assertIn(answer["verdict"], ("SUPPORTED", "PARTIAL"))

    def test_comparison_answers_both_sides(self):
        answer = self.agent.ask("what is the difference between the "
                                "family plan and the individual plan", "c1")
        text = answer["text"]
        self.assertIn("$1500", text)                  # the family side
        self.assertIn("$3000", text)                  # the individual side
        self.assertEqual(self._trace(answer, "local_search"), 2)
        self.assertEqual(self._trace(answer, "read_file"), 2)

    def test_existence_yes_cites_the_span(self):
        answer = self.agent.ask("is there a section about appeals", "c1")
        self.assertTrue(answer["text"].startswith("Yes — "))
        self.assertTrue(answer["citations"])

    def test_existence_no_names_the_negative(self):
        answer = self.agent.ask("is there a vision benefit", "c1")
        self.assertTrue(answer["text"].startswith("No — "))
        self.assertIn("I searched", answer["text"])
        self.assertEqual(answer["verdict"], "UNSUPPORTED")

    def test_procedure_preserves_the_sequence(self):
        answer = self.agent.ask("what are the plan renewal steps", "c1")
        text = answer["text"]
        self.assertIn("First, log into the member portal", text)
        self.assertIn("Finally, wait for the confirmation email", text)
        self.assertLess(text.index("First,"), text.index("Finally,"))

    def test_doc_filter_miss_requeries_without_the_filter(self):
        answer = self.agent.ask("what is the deductible in "
                                "benefits2024.pdf", "c1")
        # the filter found nothing -> Step 4 dropped the FILTER, kept
        # the terms, and answered from the corpus
        self.assertEqual(self._trace(answer, "local_search"), 2)
        self.assertIn("$1500", answer["text"])
        self.assertNotEqual(answer["verdict"], "UNSUPPORTED")

    def test_the_gap_is_named_with_the_queries_that_ran(self):
        answer = self.agent.ask("what is the ceo compensation "
                                "philosophy", "c1")
        text = answer["text"]
        self.assertEqual(answer["verdict"], "UNSUPPORTED")
        self.assertIn("I searched", text)
        self.assertIn("'ceo compensation philosophy'", text)
        self.assertIn("'ceos compensations philosophies'", text)  # round 2
        self.assertEqual(self._trace(answer, "local_search"), 2)


if __name__ == "__main__":
    unittest.main()
