"""Dependency management — the autonomy stack's structure-choosing
mechanism, in both engines:

* the agentic loop's BATCH act — a decision's "calls" list fires the
  INDEPENDENT calls together and they run CONCURRENTLY (one decision,
  one observation per call, declared order); a hallucinated tool or a
  refused command inside a batch is a CONTAINED failure (an
  observation for that call, never a batch-killer), and the
  unsafe-command denylist applies per call;
* the deterministic planner's FORK group — the comparison plan's two
  searches share nothing (different queries, no placeholder between
  them), so they run concurrently while the reads that depend on them
  wait; seqs stay in declared order so the trace and the
  ``name#seq`` bookkeeping the placeholders read stay deterministic.

Choosing that structure — what runs together, what waits — IS the
planning; these tests pin that the choice exists and is honored, with
concurrent timings asserted generously (a slow host must fail these
for the right reason: sequentially, not flakily).
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from lava.agent import CORPUS_TOP_1, CORPUS_TOP_2, Agent, plan_tools
from lava.corpus import CorpusManager
from lava.tools import build_registry
from lava.tools.registry import Param, Tool, ToolRegistry, ToolContext
from lava.web.events import EventBus
from tests.fakes import FakeGateway

POLICY = """# Benefits guide

The Family plan deductible is $1500 per plan year. The Family plan
covers four members and includes dental cleanings twice per year. The
Individual plan deductible is $3000 per plan year, and the Individual
plan covers one member only. In 2023 the plan denied 47 claims for
missing prior authorization.
"""


def batch_reply(calls: list[dict], thought: str = "Together.") -> str:
    return json.dumps({"thought": thought, "calls": calls})


def _slow_tool(name: str, seconds: float, tag: str) -> Tool:
    def handler(args, ctx):
        time.sleep(seconds)
        return {"tag": tag, "slept": seconds}
    return Tool(name, f"sleeps {seconds}s", [], handler)


def make_agent(gateway, workspace: Path, *, registry=None) -> Agent:
    bus = EventBus()
    agent = Agent(registry or build_registry(), bus, None,
                  workspace=workspace, gateway=gateway)
    return agent


class BatchActTest(unittest.TestCase):
    """The loop's batch act: independent calls in ONE decision, run
    concurrently, observed in declared order."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name) / "workspace"
        self.workspace.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_independent_calls_run_concurrently(self):
        registry = ToolRegistry()
        registry.register(_slow_tool("slow_a", 0.8, "a"))
        registry.register(_slow_tool("slow_b", 0.8, "b"))
        gateway = FakeGateway([
            batch_reply([{"tool": "slow_a", "args": {}},
                         {"tool": "slow_b", "args": {}}]),
            '{"answer": "both ran."}'])
        agent = make_agent(gateway, self.workspace, registry=registry)
        t0 = time.monotonic()
        answer = agent.ask("compare a and b", "c1")
        elapsed = time.monotonic() - t0
        # sequential would be >= 1.6s; concurrent lands near one sleep
        self.assertLess(elapsed, 1.4)
        self.assertEqual(answer["type"], "answer")
        self.assertEqual([t["name"] for t in answer["tools"]],
                         ["slow_a", "slow_b"])       # declared order
        # ONE decision carried both calls (act), one answered (respond)
        self.assertEqual(len(gateway.calls), 2)

    def test_observations_and_citations_assemble_in_declared_order(self):
        registry = ToolRegistry()

        def fake_search(args, ctx):
            return {"results": [
                {"url": f"https://x.example.com/{args['query']}",
                 "title": args["query"], "published": ""}]}

        registry.register(Tool("search", "web search", [
            Param("query", "string", True, None, None)], fake_search,
            group="web"))
        gateway = FakeGateway([
            batch_reply([{"tool": "search",
                          "args": {"query": "alpha"}},
                         {"tool": "search",
                          "args": {"query": "beta"}}]),
            '{"answer": "Alpha [1] and beta [2]."}'])
        agent = make_agent(gateway, self.workspace, registry=registry)
        answer = agent.ask("what about alpha and beta", "c1")
        self.assertEqual(answer["citations"],
                         ["https://x.example.com/alpha",
                          "https://x.example.com/beta"])  # declared order
        self.assertIn("[1]", answer["text"])
        self.assertIn("[2]", answer["text"])

    def test_a_hallucinated_tool_in_a_batch_is_contained(self):
        registry = ToolRegistry()
        registry.register(_slow_tool("slow_a", 0.05, "a"))
        gateway = FakeGateway([
            batch_reply([{"tool": "slow_a", "args": {}},
                         {"tool": "made_up_tool", "args": {}}]),
            '{"answer": "one ran; the other failed"}'])
        agent = make_agent(gateway, self.workspace, registry=registry)
        answer = agent.ask("run both", "c1")
        # the good call still ran; the bad one is a FAILED observation
        self.assertEqual([t["name"] for t in answer["tools"]], ["slow_a"])
        observation = gateway.calls[-1][0][-1]["text"]
        self.assertIn("made_up_tool FAILED", observation)
        self.assertIn("slow_a", observation)      # both are observed

    def test_an_unsafe_command_in_a_batch_is_refused_per_call(self):
        registry = ToolRegistry()
        registry.register(_slow_tool("slow_a", 0.05, "a"))
        registry.register(Tool("bash", "run a command", [
            Param("command", "string", True, None, None)],
            lambda args, ctx: "ran", group="shell"))
        gateway = FakeGateway([
            batch_reply([{"tool": "bash",
                          "args": {"command": "rm -rf /"}},
                         {"tool": "slow_a", "args": {}}]),
            '{"answer": "refused the one, ran the other"}'])
        agent = make_agent(gateway, self.workspace, registry=registry)
        answer = agent.ask("wipe and run", "c1")
        # the denylist refuses the one call, not the whole batch
        self.assertEqual([t["name"] for t in answer["tools"]], ["slow_a"])
        observation = gateway.calls[-1][0][-1]["text"]
        self.assertIn("bash REFUSED", observation)

    def test_an_overlong_batch_is_capped_and_says_so(self):
        registry = ToolRegistry()
        for i in range(4):
            registry.register(_slow_tool(f"t{i}", 0.01, str(i)))
        gateway = FakeGateway([
            batch_reply([{"tool": f"t{i}", "args": {}} for i in range(4)]),
            '{"answer": "ran the first three"}'])
        agent = make_agent(gateway, self.workspace, registry=registry)
        answer = agent.ask("run everything", "c1")
        self.assertEqual([t["name"] for t in answer["tools"]],
                         ["t0", "t1", "t2"])
        observation = gateway.calls[-1][0][-1]["text"]
        self.assertIn("batch capped at 3", observation)

    def test_a_stop_during_a_batch_cuts_the_turn(self):
        registry = ToolRegistry()
        started = threading.Event()
        release = threading.Event()

        def slow(args, ctx):
            started.set()
            release.wait(10)
            return "finally done"

        registry.register(Tool("slow_a", "a slow tool", [], slow))
        registry.register(_slow_tool("slow_b", 0.01, "b"))
        gateway = FakeGateway([
            batch_reply([{"tool": "slow_a", "args": {}},
                         {"tool": "slow_b", "args": {}}]),
            '{"answer": "never reached"}'])
        agent = make_agent(gateway, self.workspace, registry=registry)
        result = {}

        def run():
            result["answer"] = agent.ask("do the slow things", "c1")

        thread = threading.Thread(target=run)
        thread.start()
        self.assertTrue(started.wait(5))
        agent.interrupt()                       # the Stop click's interrupt
        release.set()
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["answer"]["type"], "interrupted")


class ForkPlanTest(unittest.TestCase):
    """The deterministic planner's fork group: the comparison's two
    searches run concurrently, the dependent reads wait, and the
    answer is unchanged (both sides, aligned)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "data" / "policy.md").parent.mkdir(parents=True)
        (root / "data" / "policy.md").write_text(POLICY, encoding="utf-8")
        self.corpus = CorpusManager(root / "data")
        self.corpus.ingest("policy.md", "c1")
        self.workspace = root / "workspace"
        self.workspace.mkdir()
        self.ctx = ToolContext(workspace=self.workspace, chat_id="c1",
                               corpus=self.corpus)

    def tearDown(self):
        self.tmp.cleanup()

    def _slow_search_agent(self, seconds: float) -> Agent:
        """The real registry with local_search wrapped in a sleep —
        the concurrency is measurable, everything else stays real."""
        registry = build_registry()
        real = registry.get("local_search").handler

        def slow_local_search(args, ctx):
            time.sleep(seconds)
            return real(args, ctx)

        registry.register(Tool(
            "local_search", "retrieve from the indexed corpus", [
                Param("query", "string", True, None, "the query"),
                Param("limit", "integer", False, 6, None),
                Param("file", "string", False, None,
                      "restrict to one source"),
            ], slow_local_search, group="documents"))
        return Agent(registry, EventBus(), self.corpus,
                     workspace=self.workspace, gateway=None)

    def test_the_fork_searches_run_concurrently(self):
        agent = self._slow_search_agent(0.8)
        t0 = time.monotonic()
        answer = agent.ask("what is the difference between the family "
                          "plan and the individual plan", "c1")
        elapsed = time.monotonic() - t0
        # sequential searches would be >= 1.6s; the fork lands near one
        self.assertLess(elapsed, 1.4)
        # and the answer is unchanged: both sides, aligned, cited
        self.assertIn("$1500", answer["text"])
        self.assertIn("$3000", answer["text"])
        self.assertTrue(answer["citations"])

    def test_the_fork_trace_stays_in_declared_order(self):
        agent = self._slow_search_agent(0.01)
        answer = agent.ask("the family plan vs the individual plan", "c1")
        trace = [(step["seq"], step["name"]) for step in answer["tools"]]
        self.assertEqual(trace, [
            (1, "local_search"), (2, "local_search"),
            (3, "read_file"), (4, "read_file")])   # planned order
        seqs = [seq for seq, _name in trace]
        self.assertEqual(seqs, sorted(seqs))

    def test_the_plan_declares_the_dependency_structure(self):
        plan = plan_tools("the family plan vs the individual plan", self.ctx)
        self.assertEqual(plan[0][0], "fork")        # the searches share
        self.assertEqual([name for name, _ in plan[0][1]],   # nothing
                         ["local_search", "local_search"])
        self.assertEqual([step[0] for step in plan[1:]],     # the reads
                         ["read_file", "read_file"])         # wait
        self.assertEqual(plan[1][1]["path"], CORPUS_TOP_1)
        self.assertEqual(plan[2][1]["path"], CORPUS_TOP_2)

    def test_non_comparison_plans_stay_sequential(self):
        # a dependent chain (search then read) has no fork: the read
        # reads the search's placeholders, so it must wait
        plan = plan_tools("what is the family plan deductible", self.ctx)
        self.assertEqual([step[0] for step in plan],
                         ["local_search", "read_file"])


if __name__ == "__main__":
    unittest.main()
