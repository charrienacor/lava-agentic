"""The agentic loop — the genuine execution engine.

Understand → plan → select tools → execute → observe → evaluate →
continue or respond, driven by a scripted gateway and the REAL tool
registry (real ``write_file``, real ``bash``, in a temp workspace):
multi-step chains, adapting from bad steps, the JSON nudges, the
guardrails (steps, budget, cancel, the unsafe-command denylist), the
progress narration, citations, history in and history out, and the
honest degradations (gateway down before anything ran → the rules;
gateway down mid-loop → the extractive composer on the trace that
ran).
"""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from lava.agent import Agent
from lava.answer.citations import keep_cited
from lava.agentic import _param_repair_hint
from lava.llm import LLMUnavailable
from lava.tools import build_registry
from lava.tools.registry import Param, Tool, ToolRegistry
from lava.web.events import EventBus
from tests.fakes import FakeGateway


def make_agent(gateway, workspace: Path, *, history=None, config=None,
               registry=None) -> tuple[Agent, list[dict]]:
    bus = EventBus()
    events: list[dict] = []
    bus.subscribe(events.append)
    agent = Agent(registry or build_registry(), bus, None,
                  workspace=workspace, gateway=gateway, config=config,
                  history=history)
    return agent, events


def progress(events: list[dict]) -> list[dict]:
    return [e for e in events if e.get("type") == "agent_progress"]


def tool_events(events: list[dict]) -> list[dict]:
    return [e for e in events if e.get("type") == "tool"]


class AgenticLoopTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name) / "workspace"
        self.workspace.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    # -- the loop proper ------------------------------------------------ #

    def test_multi_step_chain_with_observations(self):
        """write -> verify by reading back -> answer: three LLM
        decisions, two tool calls, the observation of call 1 driving
        call 2, progress narrated throughout."""
        gateway = FakeGateway([
            '{"thought": "Writing the file.", "tool": "write_file", '
            '"args": {"path": "notes.txt", "content": "hello from lava"}}',
            '{"thought": "Checking the file landed.", "tool": "bash", '
            '"args": {"command": "cat notes.txt"}}',
            '{"answer": "Done — the file says hello from lava."}',
        ])
        agent, events = make_agent(gateway, self.workspace)
        answer = agent.ask("write notes.txt with hello from lava", "c1")

        self.assertEqual(answer["type"], "answer")
        self.assertEqual(answer["planner"], "agentic")
        self.assertEqual(answer["text"],
                         "Done — the file says hello from lava.")
        self.assertEqual(len(answer["tools"]), 2)
        self.assertTrue(all(t["status"] == "done" for t in answer["tools"]))
        self.assertEqual(
            [t["name"] for t in answer["tools"]], ["write_file", "bash"])
        self.assertTrue((self.workspace / "notes.txt").read_text().
                        startswith("hello from lava"))
        # the narration: one thought per act, spoken aloud by duplex
        self.assertEqual([p["text"] for p in progress(events)],
                         ["Writing the file.",
                          "Checking the file landed."])
        # the conversation the loop built: history + NEW REQUEST, then
        # each act's decision + its observation
        first_messages = gateway.calls[0][0]
        self.assertTrue(first_messages[-1]["text"].startswith(
            "NEW REQUEST: write notes.txt"))
        second_messages = gateway.calls[1][0]
        self.assertTrue(any("OBSERVATION — write_file ok" in m["text"]
                            for m in second_messages))
        self.assertTrue(any("hello from lava" in m["text"]
                            for m in second_messages))
        third_messages = gateway.calls[2][0]
        self.assertTrue(any("OBSERVATION — bash ok" in m["text"]
                            for m in third_messages))
        # the loop's system prompt carries the tool catalog
        self.assertIn("Tool catalog:", gateway.calls[0][1])
        self.assertIn("write_file", gateway.calls[0][1])

    def test_invalid_tool_becomes_an_observation_not_a_crash(self):
        gateway = FakeGateway([
            '{"thought": "Trying the thing.", "tool": "no_such_tool", '
            '"args": {"x": 1}}',
            '{"answer": "I could not run that one."}',
        ])
        agent, _ = make_agent(gateway, self.workspace)
        answer = agent.ask("use the thing", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(answer["tools"], [])      # nothing ran
        obs = " ".join(m["text"] for m in gateway.calls[1][0])
        self.assertIn("unknown tool", obs)
        # the repair says what the real tools are, so the next call
        # names one instead of guessing again
        self.assertIn("the tools are:", obs)
        self.assertIn("read_file", obs)

    def test_unknown_parameter_is_reported(self):
        gateway = FakeGateway([
            '{"thought": "Echoing.", "tool": "bash", '
            '"args": {"command": "echo hi", "bogus": true}}',
            '{"answer": "Fixed my arguments and moved on."}',
        ])
        agent, _ = make_agent(gateway, self.workspace)
        answer = agent.ask("echo hi", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(answer["tools"], [])      # validation refused it
        obs = " ".join(m["text"] for m in gateway.calls[1][0])
        self.assertIn("unknown parameters", obs)
        # the repair names the parameter the tool actually takes, in
        # the model's own vocabulary: what was wrong AND what is right
        self.assertIn("bash's parameters: command (required", obs)

    def test_missing_required_parameter_is_repaired_next_step(self):
        """THE dropped step of the log lines: a call missing 'path' is
        dropped — and the observation the model gets carries the
        tool's own schema (exact names, required, what each is for),
        so the NEXT call reissues it correctly instead of guessing a
        parameter name and dropping again. One step, one repair."""
        (self.workspace / "note.txt").write_text(
            "hello from lava", encoding="utf-8")
        gateway = FakeGateway([
            '{"thought": "Reading the file.", "tool": "read_file", '
            '"args": {}}',
            '{"thought": "Reading it with the right parameter.", '
            '"tool": "read_file", "args": {"path": "note.txt"}}',
            '{"answer": "The file says hello from lava."}',
        ])
        agent, _ = make_agent(gateway, self.workspace)
        answer = agent.ask("what does note.txt say", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(answer["planner"], "agentic")
        obs = " ".join(m["text"] for m in gateway.calls[1][0])
        self.assertIn("missing required parameter: path", obs)
        self.assertIn("read_file's parameters: "
                      "path (required, string)", obs)
        self.assertIn("Reissue the call with exactly those parameter "
                      "names", obs)
        # the repaired call ran and the answer stands on it
        self.assertEqual([t["name"] for t in answer["tools"]],
                         ["read_file"])
        self.assertTrue(all(t["status"] == "done"
                            for t in answer["tools"]))
        self.assertEqual(answer["text"],
                         "The file says hello from lava.")

    def test_repair_hint_is_the_catalogs_own_schema(self):
        """No-drift: the hint's every parameter name, required flag and
        help line come from the tool's one schema — the same schema
        the system prompt's catalog is built from — so a renamed or
        added parameter updates both together, and a tool that
        doesn't exist gets the tool list, never a made-up spec."""
        registry = build_registry()
        for name in registry.names():
            hint = _param_repair_hint(registry, name)
            for p in registry.schema(name)["params"]:
                self.assertIn(p["name"], hint)
                self.assertIn(f"{p['name']} (", hint)
                self.assertIn("required" if p["required"] else "optional",
                             hint)
        self.assertIsNone(registry.schema("no_such_tool"))
        self.assertIn("the tools are:",
                      _param_repair_hint(registry, "no_such_tool"))

    def test_unparseable_reply_gets_one_nudge(self):
        gateway = FakeGateway([
            "Sure! Let me think about how to do that…",
            '{"answer": "Got it back on protocol."}',
        ])
        agent, _ = make_agent(gateway, self.workspace)
        answer = agent.ask("do a thing", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(answer["text"], "Got it back on protocol.")
        self.assertEqual(len(gateway.calls), 2)
        self.assertIn("JSON", gateway.calls[1][0][-1]["text"])

    def test_fenced_json_is_fine(self):
        gateway = FakeGateway([
            '```json\n{"answer": "Fences are fine."}\n```',
        ])
        agent, _ = make_agent(gateway, self.workspace)
        answer = agent.ask("say something", "c1")
        self.assertEqual(answer["text"], "Fences are fine.")

    def test_two_unparseable_replies_then_forced_answer(self):
        gateway = FakeGateway([
            "I would rather chat freely.",
            "Still not JSON, sorry.",
            '{"answer": "Forced back on protocol."}',
        ])
        agent, _ = make_agent(gateway, self.workspace)
        answer = agent.ask("be strict", "c1")
        self.assertEqual(answer["text"], "Forced back on protocol.")
        # the third call carries the final-answer nudge
        self.assertIn("answer", gateway.calls[2][0][-1]["text"].lower())

    def test_step_budget_forces_an_answer(self):
        config = SimpleNamespace(agent_max_steps=2, agent_budget_s=60.0)
        gateway = FakeGateway([
            '{"thought": "One.", "tool": "bash", '
            '"args": {"command": "echo one"}}',
            '{"thought": "Two.", "tool": "bash", '
            '"args": {"command": "echo two"}}',
            '{"answer": "I did two things and that is my limit."}',
        ])
        agent, _ = make_agent(gateway, self.workspace, config=config)
        answer = agent.ask("keep working", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(len(answer["tools"]), 2)
        self.assertEqual(len(gateway.calls), 3)    # 2 acts + the nudge
        self.assertIn("No more tool steps", gateway.calls[2][0][-1]["text"])

    def test_step_budget_exhausted_degrades_to_the_trace(self):
        """The forced answer dies too (gateway down): the extractive
        composer answers from the tools that DID run."""
        config = SimpleNamespace(agent_max_steps=1, agent_budget_s=60.0)
        gateway = FakeGateway([
            '{"thought": "One is all I get.", "tool": "bash", '
            '"args": {"command": "echo extracted-fact"}}',
            LLMUnavailable("died on the forced answer"),
        ])
        agent, _ = make_agent(gateway, self.workspace, config=config)
        answer = agent.ask("extract the fact", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertIn("extracted-fact", answer["text"])
        self.assertEqual(len(answer["tools"]), 1)
        self.assertEqual(answer["planner"], "agentic")

    def test_context_pressure_warns_once_at_the_boundary(self):
        """The working set crossing the budget is the summarization
        boundary — the loop is TOLD to persist its findings (once per
        turn: a nag loop burns the context it warns about), and the
        turn still composes its answer."""
        registry = ToolRegistry()
        registry.register(Tool("big", "a big result", [],
                              lambda args, ctx: "x" * 3000))
        acts = ['{"thought": "Filling the window.", "tool": "big", '
               '"args": {}}'] * 9
        gateway = FakeGateway(acts + ['{"answer": "Done, noted."}'])
        agent, _ = make_agent(gateway, self.workspace, registry=registry)
        answer = agent.ask("keep working", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(len(answer["tools"]), 9)
        # exactly ONE observation carries the pressure warning, it
        # says what to do (note_write), and none after it repeats
        warned = [i for i, (msgs, _sys) in enumerate(gateway.calls)
                  if "CONTEXT" in msgs[-1]["text"]]
        self.assertEqual(len(warned), 1)
        self.assertIn("note_write", gateway.calls[warned[0]][0][-1]["text"])
        for i in range(warned[0] + 1, len(gateway.calls)):
            self.assertNotIn("CONTEXT",
                             gateway.calls[i][0][-1]["text"])

    def test_no_context_warning_below_the_budget(self):
        """The warning is the budget fraction, not a mood: a small
        turn on the default budget never warns; the same turn on a
        small budget does — measured against ctx.budget_chars."""
        registry = ToolRegistry()
        registry.register(Tool("big", "a big result", [],
                              lambda args, ctx: "x" * 3000))
        from lava.tools.registry import ToolContext

        def run_on_budget(budget: int) -> None:
            gateway = FakeGateway([
                '{"thought": "One big look.", "tool": "big", '
                '"args": {}}',
                '{"answer": "Saw it."}'])
            agent, _ = make_agent(gateway, self.workspace,
                                  registry=registry)
            ctx = ToolContext(workspace=self.workspace, chat_id="c1",
                              budget_chars=budget)
            answer = agent.loop.run("look big", ctx, threading.Event())
            self.assertEqual(answer["type"], "answer")
            observation = gateway.calls[1][0][-1]["text"]
            if budget < 10_000:
                self.assertIn("CONTEXT", observation)
                self.assertIn("note_write", observation)
            else:
                self.assertNotIn("CONTEXT", observation)

        run_on_budget(24_000)      # the default: no false alarm
        run_on_budget(3_000)       # over the fraction: warned once

    def test_gateway_dies_midloop_composes_from_the_trace(self):
        gateway = FakeGateway([
            '{"thought": "Running it.", "tool": "bash", '
            '"args": {"command": "echo partial-result"}}',
            LLMUnavailable("mid-loop death"),
        ])
        agent, _ = make_agent(gateway, self.workspace)
        answer = agent.ask("run the thing", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertIn("partial-result", answer["text"])
        self.assertEqual(len(answer["tools"]), 1)

    def test_gateway_dead_before_anything_ran_uses_the_rules(self):
        gateway = FakeGateway([LLMUnavailable("dead on arrival")])
        agent, _ = make_agent(gateway, self.workspace)
        answer = agent.ask("status", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(answer["planner"], "rules")
        self.assertIn("Toolkit", answer["text"])   # context_status answered

    def test_no_gateway_at_all_uses_the_rules(self):
        agent, _ = make_agent(FakeGateway(available=False), self.workspace)
        self.assertIsNone(agent.loop)
        self.assertEqual(agent.planner_kind, "rules")
        answer = agent.ask("status", "c1")
        self.assertEqual(answer["planner"], "rules")

    def test_unsafe_bash_is_refused_not_run(self):
        gateway = FakeGateway([
            '{"thought": "Wiping it.", "tool": "bash", '
            '"args": {"command": "rm -rf /"}}',
            '{"answer": "I will not run destructive commands."}',
        ])
        agent, events = make_agent(gateway, self.workspace)
        answer = agent.ask("wipe the disk", "c1")
        self.assertEqual(answer["type"], "answer")
        self.assertEqual(answer["tools"], [])      # refused, never ran
        self.assertTrue(any("REFUSED" in m["text"]
                            for m in gateway.calls[1][0]))
        self.assertEqual(tool_events(events), [])

    # -- interruption --------------------------------------------------- #

    def test_barge_in_cuts_the_loop_mid_tool(self):
        """The Stop a barge-in sends must cut a running tool and the
        thinking with it — not just skip the next tool."""
        started = threading.Event()
        release = threading.Event()

        def slow(args, ctx):
            started.set()
            release.wait(10)
            return "finally done"

        registry = ToolRegistry()
        registry.register(Tool("slow", "a slow tool", [], slow))
        gateway = FakeGateway([
            '{"thought": "Taking my time.", "tool": "slow", "args": {}}',
            '{"answer": "should never be reached"}',
        ])
        agent, _ = make_agent(gateway, self.workspace, registry=registry)

        result = {}

        def run():
            result["answer"] = agent.ask("do the slow thing", "c1")

        thread = threading.Thread(target=run)
        thread.start()
        self.assertTrue(started.wait(5))
        agent.interrupt()                    # the barge-in's Stop
        release.set()
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["answer"]["type"], "interrupted")
        self.assertEqual(len(gateway.calls), 1)   # no second decision

    # -- progress + citations ------------------------------------------- #

    def test_citations_numbered_from_the_observations(self):
        registry = ToolRegistry()

        def fake_search(args, ctx):
            return {"results": [
                {"url": "https://example.com/a", "title": "A",
                 "published": "2026-11-01"},
                {"url": "https://example.com/b", "title": "B"},
                {"url": "https://example.com/c", "title": "C"}]}

        def fake_fetch(args, ctx):
            return {"url": str(args.get("url")),
                    "text": "The fact, sourced and dated."}

        registry.register(Tool("search", "web search", [
            Param("query", "string", True, None, None)], fake_search,
            group="web"))
        registry.register(Tool("fetch_content", "fetch a page", [
            Param("url", "string", True, None, None)], fake_fetch,
            group="web"))
        gateway = FakeGateway([
            '{"thought": "Searching the web.", "tool": "search", '
            '"args": {"query": "the fact"}}',
            '{"thought": "Reading the top result.", "tool": '
            '"fetch_content", "args": {"url": "https://example.com/a"}}',
            '{"answer": "The fact, sourced and dated. [1] [2]"}',
        ])
        agent, _ = make_agent(gateway, self.workspace, registry=registry)
        answer = agent.ask("what is the fact?", "c1")
        # the observation's numbered sources are [a, b, c]; the answer
        # cites [1] and [2] only — the third url was a lead, not a
        # reference, and must not ship below the bubble
        self.assertEqual(answer["citations"],
                         ["https://example.com/a", "https://example.com/b"])
        # the fetch's observation numbers the fetched page itself
        self.assertTrue(any("sources: [1] https://example.com/a" in m["text"]
                            for m in gateway.calls[1][0]))

    def test_a_file_the_loop_read_cites_by_name(self):
        # Gate 5's 'local files by name': a read_file that never went
        # through local_search is still a local document that
        # contributed — its citation is the file's own name, and the
        # [1] marker the model writes for it survives the post-check
        # instead of being stripped as hallucinated
        registry = ToolRegistry()

        def fake_read(args, ctx):
            return {"path": "/corpus/policy.pdf",
                    "content": "The Family plan deductible is $1500 per "
                               "plan year."}

        registry.register(Tool("read_file", "read a file", [
            Param("path", "string", True, None, None)], fake_read))
        gateway = FakeGateway([
            '{"thought": "Reading the policy.", "tool": "read_file", '
            '"args": {"path": "policy.pdf"}}',
            '{"answer": "The Family plan deductible is $1500 per plan '
            'year. [1]"}',
        ])
        agent, _ = make_agent(gateway, self.workspace, registry=registry)
        answer = agent.ask("what is the family plan deductible", "c1")
        self.assertEqual(answer["citations"], ["policy.pdf"])
        self.assertIn("[1]", answer["text"])

    def test_an_existing_hit_citation_wins_over_the_bare_name(self):
        # a retrieval hit already says "policy.pdf p. 2" — the same
        # file read again does not add a second, blunter row for it
        registry = ToolRegistry()

        def fake_hits(args, ctx):
            return {"hits": [{"citation": "policy.pdf p. 2",
                              "file": "policy.pdf", "score": 0.9,
                              "bm25": 1.0, "dense": 0.2, "chunk_id": 0,
                              "text": "deductible $1500"}]}

        def fake_read(args, ctx):
            return {"path": "/corpus/policy.pdf",
                    "content": "The Family plan deductible is $1500."}

        registry.register(Tool("local_search", "retrieve", [
            Param("query", "string", True, None, None)], fake_hits,
            group="documents"))
        registry.register(Tool("read_file", "read a file", [
            Param("path", "string", True, None, None)], fake_read))
        gateway = FakeGateway([
            '{"thought": "Retrieving.", "tool": "local_search", '
            '"args": {"query": "family plan deductible"}}',
            '{"thought": "Reading it.", "tool": "read_file", '
            '"args": {"path": "policy.pdf"}}',
            '{"answer": "The Family plan deductible is $1500. [1] [2]"}',
        ])
        agent, _ = make_agent(gateway, self.workspace, registry=registry)
        answer = agent.ask("what is the family plan deductible", "c1")
        self.assertEqual(answer["citations"], ["policy.pdf p. 2"])

    def test_progress_never_fires_for_a_direct_answer(self):
        gateway = FakeGateway(['{"answer": "just chatting, no tools"}'])
        agent, events = make_agent(gateway, self.workspace)
        answer = agent.ask("hi there", "c1")
        self.assertEqual(answer["text"], "just chatting, no tools")
        self.assertEqual(answer["tools"], [])
        self.assertEqual(progress(events), [])

    # -- the post-generation citation check -------------------------------- #

    def _search_registry(self):
        registry = ToolRegistry()

        def fake_search(args, ctx):
            return {"results": [
                {"url": "https://example.com/a", "title": "A"},
                {"url": "https://example.com/b", "title": "B"},
                {"url": "https://example.com/c", "title": "C"}]}

        registry.register(Tool("search", "web search", [
            Param("query", "string", True, None, None)], fake_search,
            group="web"))
        return registry

    def test_hallucinated_markers_are_stripped_kept_markers_survive(self):
        """A [n] marker that resolves to nothing a tool returned is a
        hallucinated citation — it goes before the answer ships; the
        resolvable markers stay."""
        registry = self._search_registry()
        gateway = FakeGateway([
            '{"thought": "Searching the web.", "tool": "search", '
            '"args": {"query": "the fact"}}',
            '{"answer": "One real fact. [1] Another one. [2] A made-up '
            'one. [7]"}',
        ])
        agent, _ = make_agent(gateway, self.workspace, registry=registry)
        answer = agent.ask("what is the fact?", "c1")
        self.assertIn("[1]", answer["text"])
        self.assertIn("[2]", answer["text"])
        self.assertNotIn("[7]", answer["text"])   # only 3 sources exist
        # source 3 is never cited: it goes too — a source nothing cites
        # is not a reference either
        self.assertEqual(answer["citations"],
                         ["https://example.com/a", "https://example.com/b"])

    def test_markers_without_any_sources_all_go(self):
        """A direct answer (no tools, no sources) that 'cites' anyway:
        every marker is a hallucination, every one goes."""
        gateway = FakeGateway([
            '{"answer": "Sure thing. [2] I know this. [9]"}',
        ])
        agent, _ = make_agent(gateway, self.workspace)
        answer = agent.ask("tell me something", "c1")
        self.assertNotIn("[2]", answer["text"])
        self.assertNotIn("[9]", answer["text"])
        self.assertEqual(answer["citations"], [])

    def test_uncited_source_drops_and_markers_renumber(self):
        """All markers resolve, but the answer never cites source 2: the
        url goes, and [3] renumbers to [2] so the bubble's markers and
        the references row below it stay aligned."""
        registry = self._search_registry()
        gateway = FakeGateway([
            '{"thought": "Searching the web.", "tool": "search", '
            '"args": {"query": "the fact"}}',
            '{"answer": "One real fact. [1] And a second. [3]"}',
        ])
        agent, _ = make_agent(gateway, self.workspace, registry=registry)
        answer = agent.ask("what is the fact?", "c1")
        self.assertEqual(answer["text"],
                         "One real fact. [1] And a second. [2]")
        self.assertEqual(answer["citations"],
                         ["https://example.com/a", "https://example.com/c"])

    # -- history in, history out ----------------------------------------- #

    def test_history_feeds_the_loop(self):
        from lava.history import ConversationHistory
        history = ConversationHistory(self.workspace.parent / "hist")
        history.add_user("make it a pdf", "c1")
        history.add_assistant("done, report.pdf created", "c1")
        gateway = FakeGateway(['{"answer": "the previous file was '
                               'report.pdf"}'])
        agent, _ = make_agent(gateway, self.workspace, history=history)
        answer = agent.ask("actually make that one a csv instead", "c1")
        self.assertEqual(answer["type"], "answer")
        messages = gateway.calls[0][0]
        self.assertTrue(any("report.pdf" in m["text"] for m in messages))
        self.assertTrue(messages[-1]["text"].endswith(
            "actually make that one a csv instead"))
        self.assertEqual(len(messages), 3)    # 2 history + the new request

    def test_turn_lands_in_history(self):
        from lava.history import ConversationHistory
        history = ConversationHistory(self.workspace.parent / "hist")
        gateway = FakeGateway(['{"answer": "recorded"}'])
        agent, _ = make_agent(gateway, self.workspace, history=history)
        agent.ask("remember me saying this", "c1")
        turns = history.recent("c1")
        self.assertEqual([t["role"] for t in turns], ["user", "assistant"])
        self.assertEqual(turns[0]["text"], "remember me saying this")
        self.assertEqual(turns[1]["text"], "recorded")

    def test_rules_fallback_turn_lands_in_history_marked(self):
        from lava.history import ConversationHistory
        history = ConversationHistory(self.workspace.parent / "hist")
        gateway = FakeGateway([])            # dies instantly -> rules
        agent, _ = make_agent(gateway, self.workspace, history=history)
        answer = agent.ask("status", "c1")
        self.assertEqual(answer["planner"], "rules")
        turns = history.recent("c1")
        self.assertEqual([t["role"] for t in turns], ["user", "assistant"])

    # -- serialization ---------------------------------------------------- #

    def test_second_concurrent_ask_is_busy(self):
        from lava.web.server import AskBusyError
        started = threading.Event()
        release = threading.Event()

        def slow(args, ctx):
            started.set()
            release.wait(10)
            return "done"

        registry = ToolRegistry()
        registry.register(Tool("slow", "a slow tool", [], slow))
        gateway = FakeGateway([
            '{"thought": "Holding the turn.", "tool": "slow", "args": {}}',
            '{"answer": "done"}',
        ])
        agent, _ = make_agent(gateway, self.workspace, registry=registry)

        thread = threading.Thread(
            target=lambda: agent.ask("first", "c1"))
        thread.start()
        self.assertTrue(started.wait(5))
        with self.assertRaises(AskBusyError):
            agent.ask("second", "c1")
        release.set()
        thread.join(timeout=10)


# -- keep_cited: the source-side of the citation check --------------- #

class KeepCitedTest(unittest.TestCase):
    """lava.answer.citations.keep_cited — the post-check's other half:
    a source no [n] marker points at is not a reference."""

    def test_uncited_sources_drop_and_markers_renumber(self):
        text, cites, dropped = keep_cited(
            "A fact. [1] Another. [3]", ["a", "b", "c"])
        self.assertEqual(text, "A fact. [1] Another. [2]")
        self.assertEqual(cites, ["a", "c"])
        self.assertEqual(dropped, 1)

    def test_all_cited_is_untouched(self):
        text, cites, dropped = keep_cited(
            "A fact. [1] Another. [2]", ["a", "b"])
        self.assertEqual(text, "A fact. [1] Another. [2]")
        self.assertEqual(cites, ["a", "b"])
        self.assertEqual(dropped, 0)

    def test_repeated_marker_keeps_one_reference(self):
        text, cites, dropped = keep_cited(
            "A fact. [1] Again [1] twice", ["a", "b"])
        self.assertEqual(text, "A fact. [1] Again [1] twice")
        self.assertEqual(cites, ["a"])
        self.assertEqual(dropped, 1)

    def test_no_markers_drops_every_citation(self):
        text, cites, dropped = keep_cited(
            "A fact with no markers at all.", ["a", "b"])
        self.assertEqual(text, "A fact with no markers at all.")
        self.assertEqual(cites, [])
        self.assertEqual(dropped, 2)

    def test_unresolvable_marker_strips_and_lone_citation_renumbers(self):
        """[9] resolves to nothing and goes with its space; the lone
        surviving marker renumbers to the head of the shrunken list."""
        text, cites, dropped = keep_cited(
            "A fact. [9] And another. [2]", ["a", "b"])
        self.assertEqual(text, "A fact. And another. [1]")
        self.assertEqual(cites, ["b"])
        self.assertEqual(dropped, 1)

    def test_no_citations_strips_all_markers(self):
        text, cites, dropped = keep_cited("A fact. [2] [3]", [])
        self.assertEqual(text, "A fact.")
        self.assertEqual(cites, [])
        self.assertEqual(dropped, 0)


if __name__ == "__main__":
    unittest.main()
