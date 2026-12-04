"""The agentic loop — the genuine execution engine.

Understand → plan → select tools → execute → observe → evaluate →
continue or respond, driven by a scripted gateway and the REAL tool
registry (real ``write_file``, real ``bash``, in a temp workspace):
multi-step chains, adapting from bad steps, the JSON nudges, the
guardrails (steps, budget, cancel, the unsafe-command denylist), the
progress narration, citations, the host clock the recency discipline
needs, history in and history out, and the honest degradations (gateway
down before anything ran → the rules; gateway down mid-loop → the
extractive composer on the trace that ran).
"""

from __future__ import annotations

import tempfile
import threading
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from lava.agent import Agent
from lava.answer.citations import keep_cited
from lava.agentic import _fold_for_window, _param_repair_hint
from lava.llm import LLMUnavailable
from lava.tools import build_registry
from lava.tools.registry import (Param, Tool, ToolContext,
                                   ToolRegistry)
from lava.web.events import EventBus
from tests.fakes import FakeGateway
from tests.test_web import _swapped_config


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
        # the narration: one thought per act, published as agent_progress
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

    def test_the_system_prompt_carries_the_current_clock(self):
        """The recency discipline's missing fact, shipped per turn: the
        model is told WHEN now is — the host machine's own clock,
        restated on every ask (a boot-time stamp would silently age on
        a long-running server), so "today" and "is this current?"
        resolve against the real date, not training time."""
        gateway = FakeGateway([
            '{"answer": "It is today."}',
            '{"answer": "Still today."}',
        ])
        agent, _ = make_agent(gateway, self.workspace)
        agent.ask("what day is it", "c1")
        system = gateway.calls[0][1]
        self.assertIn("CURRENT CLOCK:", system)
        self.assertIn(date.today().isoformat(), system)
        # every turn restates it — the clock is per-ask, never boot time
        agent.ask("and now?", "c2")
        self.assertIn("CURRENT CLOCK:", gateway.calls[-1][1])
        self.assertIn(date.today().isoformat(), gateway.calls[-1][1])

    def test_the_window_folds_when_the_set_crosses_the_budget(self):
        """The 95% boundary is mechanical, not counsel: the oldest
        observations fold into store-backed one-liners (each full text
        behind its result_read pointer — the same store the tools'
        oversized results use), and EVERY gateway call the loop makes
        carries at most the budget. The 80% line advises the model to
        persist; this is the code that acts when advice is not enough."""
        command = "printf 'A%.0s' {1..1900}"
        decision = ('{"thought": "Reading big thing %d.", "tool": '
                    '"bash", "args": {"command": "%s"}}')
        steps = [decision % (i + 1, command) for i in range(4)]
        steps.append('{"answer": "done — four big reads."}')
        gateway = FakeGateway(steps)
        agent, _ = make_agent(gateway, self.workspace)
        ctx = ToolContext(workspace=self.workspace, budget_chars=6000)
        answer = agent.loop.run("read four big things", ctx,
                                threading.Event())
        self.assertEqual(answer["type"], "answer")
        # the invariant proper context engineering buys: no gateway
        # call ever carries more than the budget — the code folds, the
        # window never silently overflows
        payloads = [sum(len(m["text"]) for m in messages)
                    for messages, _system in gateway.calls]
        self.assertTrue(all(p <= 6000 for p in payloads), msg=payloads)
        texts = [m["text"] for messages, _s in gateway.calls
                 for m in messages]
        # the oldest observation folded, behind a REAL store pointer
        folded = [t for t in texts
                  if t.startswith("[folded observation")]
        self.assertTrue(folded, msg=texts[:6])
        rid = folded[0].split("result_read ")[1].split()[0]
        full = ctx.results.get(rid)
        self.assertIsNotNone(full)           # paged back whole
        self.assertTrue(full.startswith("OBSERVATION — bash ok:"))
        # the model is told what happened, in an observation
        self.assertTrue(any("CONTEXT FOLDED" in t for t in texts))
        # the newest observation rides verbatim — the A-run visible
        self.assertTrue(any(t.startswith("OBSERVATION — bash ok:")
                            and "AAAAA" in t for t in texts))

    def test_folds_oldest_keeps_newest_and_the_store_holds_the_rest(self):
        """The fold itself, unit-level: oldest observations fold into
        pointer-bearing one-liners whose FULL text lands in the turn's
        ResultStore, the newest observation stays verbatim, echoes
        fold to act lines, and a fold that would not shrink a message
        never happens (a fold must pay for itself)."""
        ctx = ToolContext(workspace=Path("."))
        ctx.budget_chars = 6000
        echo = ('{"thought": "step one.", "tool": "bash", '
                '"args": {"command": "ls -la of a directory"}}')
        messages = [
            {"role": "user", "text": "NEW REQUEST: x"},
            {"role": "assistant", "text": echo},
            {"role": "user", "text": "OBSERVATION — bash ok: " + "B" * 1900},
            {"role": "assistant", "text": echo},
            {"role": "user", "text": "OBSERVATION — bash ok: " + "C" * 1900},
            {"role": "assistant", "text": echo},
            {"role": "user", "text": "OBSERVATION — bash ok: " + "D" * 1900},
        ]
        folded = _fold_for_window(messages, ctx, incoming_len=1900)
        # the two big old observations folded; the tiny echoes did not
        # (a 74-char echo would not pay for its one-liner)
        self.assertEqual(folded, 2)
        self.assertTrue(messages[-1]["text"].endswith("D" * 100))
        first_fold = messages[2]["text"]
        self.assertTrue(first_fold.startswith("[folded observation"))
        rid = first_fold.split("result_read ")[1].split()[0]
        stored = ctx.results.get(rid)
        self.assertTrue(stored.startswith("OBSERVATION — bash ok: BBBB"))
        payload = sum(len(m["text"]) for m in messages)
        self.assertLess(payload, 2600)      # two obs down to pointers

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
        # exactly ONE observation carries the 80% warning, it says what
        # to do (note_write), and none after it repeats. The 95% FOLD
        # note is separate machinery and may appear later — folding is
        # as-needed, the warning is once-per-turn
        warned = [i for i, (msgs, _sys) in enumerate(gateway.calls)
                  if "FULL" in msgs[-1]["text"]]
        self.assertEqual(len(warned), 1)
        self.assertIn("note_write", gateway.calls[warned[0]][0][-1]["text"])
        for i in range(warned[0] + 1, len(gateway.calls)):
            self.assertNotIn("FULL",
                             gateway.calls[i][0][-1]["text"])
        # and the fold machinery kept the window honest: no call ever
        # carried more than the budget
        payloads = [sum(len(m["text"]) for m in msgs)
                    for msgs, _sys in gateway.calls]
        self.assertTrue(all(p <= 24000 for p in payloads),
                        msg=payloads)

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

    def test_stop_cuts_the_loop_mid_tool(self):
        """The Stop button's interrupt must cut a running tool and the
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
        agent.interrupt()                    # the Stop click's interrupt
        release.set()
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["answer"]["type"], "interrupted")
        self.assertEqual(len(gateway.calls), 1)   # no second decision

    def test_a_preset_cancel_ends_the_turn_before_it_plans(self):
        """The Stop that beat the turn's start: the web server hands
        ``ask`` the event it made when the ask was dispatched, and a
        click that crossed the wire first leaves it already set — the
        turn must end interrupted without one gateway call or one tool
        (this is the chatbox Stop working before the response has
        started generating: the click can never race past the turn)."""
        cancel = threading.Event()
        cancel.set()                # the click landed first
        gateway = FakeGateway(['{"answer": "should never run"}'])
        agent, _ = make_agent(gateway, self.workspace)

        result = agent.ask("anything at all", "c1", cancel=cancel)

        self.assertEqual(result["type"], "interrupted")
        self.assertEqual(result["chat_id"], "c1")
        self.assertEqual(gateway.calls, [])   # the model was never asked

    def test_an_adopted_cancel_is_the_event_the_stop_button_sets(self):
        """One event, both ends: a caller-handed cancel is the SAME
        object the interrupt bridge sets — the server's dispatch-time
        event, the turn's own cancel, and the Stop button's target are
        one thing, so a click mid-turn cuts the turn through it."""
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
        cancel = threading.Event()
        result = {}

        def run():
            result["answer"] = agent.ask("do the slow thing", "c1",
                                         cancel=cancel)

        thread = threading.Thread(target=run)
        thread.start()
        self.assertTrue(started.wait(5))
        agent.interrupt()                # the bridge: sets the ADOPTED event
        release.set()
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertTrue(cancel.is_set())     # the caller's own object was cut
        self.assertEqual(result["answer"]["type"], "interrupted")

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

    def test_old_history_folds_answers_recent_ride_whole(self):
        """The opening set is graduated, not raw: the recent turns
        ride verbatim (a follow-up resolves from them), the older
        answers fold to digests with the fold said — and the QUESTIONS
        always ride whole, because a reference resolves from the ask,
        never from the answer."""
        from lava.history import ConversationHistory
        history = ConversationHistory(self.workspace.parent / "hist2")
        long_answer = "filler " * 100 + "END."
        for i in range(3):            # three OLD pairs
            history.add_user(f"old question {i} about topic{i}", "c1")
            history.add_assistant(f"OLDANSWER{i} " + long_answer, "c1")
        for i in range(2):            # two RECENT pairs
            history.add_user(f"new question {i} about topic{i}", "c1")
            history.add_assistant(f"RECENTANSWER{i} " + long_answer, "c1")
        gateway = FakeGateway(['{"answer": "ok"}'])
        agent, _ = make_agent(gateway, self.workspace, history=history)
        agent.ask("what did we cover", "c1")
        messages = gateway.calls[0][0]
        old = [m for m in messages
               if m["role"] == "assistant" and "OLDANSWER" in m["text"]]
        recent = [m for m in messages
                  if m["role"] == "assistant" and "RECENTANSWER" in m["text"]]
        self.assertEqual(len(old), 3)
        self.assertEqual(len(recent), 2)
        for m in old:                 # folded, with the fold said
            self.assertTrue(m["text"].endswith("…[folded for the window]"),
                            msg=m["text"][-60:])
            self.assertLess(len(m["text"]), 240 + 30)
        for m in recent:              # the recent answers ride whole
            self.assertTrue(m["text"].endswith("END."))
            self.assertGreater(len(m["text"]), 700)
        # every QUESTION rides whole — old and recent alike
        for i in range(3):
            self.assertTrue(any(m["text"] == f"old question {i} about "
                                            f"topic{i}"
                                for m in messages))
        self.assertEqual(len(messages), 10 + 1)   # 5 pairs + the ask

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

    def test_second_concurrent_ask_preempts_the_first(self):
        # FULL DUPLEX: the user talking over a generating answer is the
        # normal case — the new ask preempts the running turn (its
        # cancel event fires at every seam, it unwinds as "interrupted")
        # instead of refusing the user's words with "a turn is already
        # running". The old behavior dropped spoken utterances mid-turn.
        started = threading.Event()
        release = threading.Event()
        first: dict = {}

        def slow(args, ctx):
            started.set()
            release.wait(10)
            return "stale partial"

        registry = ToolRegistry()
        registry.register(Tool("slow", "a slow tool", [], slow))
        gateway = FakeGateway([
            '{"thought": "Holding the turn.", "tool": "slow", "args": {}}',
            '{"answer": "the new answer"}',
        ])
        agent, _ = make_agent(gateway, self.workspace, registry=registry)

        thread = threading.Thread(
            target=lambda: first.update(agent.ask("first", "c1")))
        thread.start()
        self.assertTrue(started.wait(5))
        second = agent.ask("second", "c1")     # preempts, does not refuse
        release.set()
        thread.join(timeout=10)

        self.assertEqual(first.get("type"), "interrupted")
        self.assertEqual(second.get("outcome"), "ANSWERED")
        self.assertIn("the new answer", second.get("text", ""))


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


class LoopWordsAreDataTest(unittest.TestCase):
    """The loop's runtime words are prompts.yaml's, never literals in
    the Python: the protocol nudge, the forced-final nudge, the 80%
    context counsel and the 95% fold notice, and the bash-refusal
    sentence — swap the file's words and the loop SAYS the file's
    (the same proof the composer's labels get), with the mechanism
    envelopes ("OBSERVATION — …") staying the code's."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name) / "workspace"
        self.workspace.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _messages_texts(self, gateway) -> list[str]:
        return [m["text"] for msgs, _sys in gateway.calls for m in msgs]

    def test_the_json_nudge_words_follow_the_file(self):
        with _swapped_config(prompts_edits={
                "That reply was not a single JSON object.":
                "Fence your reply as ONE JSON object."}):
            gateway = FakeGateway([
                "I would rather chat freely.",
                '{"answer": "Back on protocol."}',
            ])
            agent, _ = make_agent(gateway, self.workspace)
            answer = agent.ask("be strict", "c1")
        self.assertEqual(answer["text"], "Back on protocol.")
        nudge = gateway.calls[1][0][-1]["text"]
        self.assertIn("Fence your reply as ONE JSON object.", nudge)
        self.assertNotIn("not a single JSON object", nudge)

    def test_the_final_nudge_words_follow_the_file(self):
        with _swapped_config(prompts_edits={
                "No more tool steps are available.":
                "The steps are spent."}):
            config = SimpleNamespace(agent_max_steps=2,
                                      agent_budget_s=60.0)
            gateway = FakeGateway([
                '{"thought": "One.", "tool": "bash", '
                '"args": {"command": "echo one"}}',
                '{"thought": "Two.", "tool": "bash", '
                '"args": {"command": "echo two"}}',
                '{"answer": "I did two things."}',
            ])
            agent, _ = make_agent(gateway, self.workspace, config=config)
            agent.ask("keep working", "c1")
        final = gateway.calls[2][0][-1]["text"]
        self.assertIn("The steps are spent.", final)
        self.assertNotIn("No more tool steps", final)

    def test_the_pressure_and_fold_words_follow_the_file(self):
        registry = ToolRegistry()
        registry.register(Tool("big", "a big result", [],
                              lambda args, ctx: "x" * 3000))
        acts = ['{"thought": "Filling the window.", "tool": "big", '
                '"args": {}}'] * 9
        with _swapped_config(prompts_edits={
                "CONTEXT {percent}% FULL": "WINDOW {percent}% NEARLY FULL",
                "CONTEXT FOLDED": "WINDOW FOLDED"}):
            gateway = FakeGateway(acts + ['{"answer": "Done."}'])
            agent, _ = make_agent(gateway, self.workspace,
                                  registry=registry)
            answer = agent.ask("keep working", "c1")
        self.assertEqual(answer["type"], "answer")
        texts = self._messages_texts(gateway)
        # the counsel carries the file's words, slot filled by the loop
        counsel = [t for t in texts if "NEARLY FULL" in t]
        self.assertTrue(counsel, msg="no counsel found in the turn")
        self.assertRegex(counsel[0], r"WINDOW \d+% NEARLY FULL")
        # no code-written counsel leaked beside the file's words: the
        # old opening ("CONTEXT …") appears nowhere in the messages
        self.assertNotIn("CONTEXT", "".join(texts))
        # the fold notice follows the file too — and it fired
        self.assertTrue(any("WINDOW FOLDED" in t for t in texts))
        self.assertNotIn("CONTEXT FOLDED", "".join(texts))

    def test_the_bash_refusal_sentence_follows_the_file(self):
        with _swapped_config(prompts_edits={
                "that command can break the host":
                "that command could wreck this whole machine"}):
            gateway = FakeGateway([
                '{"thought": "Cleaning up.", "tool": "bash", '
                '"args": {"command": "rm -rf /"}}',
                '{"answer": "I refused that."}',
            ])
            agent, _ = make_agent(gateway, self.workspace)
            answer = agent.ask("run rm -rf /", "c1")
        self.assertEqual(answer["text"], "I refused that.")
        texts = self._messages_texts(gateway)
        # the envelope is the loop's (mechanism), the sentence the
        # file's (tone) — both ride the observation the model adapts to
        self.assertTrue(any(t.startswith(
            "OBSERVATION — bash REFUSED: that command could wreck")
            for t in texts))
        self.assertNotIn("can break the host", "".join(texts))


if __name__ == "__main__":
    unittest.main()
