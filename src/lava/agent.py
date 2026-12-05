"""The tool-using agent: one ask -> worked to completion -> answered.

The web server's ``ask`` callback runs HERE (a worker thread; see
lava/web/server.py). A turn is:

  1. a fresh ``ToolContext`` for the chat scope (its own cancel event —
     the UI's Stop must cut a long bash run, not
     just the next tool);
  2. Gate 1's conversation rows BEFORE either planner (``_pre_triage``):
     a repeat of an ask this chat already got ANSWERED replays that
     answer (zero calls), and a lone reference ("the second one") with
     nothing behind it gets exactly one clarifying question — both
     whichever planner would have run, because a tool call there is
     noise, never help;
  3. THE AGENTIC LOOP (``lava.agentic.AgenticLoop``) when an LLM
     gateway is configured: understand → plan → select tools → execute
     → observe → evaluate → continue or respond. One LLM decision at a
     time, each validated against the registry before it runs, each
     tool's result fed back as the observation the next decision reads
     — a genuine loop, not a canned script of hardcoded responses;
  4. the deterministic planner (``plan_tools`` below) when there is no
     gateway (the $0/offline story): the same tools through the same
     registry and the same trace, planned by rules instead — triaged
     the same Gate 1 way (meta asks plan nothing; internal facts stay
     in the corpus even when a recency marker whispers "web"), and the
     claim-verification fork's public arm carried through: a PUBLIC ask
     with nothing indexed behind it searches the web outright, and a
     corpus that comes back empty after its re-query round escalates
     to it (the engine picked by whether the fact moves — news, dated;
     web, undated — then the primary page AND a different-site
     corroborator fetched concurrently, the cross-reference) — while an
     internal miss stays the named gap it always was;
  5. every call — either path — runs through ``_call``: each publishes
     a live ``tool`` event on the bus (the UI's trace chips) and lands
     in the transcript (whose fill ``context_status`` reports); the
     loop's thoughts ride ``agent_progress`` events (the UI's live
     status line);
  6. the answer: the loop composes it from its observations (grounded,
     cited); the offline path builds it with the extractive composer
     (``compose_answer``) — never inventing either way, and conceding
     honestly when nothing got read (the fetch that failed is named,
     its claim labeled unverified, never snippet-composed). A web
     answer carries its provenance as labels, the words for which live
     in prompts.yaml: corroborated (the second source's own sentence,
     quoted and cited), single-source (one page alone states it),
     secondary (the issuing body's page was not among the results),
     and the dated disagreements said, never averaged or hidden.

Continuity is two stores: the notes scratchpad (facts, ``note_write``)
and the conversation history (``lava.history``, the dialogue itself) —
follow-ups and references resolve against both, whichever path a turn
takes.

Verdicts follow the validated-pipeline vocabulary the UI already
renders (SUPPORTED / PARTIAL / UNSAFE badge classes; UNSUPPORTED joins
them as a miss, not a failure). The extractive composer never invents:
every sentence in a corpus answer is a sentence from a hit, and a web
answer is built from fetched page text with the urls cited.
"""

from __future__ import annotations

import re
import threading
import time

# how long a pre-empting ask waits for the running turn to unwind (the
# turn checks its cancel event at every seam — usually well under 1s;
# the bound only matters for a tool that ignores cancel)
_PREEMPT_WAIT_S = 30.0
from pathlib import Path
from urllib.parse import urlsplit

from lava.about import author, identity_ask
from lava.agentic import AgenticLoop
from lava.answer.citations import keep_cited
from lava.answer.formulas import format_answer
from lava.config import load_prompts, settings
from lava.decompose import (COMPARISON, EXISTENCE, HARD_NUMBER, OPEN,
                            PROCEDURE, Question, anchor_terms, decompose,
                            requeries)
from lava.defaults import CONTEXT_BUDGET_CHARS, IMAGE_EXTS
from lava.llm import LLMUnavailable
from lava.tools.indexer import corpus_terms, corpus_vocabulary
from lava.tools.registry import ToolContext, ToolRegistry, ToolResult
from lava.tools.web import _parse_date
from lava.utils import (age_seconds, age_words, content_terms, get_logger,
                        split_sentences)
from lava.web.server import AskBusyError as AskBusy

log = get_logger("lava.agent")

_MAX_ANSWER_SENTENCES = 5
_MAX_ANSWER_CHARS = 1400

# the bash denylist: commands that can brick the host have no place in a
# LAN assistant's answer pipeline. Refused loudly (UNSAFE), never run —
# by the deterministic planner AND by the agentic loop (see
# ``is_unsafe_command``; the loop turns the refusal into an observation).
_UNSAFE_COMMANDS = re.compile(
    r"\b(rm\s+-rf\s+/(?:\s|$)|mkfs|dd\s+if=.*of=/dev/[sh]d|"
    r"shutdown|reboot|halt\s+-f|:\(\)\s*\{\s*:\|\:&\s*\};:)", re.I)


def is_unsafe_command(command: str) -> bool:
    """True for the commands the pipeline refuses to run, whichever
    path proposed them (the rules filter them before planning; the
    agentic loop checks before executing)."""
    return bool(_UNSAFE_COMMANDS.search(command or ""))

# --------------------------------------------------------------------------- #
# the agent                                                                    #
# --------------------------------------------------------------------------- #

class Agent:
    """One ask -> worked to completion -> answered.

    Lifecycle: constructed once at serve time; ``ask`` (the web
    server's worker-thread callback)
    runs one turn at a time — a second concurrent ask raises
    ``AskBusyError``, which the server renders as the busy error event.
    """

    def __init__(self, registry: ToolRegistry, bus, corpus, *, workspace: Path,
                 notes=None, processes=None, offers=None,
                 planner=None, composer=None, gateway=None,
                 config=None, history=None) -> None:
        self.registry = registry
        self.bus = bus
        self.corpus = corpus
        self.workspace = workspace
        self.notes = notes
        self.processes = processes
        self.offers = offers
        self.config = config
        self.history = history
        self.gateway = gateway
        self.composer = composer or compose_answer
        self._turn_lock = threading.Lock()
        self._cancel: threading.Event | None = None
        self.tools = registry.names()
        # the loop's guardrails (from the config, with honest defaults)
        self.agent_max_steps = int(
            getattr(config, "agent_max_steps", 10) or 10)
        self.agent_budget_s = float(
            getattr(config, "agent_budget_s", 240.0) or 240.0)
        # the two engines: the agentic loop (an LLM that plans one step
        # at a time and reads each observation) when a gateway is
        # configured; the deterministic rule planner when it is not —
        # and as the fallback when the gateway dies mid-boot-strand
        if gateway is not None and getattr(gateway, "available", False):
            self.loop = AgenticLoop(self)
            self.planner_kind = "agentic"
        else:
            self.loop = None
            self.planner_kind = "rules"
        self.planner = planner or plan_tools

    # ------------------------------------------------------------------ #
    # wiring                                                             #
    # ------------------------------------------------------------------ #

    def interrupt(self) -> None:
        """The web server's interrupt callback: cut the running turn.
        A Stop that beat the turn's start is NOT this method's to
        carry (``self._cancel`` does not exist yet): the server hands
        the ask the event at dispatch, so the click sets it there and
        the turn adopts it already set — see ``ask``."""
        cancel = self._cancel
        if cancel is not None:
            cancel.set()

    def hello(self) -> dict:
        """The hello payload's toolkit extras (tools + the stack report)."""
        hello = {
            "tools": self.tools,
            "tool_groups": _group_summary(self.registry),
            "planner": self.planner_kind,
        }
        if self.config is not None:
            hello["stack"] = self.config.stack_summary()
        return hello

    # ------------------------------------------------------------------ #
    # a turn                                                             #
    # ------------------------------------------------------------------ #

    def ask(self, question: str, chat_id: str | None = None,
            cancel: threading.Event | None = None) -> dict:
        """One turn. ``cancel`` is the turn's Stop event: created here
        when the caller has none, or ADOPTED when it does — the web
        server hands in the event it made when the ask was dispatched,
        so a Stop click that raced ahead of the turn's start (the
        worker thread was still crossing the executor handoff) finds
        the same object already waiting: set before the turn began, it
        is set the moment the turn checks, and the turn ends before
        planning a single call.

        A turn that starts while another is running PREEMPTS it — this
        is a full-duplex agent: the user talking over a generating
        answer is the normal case, and the new utterance wins (the old
        turn's cancel event is set at every seam and it unwinds,
        rendered as "interrupted"). A refusal here would drop the
        user's spoken words mid-conversation. The wait is bounded: a
        turn genuinely stuck past it (a tool ignoring cancel) raises
        AskBusy rather than hanging the new ask forever."""
        if not self._turn_lock.acquire(blocking=False):
            if self._cancel is not None:
                self._cancel.set()       # the running turn yields NOW
                log.warning("a new ask preempted the running turn")
            deadline = time.monotonic() + _PREEMPT_WAIT_S
            while not self._turn_lock.acquire(blocking=False):
                if time.monotonic() > deadline:
                    raise AskBusy("a turn is already running")
                if self._cancel is not None:
                    self._cancel.set()   # keep the pressure on at every seam
                time.sleep(0.05)
        if cancel is None:
            cancel = threading.Event()
        self._cancel = cancel
        try:
            answer = self._ask_locked(question, chat_id, cancel)
        finally:
            self._cancel = None
            self._turn_lock.release()
        # The browser typesets \(...\) / \[...\], not a lone $ (prices
        # are dollars too). Format the finished answer once, after both
        # the agentic and the rules path have produced it, so every
        # client sees the same delimiters. Best-effort: math shaping
        # must never fail a turn that already has an answer.
        if isinstance(answer, dict) and answer.get("type") == "answer":
            try:
                answer["text"] = format_answer(answer.get("text") or "")
            except Exception as exc:       # pragma: no cover - defensive
                log.warning("formula formatting failed: %s", exc)
        # the dialogue outlives the turn: the next ask resolves
        # references against what this one established
        self._record_history(chat_id, question, answer)
        return answer

    def _ask_locked(self, question: str, chat_id: str | None,
                    cancel: threading.Event) -> dict:
        """One turn, already serialized. The agentic loop when the
        gateway is up (LLMUnavailable before anything ran -> the
        deterministic path answers instead); the deterministic path
        when it is not."""
        if cancel.is_set():
            # the Stop beat the turn's start: the click crossed the
            # wire while this thread was still crossing the handoff,
            # so nothing ran and nothing will — the interrupted
            # answer IS the turn, immediate, no planning, no tools
            return {"type": "interrupted", "chat_id": chat_id}
        ctx = ToolContext(
            workspace=self.workspace, chat_id=chat_id, corpus=self.corpus,
            notes=self.notes, offers=self.offers, processes=self.processes,
            config=self.config, gateway=self.gateway,
            emit=self._emitter(chat_id), cancel=cancel,
            budget_chars=CONTEXT_BUDGET_CHARS,
        )
        trace: list[dict] = []
        results: dict[str, ToolResult] = {}   # last result per tool name
        seq = 0
        kind = self.planner_kind
        try:
            # Gate 1's conversation rows, BEFORE either planner runs (a
            # tool or gateway call there is noise): a repeat of an ask
            # this chat already got ANSWERED replays that answer, and a
            # lone reference with nothing behind it gets its one
            # clarifying question — both zero-call, whichever planner
            # would have run
            pre = self._pre_triage(question, ctx, chat_id)
            if pre is not None:
                self._note_turn(chat_id, question, pre)
                return pre
            answer = None
            loop_exc: LLMUnavailable | None = None
            if self.loop is not None:
                # the genuine loop: understand → plan → execute →
                # observe → evaluate → continue or respond. A gateway
                # that dies before anything ran hands the turn to the
                # rules below; a mid-loop death the loop degrades to
                # the extractive composer itself (re-running the rules
                # would repeat the tools)
                try:
                    answer = self.loop.run(question, ctx, cancel)
                    kind = "agentic"
                except InterruptedError:
                    return {"type": "interrupted", "chat_id": chat_id}
                except LLMUnavailable as exc:
                    log.warning("agentic loop unavailable (%s); "
                                "the rules answer", exc)
                    kind = "rules"    # the rules answered this one
                    # the truth this turn must own up to if the rules
                    # ALSO come back empty-handed: the smart path was
                    # down, so its miss is not proof the corpus lacks
                    # the answer — the swap below replaces the gap
                    # answer with the honest service error
                    loop_exc = exc
            if answer is not None:
                answer.setdefault("chat_id", chat_id)
                answer.setdefault("planner", kind)
                self._note_turn(chat_id, question, answer)
                return answer
            plan = self.planner(question, ctx)
            seq = self._execute(plan, ctx, cancel, trace, results, seq)
            if cancel.is_set():
                return {"type": "interrupted", "chat_id": chat_id}
            answer = self.composer(question, ctx, trace, self, results)
            # Step 4, the validation loop: an UNSUPPORTED corpus turn gets
            # ONE re-query round with different terms — never the same
            # query again; still nothing and the composer names the gap
            # explicitly, with every query it ran (it sees them all)
            if (answer.get("verdict") == "UNSUPPORTED"
                    and any(name == "local_search" for name, _ in plan)
                    and not cancel.is_set()):
                requery = self._requery_plan(question, ctx, results)
                if requery:
                    seq = self._execute(requery, ctx, cancel, trace,
                                        results, seq)
                    if not cancel.is_set():
                        answer = self.composer(question, ctx, trace, self,
                                               results)
            # Step 5, the claim-verification fork's other arm: the corpus
            # genuinely cannot answer, and Gate 1 row two never said the
            # ask was INTERNAL — a public fact, then, and the web is
            # where it lives. Escalate (the LLM path's own contract:
            # "if the corpus still can't answer, escalate to a web
            # search — and say which source the answer came from"). An
            # INTERNAL miss stays the named gap it already is: the web
            # is irrelevant to the user's own documents. A web that
            # fails in turn (offline, nothing fetchable) leaves the gap
            # answer standing — the miss stays honest, never upgraded
            # into a guess.
            if (answer.get("verdict") == "UNSUPPORTED"
                    and not _internal_question(question, ctx)
                    and not cancel.is_set()):
                seq = self._execute(_web_plan(question), ctx, cancel,
                                    trace, results, seq)
                if not cancel.is_set():
                    web_answer = self.composer(question, ctx, trace, self,
                                               results)
                    if (web_answer.get("outcome") == "WEB_ANSWERED"
                            and web_answer.get("citations")):
                        # the provenance is said, not implied: the answer
                        # leads with where it came from (the words are
                        # prompts.yaml's — web_escalation_lead)
                        web_answer["text"] = (
                            load_prompts()["web_escalation_lead"].rstrip()
                            + " " + web_answer["text"])
                        answer = web_answer
            # The deliverable discipline: a report-shaped ask (a summary,
            # an analysis — a DOCUMENT contract, lava.decompose) ends in
            # a FILE, not chat text alone. POST-composition, so the file
            # carries the finished answer (the extractive sentences, the
            # computed stats) rather than a promise of one; the write and
            # the send run through the same registry as every other call
            # — the trace and the Sources discipline stay one story.
            # Rules path only: the agentic loop carries the same policy
            # in its system prompt (prompts.yaml, "DELIVERABLES ARE
            # FILES") and composes its own file-words — a second writer
            # here would duplicate its deliverable, not back it up
            if not cancel.is_set():
                answer = self._deliverable_step(question, ctx, cancel,
                                                trace, results, seq, answer)
            # the model chain died before this turn and the rules path's
            # own miss is all it produced: the honest service error,
            # never the gap answer's "nothing covers that" (the smart
            # path is what's missing, not the sources — see
            # _llm_down_answer). Only the gap is swapped: a rules turn
            # that CITED something answered honestly, chain or no chain
            if loop_exc is not None and _is_corpus_gap(answer):
                answer = _llm_down_answer(answer, loop_exc)
            answer.setdefault("chat_id", chat_id)
            answer.setdefault("planner", kind)
            self._note_turn(chat_id, question, answer)
            return answer
        except InterruptedError:
            return {"type": "interrupted", "chat_id": chat_id}
        except Exception as exc:          # a turn must never 500 the tab
            log.warning("turn failed: %s", exc, exc_info=True)
            return {"type": "error", "message": f"the turn failed: {exc}",
                    "ask": True, "chat_id": chat_id}

    def _execute(self, plan: list, ctx: ToolContext,
                 cancel: threading.Event, trace: list[dict],
                 results: dict[str, ToolResult], seq: int) -> int:
        """Run a plan's steps in order — except where the plan declares
        a FORK group (``("fork", [(name, args), …])``): independent
        calls the planner knows share nothing, run concurrently (see
        ``_run_fork``). Steps are placeholder-resolved and called
        through ``_call`` (events + trace + transcript). Results are
        kept twice — by tool name (the LAST run: the composer's 'the
        search', 'the read') and per step (``name#seq``: the composer
        and the placeholders read EVERY search and read the turn ran —
        both sides of a comparison, both rounds of a re-query).
        Returns the next step's seq."""
        for name, args in plan:
            if cancel.is_set():
                break
            if name == "fork":
                seq = self._run_fork(args or [], ctx, cancel, trace,
                                     results, seq)
                continue
            args = self._resolve_placeholders(name, dict(args or {}),
                                              results, ctx)
            if args is None:
                continue           # the plan's prerequisite produced
                                   # nothing usable (e.g. search: offline)
            seq += 1
            result = self._call(ctx, seq, name, args, trace)
            results[name] = result
            results[f"{name}#{seq}"] = result
            try:
                ctx.record(name, result.render())
            except InterruptedError:
                break
        return seq

    def _run_fork(self, group: list, ctx: ToolContext,
                  cancel: threading.Event, trace: list[dict],
                  results: dict[str, ToolResult], seq: int) -> int:
        """A fork group's INDEPENDENT calls, run concurrently — the
        deterministic planner's dependency management. The group exists
        only where the plan knows no call reads another's result (the
        comparison's two searches), so no sequencing is lost by
        running them together. Args resolve on the loop thread BEFORE
        the group starts (a child may still read an EARLIER step's
        placeholder); seqs are assigned in declared order so the
        ``name#seq`` bookkeeping the placeholders read stays
        deterministic; the trace re-sorts by seq after the join (workers
        append in completion order — the live events stay honest, the
        shipped trace stays planned). A worker that raised (a Stop
        cutting a tool) re-raises after the join, exactly as a lone
        cancelled call would."""
        specs: list[tuple[str, dict, int]] = []
        for name, raw in group:
            fork_args = self._resolve_placeholders(name, dict(raw or {}),
                                                    results, ctx)
            if fork_args is None:
                continue       # this child's prerequisite produced nothing
            seq += 1
            specs.append((name, fork_args, seq))
        outcomes: list[ToolResult | None] = [None] * len(specs)
        raised: list[BaseException | None] = [None] * len(specs)
        trace_base = len(trace)

        def worker(i: int, name: str, call_args: dict) -> None:
            try:
                outcomes[i] = self._call(ctx, specs[i][2], name,
                                        call_args, trace)
            except BaseException as exc:   # re-raised on the loop thread
                raised[i] = exc

        threads = [threading.Thread(target=worker, args=(i, name, args),
                                     name=f"lava-fork-{i}")
                   for i, (name, args, _seq) in enumerate(specs)]
        for thread in threads:
            if cancel.is_set():
                break
            thread.start()
        for thread in threads:
            thread.join()
        trace[trace_base:] = sorted(trace[trace_base:],
                                    key=lambda step: step["seq"])
        for i, (name, _args, call_seq) in enumerate(specs):
            if raised[i] is not None:
                raise raised[i]              # the interrupt, surfaced
            result = outcomes[i]
            results[name] = result
            results[f"{name}#{call_seq}"] = result
            try:
                ctx.record(name, result.render())
            except InterruptedError:
                break
        return seq

    def _requery_plan(self, question: str, ctx: ToolContext,
                      results: dict) -> list[tuple[str, dict]]:
        """Step 4's second round: a DIFFERENT query, never the same one
        again. A doc filter that retrieved nothing loses the filter
        first (the terms were right, the scope was wrong); otherwise
        the decomposer's alternatives — the time tokens dropped, the
        inflections flipped. No honest alternative → no round at all:
        the composer names the gap instead of re-running noise."""
        q = decompose(question)
        read = {"path": CORPUS_TOP, "limit": 6000}
        if q.constraints.get("doc"):
            return [("local_search", {"query": q.queries[0], "limit": 6}),
                    ("read_file", read)]
        for alt in requeries(q, _ran_queries(results)):
            return [("local_search", {"query": alt, "limit": 6}),
                    ("read_file", read)]
        return []

    def _deliverable_step(self, question: str, ctx: ToolContext,
                          cancel: threading.Event, trace: list[dict],
                          results: dict[str, ToolResult], seq: int,
                          answer: dict) -> dict:
        """The deliverable discipline, rules-path half: a report-shaped
        ask (a DOCUMENT contract — a summary, an analysis) ends in a
        FILE, written through the same registry as every other call and
        offered to the browser, with the file NAMED in the answer.

        POST-composition by design (see ``_ask_locked``): the report's
        content is the FINISHED answer — extractive sentences and
        their citations for a prose ask, the analyzer's computed stats
        for a tabular one — never a promise of work still pending. The
        format follows the content, never one default: numbers the
        analyzer actually computed → write_xlsx (a real workbook); an
        ask that names a sheet format ("put the findings in a
        spreadsheet") → write_xlsx of the findings, a row per sentence
        with its source; everything else → write_file, a markdown
        report. An ask whose answer never materialized (a named gap, a
        refusal, an error) ships no file at all — a report of nothing
        is noise, not a deliverable.
        Honest degradation at every seam: a write that fails keeps the
        chat answer and says so; a send with no browser to offer to
        keeps the file and says THAT. The closing lines are
        prompts.yaml's (deliverable_offered / _written / _failed) —
        tone in the file, facts from the tools, as everywhere else.
        """
        d = decompose(question)
        if d.contract != "document":
            return answer          # not a report ask — nothing to write
        if results.get("send_file") is not None:
            # this turn already delivered its file (the manifest send,
            # a named-file send) and composed its own closing line — a
            # second writer here would overwrite the delivery, not
            # supplement it
            return answer
        if (answer.get("type") != "answer"
                or answer.get("outcome") not in ("ANSWERED", "WEB_ANSWERED")
                or answer.get("verdict") in ("UNSUPPORTED", "UNSAFE")
                or not str(answer.get("text") or "").strip()):
            # nothing materialized to report on: a named gap, a refusal
            # or an interrupted turn ships no file — a report of nothing
            # is noise, not a deliverable. (verdict None is admitted: a
            # bash turn's analyze answer carries one, and its computed
            # numbers are this step's whole point)
            return answer
        analysis = ""
        bash = results.get("bash")
        if bash is not None and bash.ok:
            analysis = str((bash.data or {}).get("stdout") or "")
        prompts = load_prompts()
        text = str(answer["text"]).rstrip()
        # the writer each shape lands through, decided with the shape
        writer = "write_file"
        try:
            findings = _findings_rows(answer)
            if analysis.strip():
                path = _report_path(d, ".xlsx")
                writer = "write_xlsx"
                plan = [("write_xlsx", _analysis_workbook(path, analysis)),
                        ("send_file", {"path": path})]
            elif _SHEET_WORDS_RE.search(question or "") and \
                    len(findings) > 1:
                path = _report_path(d, ".xlsx")
                writer = "write_xlsx"
                plan = [("write_xlsx",
                         {"path": path, "sheets": [{
                             "name": "findings", "header": True,
                             "rows": findings,
                             "widths": [80, 32]}]}),
                        ("send_file", {"path": path})]
            else:
                path = _report_path(d, ".md")
                plan = [("write_file",
                         _markdown_report(question, answer, path)),
                        ("send_file", {"path": path})]
            seq = self._execute(plan, ctx, cancel, trace, results, seq)
        except InterruptedError:
            raise                    # the Stop click outranks the file
        except Exception as exc:     # a report must never 500 the turn
            log.warning("deliverable step failed: %s", exc, exc_info=True)
            answer["text"] = (text + " " +
                              prompts["deliverable_failed"].format(
                                  why=str(exc) or "see the trace"))
            return answer
        # the file's own word for what happened, from the tools' results
        written = results.get(writer)
        sent = results.get("send_file")
        try:
            size = (ctx.workspace / path).stat().st_size
        except OSError:
            size = 0
        if written is not None and written.ok:
            line = prompts["deliverable_offered"] if \
                (sent is not None and sent.ok) else \
                prompts["deliverable_written"]
            closing = line.format(name=path, bytes=f"{size:,}")
            answer["text"] = f"{text} {closing}"
        else:
            why = str((written.data or {}).get("error", "see the trace")) \
                if written is not None else "the write never ran"
            answer["text"] = (text + " " +
                              prompts["deliverable_failed"].format(why=why))
        return answer

    def _pre_triage(self, question: str, ctx: ToolContext,
                    chat_id: str | None) -> dict | None:
        """Gate 1's conversation rows, checked before ANY tool or
        gateway call — path-independent, because the decision is about
        the ask, not the planner:

        * a repeat of an ask this chat already got ANSWERED replays
          that answer (zero calls — the repeat is answered the moment
          it matches the dialogue; a refusal or a failed turn never
          replays: the chat may have changed since);
        * a bare reference ("the second one", "make it a pdf") with no
          answered turn behind it gets exactly ONE clarifying question
          back — never a guess at the referent, never noise retrieval
          over a pointing phrase. With history behind it the reference
          resolves the normal way (the loop reads the dialogue; the
          rules path does its best).

        Returns the answer event, or None to plan normally."""
        history = self.history
        turns = history.recent(chat_id, _MAX_TRIAGE_TURNS) \
            if history is not None else []
        replay = _replay_answer(question, turns)
        if replay is not None:
            # the reference row rode along as [n] markers once; without
            # the row they would dangle — keep_cited strips them, and
            # the lead line says where the answer is from
            text, _kept, _unused = keep_cited(replay, [])
            log.info("pre-triage: replaying an answered ask (zero calls)")
            return {"type": "answer",
                    "text": f"From earlier in this chat: {text}",
                    "outcome": "ANSWERED", "verdict": None,
                    "citations": [], "tools": [],
                    "planner": "replay"}
        if _needs_clarification(question) and \
                not any(_is_answered_turn(t) for t in turns):
            return self._clarify_answer(question, ctx)
        return None

    def _clarify_answer(self, question: str, ctx: ToolContext) -> dict:
        """Gate 1, row five: the ask only points at something earlier
        and this chat has nothing earlier to point at. Exactly one
        question back — naming the reference and what could resolve it
        (this chat's actual sources, when it has any) — never a guess,
        never a barrage."""
        m = _REFERENT_RE.search(question or "")
        pointing = (m.group(0) if m else "that").strip()
        names: list[str] = []
        corpus = getattr(ctx, "corpus", None)
        if corpus is not None:
            try:
                names = [s["file"] for s in
                         corpus.sources(ctx.chat_id or None)][:5]
            except Exception:
                names = []
        lead = (f'"{pointing}" points at something earlier, and this chat '
                f'has no earlier turn yet. ')
        if names:
            tail = (f'Which do you mean — one of this chat\'s sources '
                    f'({", ".join(names)}), or something else?')
        else:
            tail = "What should I apply it to?"
        log.info("pre-triage: lone reference, one clarifying question")
        return {"type": "answer",
                "text": lead + tail,
                "outcome": "ANSWERED", "verdict": None,
                "citations": [], "tools": [],
                "planner": "triage"}

    def _emitter(self, chat_id: str | None):
        """Tool events onto the bus, chat-stamped (other tabs skip them)."""
        def emit(event: dict) -> None:
            event.setdefault("chat_id", chat_id)
            self.bus.publish(event)
        return emit

    @staticmethod
    def _resolve_placeholders(name: str, args: dict,
                               results: dict, ctx: ToolContext) -> dict | None:
        """Data-dependent arguments the planner could not know yet:

        ``__SEARCH_TOP__``  fetch_content -> the url of the search's
                            best result (or None: nothing worth reading)
        ``__SEARCH_TOP_2__``  fetch_content -> the url of the best
                            result on a DIFFERENT site than the first
                            fetch (or None: no second source — the
                            answer is single-source, labeled as one)
        ``__CORPUS_TOP__``  read_file -> the absolute path of the LAST
                            retrieval's strongest hit
        ``__CORPUS_TOP_1__``/``__CORPUS_TOP_2__``  read_file -> the
                            path of the FIRST/SECOND retrieval's top
                            hit — the comparison plan reads both sides
        ``__IMAGES_TOP__``  view_image -> the FIRST image the LAST
                            images-mode read_file pulled out (or None:
                            the container carried none, the look is
                            skipped — an empty extraction is the
                            answer, not an error to run anyway)
        """
        if args.get("url") in (SEARCH_TOP, SEARCH_TOP_2):
            # rule 3: the primary source beats the aggregator — the
            # issuing body's own page is fetched, not the first link;
            # SEARCH_TOP_2 is the best result from a DIFFERENT site (the
            # cross-reference's corroborator — absent when every result
            # the engine returned sits on one host, and the fetch is
            # simply skipped: a single-source answer, labeled as one)
            candidates = _fetch_candidates(results.get("search"))
            index = 0 if args.get("url") == SEARCH_TOP else 1
            if len(candidates) <= index:
                return None              # nothing (more) to fetch
            args["url"] = candidates[index]
            return args
        if args.get("path") == IMAGES_TOP:
            images = _extracted_images(results.get("read_file"))
            if not images:
                return None
            args["path"] = str(images[0])
            return args
        path_key = args.get("path")
        if path_key in (CORPUS_TOP, CORPUS_TOP_1, CORPUS_TOP_2):
            if path_key == CORPUS_TOP:
                retrieved = results.get("local_search")
            else:
                searches = _search_results(results)
                nth = 0 if path_key == CORPUS_TOP_1 else 1
                if len(searches) <= nth:
                    return None          # that side retrieved nothing
                retrieved = searches[nth]
            hits = (retrieved.data or {}).get("hits", []) if retrieved else []
            if not hits:
                return None
            file = hits[0].get("file", "")
            corpus_dir = ctx.corpus.corpus_dir_for(ctx.chat_id or None) \
                if getattr(ctx, "corpus", None) is not None else None
            if not file or corpus_dir is None:
                return None
            args["path"] = str(corpus_dir / file)
            return args
        return args

    def _call(self, ctx: ToolContext, seq: int, name: str,
              args: dict, trace: list[dict]) -> ToolResult:
        """One tool call: run event -> registry run -> done/error event,
        both recorded in the trace the answer carries."""
        input_digest = {k: (str(v)[:80]) for k, v in (args or {}).items()}
        if ctx.emit:
            ctx.emit({"type": "tool", "seq": seq, "name": name,
                      "input": input_digest, "status": "run"})
        try:
            result = self.registry.run(name, args, ctx)
        except InterruptedError:
            trace.append({"seq": seq, "name": name, "status": "interrupted",
                          "summary": "interrupted"})
            raise
        except Exception as exc:          # defensive: the registry already
            result = ToolResult(name, False, {"error": str(exc)}, str(exc))
        trace.append({
            "seq": seq, "name": name,
            "status": "done" if result.ok else "error",
            "summary": result.summary[:110],
            "elapsed_s": result.elapsed_s,
        })
        if ctx.emit:
            ctx.emit({"type": "tool", "seq": seq, "name": name,
                      "status": "done" if result.ok else "error",
                      "summary": result.summary[:110],
                      "elapsed_s": result.elapsed_s})
        if not result.ok:
            log.info("tool %s failed: %s", name, result.summary)
        return result

    def _note_turn(self, chat_id: str | None, question: str,
                   answer: dict) -> None:
        """Continuity: one note per turn — the scratchpad that survives
        context summarization (and turns), so later turns can read what
        earlier ones resolved (the 'as we discussed' case)."""
        if self.notes is None:
            return
        try:
            key = re.sub(r"[^a-z0-9]+", "-",
                         question.lower().strip())[:40].strip("-") or "last-turn"
            value = (f"Q: {question[:180]}\n"
                     f"A ({answer.get('outcome', 'ANSWERED')}): "
                     f"{(answer.get('text') or '')[:300]}\n"
                     f"citations: {', '.join(answer.get('citations') or [])}")
            self.notes.write(key, value, chat_id or None)
        except Exception:
            pass                            # notes are best-effort memory

    def _record_history(self, chat_id: str | None, question: str,
                        answer: dict) -> None:
        """The dialogue itself: every ask and its outcome lands in the
        conversation history — interrupted turns included, so 'go back
        to what you were doing' has something to point at."""
        if self.history is None:
            return
        try:
            self.history.add_user(question, chat_id)
            kind = (answer or {}).get("type")
            if kind == "answer":
                # the outcome rides along: the replay triage reads it
                # back (only a real answer is worth replaying; a
                # refusal must never freeze over a chat that changed)
                self.history.add_assistant(
                    (answer.get("text") or ""), chat_id,
                    outcome=(answer.get("outcome") or "ANSWERED"))
            elif kind == "interrupted":
                self.history.mark_interrupted(chat_id)
            elif kind == "error":
                self.history.add_assistant(
                    f"(the turn failed: {(answer.get('message') or '')[:120]})",
                    chat_id, outcome="ERROR")
        except Exception:
            pass                       # history is best-effort memory


def _group_summary(registry: ToolRegistry) -> dict:
    groups: dict[str, list[str]] = {}
    for name in registry.names():
        tool = registry.get(name)
        groups.setdefault(tool.group or "misc", []).append(name)
    return groups


# --------------------------------------------------------------------------- #
# the planner (deterministic; the LLM seam swaps this out)                      #
# --------------------------------------------------------------------------- #

# The web-row vocabulary is DATA, not code: the phrases that mark an
# ask web-bound live in settings.yaml (triage.web_markers), the
# CHANGING subset in triage.news_markers — edit the lists there, never
# here. Compiled once per content (settings.yaml is mtime-cached, so a
# re-read is cheap), word-bounded, case-blind.
_MARKER_RES: dict[str, re.Pattern] = {}


def _marker_re(kind: str) -> re.Pattern:
    """"web" or "news" -> the triage vocabulary as one compiled
    alternation, built from settings.yaml's triage.{kind}_markers
    (cached by content — the file re-read finds the cache invalid).
    The phrases mark an ask as web-bound ("web") or as a CHANGING
    fact ("news" — price, version, who-holds-what, policy); a stable
    fact is everything else."""
    phrases = tuple(str(p).strip().lower() for p in
                   settings()["triage"][f"{kind}_markers"] if str(p).strip())
    cached = _MARKER_RES.get(kind)
    if cached is not None and cached[0] == phrases:
        return cached[1]
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b", re.I) \
        if phrases else re.compile(r"(?!)")   # empty vocabulary: nothing matches
    _MARKER_RES[kind] = (phrases, pattern)
    return pattern


def _is_changing(question: str) -> bool:
    """True when the ask carries a CHANGING-fact marker (the dated news
    engine is the only search whose results carry a date); a stable
    fact — how a thing works, a definition — runs the undated web
    engine instead."""
    return bool(_marker_re("news").search(question or ""))


# the CHANGING verdict: the marker vocabulary's blind spot is a novel
# phrasing ("did the committee settle it at their meeting" carries none
# of the marker words yet asks about an event anchored to a specific
# window). When the turn's context carries a LIVE gateway, one cheap
# one-shot completion classifies by the PROPERTY (does the answer's
# value depend on when it is read) instead of by vocabulary; any
# failure keeps the markers' verdict — the LLM refines, never replaces.
_CHANGING_CACHE: dict[str, bool] = {}
_CHANGING_CACHE_MAX = 256


def _changing_verdict(question: str, ctx: ToolContext | None = None) -> bool:
    """Is this ask about a fact that MOVES? Markers first (cheap,
    offline); when they say STABLE and the context carries a live
    gateway, one tiny completion referees by the property. The verdict
    is CACHED per question: the planner picks the engine with it and
    the composer labels staleness with it — two decisions, one answer,
    never a disagreement about whether the fact moves."""
    q = (question or "").strip()
    if not q:
        return False
    if q in _CHANGING_CACHE:
        return _CHANGING_CACHE[q]
    verdict = _is_changing(q)
    if not verdict and ctx is not None:
        verdict = _llm_changing(q, ctx)
    if len(_CHANGING_CACHE) >= _CHANGING_CACHE_MAX:
        _CHANGING_CACHE.clear()      # bounded: a stale entry is a re-ask
    _CHANGING_CACHE[q] = verdict
    return verdict


def _llm_changing(question: str, ctx: ToolContext) -> bool:
    """The one-shot referee. ANY failure — no gateway, no key, a dead
    chain, a garbled reply — returns False (the markers' verdict): a
    classification that cannot run must not change the plan."""
    try:
        gateway = getattr(ctx, "gateway", None)
        if gateway is None or not getattr(gateway, "available", False):
            return False
        prompt = (str(load_prompts().get("triage_changing", "")).strip()
                  + "\n\nAsk: " + question.strip())
        out = str(gateway.complete(prompt, max_tokens=4) or "").strip()
    except Exception:                    # pragma: no cover
        return False
    return out.upper().startswith("CHANGING")

# --------------------------------------------------------------------------- #
# Gate 1 — the triage: classify BEFORE touching anything                        #
# --------------------------------------------------------------------------- #
# The five-gate discipline's first move: some asks need no retrieval at all,
# and sending them to tools is noise. The three rows the deterministic half
# can decide on signals alone (the conversation rows — replay, the clarifying
# question — live in Agent._pre_triage, which owns the history):

# row one — meta / greeting / small talk: a whole-question social exchange
# (anchored: "hi, thanks!" matches, "hi, what is the deductible" does not —
# the second half is a real question and plans like one)
_GREETING_RE = re.compile(
    r"^(?:hi|hiya|hey|hello|yo|thanks(?: (?:so much|a lot|very much))?|"
    r"thank you|thx|ty|cheers|bye|goodbye|good (?:morning|afternoon|evening)|"
    r"how are you(?: doing)?|how(?:'s| is) it going|what's up|"
    r"nice to (?:meet you|see you))[\s!.,?]*$", re.I)
# row one, second half — the ask is about lava itself, not the world:
# identity questions have no retrievable subject, whichever store you
# ask. The classifier lives in lava.about (``identity_ask``) next to
# the author it names, shared with the agentic loop's system prompt so
# both paths agree on which asks are identity asks
# row five — a bare REFERENCE: the ask points at something earlier ("the
# second one", "that file", "make it a pdf") instead of naming its own
# subject. Deliberately narrow: only unambiguously referential shapes, so
# an ordinary question that happens to contain "it" ("is it per year?")
# never trips it
_REFERENT_RE = re.compile(
    r"\bthe (?:first|second|third|fourth|fifth|last|next|other) one\b"
    r"|\bthat (?:one|file|document|doc|source|result|link|table|report|"
    r"number|answer|value|figure|option|choice|list)\b"
    r"|\bthe aforementioned\b"
    r"|\bwhat about (?:it|them|that|those|this)\b"
    r"|\b(?:make|convert|send|open|run|do|use|check|verify|try|read) it\b"
    r"|\bwhat (?:is|was|were) (?:it|that|this|them|those)\b"
    r"|\bthe (?:file|document|source|report|table|number|answer|value|"
    r"figure) (?:above|before|earlier)\b", re.I)
# row two — the ask claims the in-house: ours-words are the possessive
# signal that beats any recency marker ("what is OUR latest revenue" is
# not a web question)
_OURS_RE = re.compile(r"\b(?:our|ours|my|mine|we|us)\b", re.I)
# the explicit instruction outranks every inference: when the ask SAYS
# web, it means web, corpus coverage or not
_EXPLICIT_WEB_RE = re.compile(
    r"\b(?:search (?:the |this )?web|web ?search|search online|"
    r"on the (?:web|internet)|google (?:it|for|that)|look (?:it |that )?up"
    r"(?: online)?)\b", re.I)


def _is_meta(question: str) -> bool:
    """Gate 1, row one: meta / greeting / small talk — answer directly,
    ZERO tool calls. Deterministic and wrong only in the safe direction:
    a whole-question greeting or a you-directed identity ask is social,
    not retrievable; a question with content words, a predicate or
    constraints is never meta no matter how short it is. A bare-pronoun
    ask ("what is it?") points at something — that is row five's
    reference, not row one's small talk."""
    q = (question or "").strip()
    if not q:
        return True
    if _GREETING_RE.match(q) or identity_ask(q):
        return True
    d = decompose(q)
    if d.terms or d.sides or d.constraints or d.predicate != OPEN:
        return False
    return not _REFERENT_RE.search(q)


def _internal_question(question: str, ctx: ToolContext) -> bool:
    """Gate 1, row two: an INTERNAL fact (people, projects, our data)
    retrieves from the corpus — the web is irrelevant to it, recency
    markers or not. Three signals, strongest first: the ask NAMES a
    document (its doc constraint), it says ours (our/my/we), or the
    corpus's own terms cover the ask's anchored terms (the index
    actually talks about this subject — in-house by construction; the
    anchoring meets the corpus's inflection halfway). No corpus wired
    or nothing indexed: nothing is internal, everything is public."""
    d = decompose(question)
    if d.constraints.get("doc"):
        return True
    if _OURS_RE.search(question):
        return True
    vocab = corpus_terms(ctx)
    if not vocab:
        return False
    anchored = anchor_terms(d, vocab)
    return sum(1 for t in anchored.terms if t in vocab) >= 2


def _needs_clarification(question: str) -> bool:
    """Gate 1, row five's trigger: the ask is a BARE reference — it
    points at something earlier instead of naming its own subject. The
    pointing must be the ask's whole substance: a reference expression
    AND no doc constraint AND no subject of its own (a couple of
    content terms at most — "make it a pdf" qualifies; "create
    hello.txt, then verify it" names its subject and resolves its own
    "it" in the same breath). Whether a pointing ask RESOLVES is the
    history's to say (the loop reads it; Agent._pre_triage decides on
    it)."""
    if not _REFERENT_RE.search(question or ""):
        return False
    d = decompose(question)
    if d.constraints.get("doc"):
        return False            # the ask names its own subject
    return len(d.terms) <= 3


# the vocabulary of the DELIVERY itself — the nouns that name the
# deliverable, the verbs that carry it, the formats it lands as. An ask
# made ONLY of these words ("send me the report") has no subject to
# report ON; a real subject ("give me a summary of the guide") survives
# the filter and is a content ask whose FILE is written after
# composition (the deliverable step), not this file's blind manifest
# send. One set answers two questions: does the ask have a subject, and
# what does the subject contribute to the report's own filename.
_DELIVERY_WORDS = frozenset(
    "report summary summarize summarise analysis analyze analyse "
    "breakdown writeup write overview digest briefing tldr "
    "send ship export download give file document markdown "
    "spreadsheet excel workbook xlsx csv doc docx docs word "
    "please new make create produce generate put".split())

# the sheet-format words — an ask that names its deliverable a
# spreadsheet wants its findings as a workbook, not prose (the loop
# path gets the same policy as its prompt contract: "an ask that names
# its format gets that format"). Deliberately EXCLUDES a bare
# "sheet"/"sheets": "summarize sheet 2" names a PART of a source, not
# the deliverable's format — the trap of one word doing two jobs.
_SHEET_WORDS_RE = re.compile(
    r"\bspreadsheet\b|\bexcel\b|\bworkbook\b|\bxlsx\b|\bcsv\b", re.I)


def _subject_terms(d: Question) -> list[str]:
    """The ask's content terms minus the delivery vocabulary — the
    subject a report is ABOUT (``d`` already decomposed). The terms are
    lowercase and alnum, so a dash join of them is a filename by
    construction, not by escaping."""
    return [t for t in d.terms if t not in _DELIVERY_WORDS]


def _reports_on_a_subject(question: str) -> bool:
    """The send branch's guard: a delivery verb over a document-shaped
    ask WITH a subject ("give me a summary of the guide") is a content
    ask — retrieve, compose, THEN write the file. The delivery ask with
    no subject ("send me the report") is not: there is nothing to
    summarize, and the corpus manifest IS that ask's report (the
    existing branch keeps it)."""
    d = decompose(question or "")
    return d.contract == "document" and bool(_subject_terms(d))


# the rows _pre_triage scans: the whole capped store (an old ask and its
# answer are as replayable as the last one)
_MAX_TRIAGE_TURNS = 40


def _norm_text(text: str) -> str:
    """Match-normalized dialogue text: case- and whitespace-folded, the
    terminal punctuation dropped ("how many were denied?" == "how many
    were denied"). Internal punctuation stays — it carries meaning."""
    return re.sub(r"\s+", " ", (text or "").strip().casefold()) \
        .rstrip("!.? ")


def _is_answered_turn(turn: dict) -> bool:
    """True when an assistant turn was a real ANSWER (ANSWERED /
    WEB_ANSWERED). A refusal, an interruption or a failed turn is not:
    replaying "no sources yet" over a chat that has sources now would
    freeze a stale state over a changed world. Legacy files (no
    outcome recorded) fall back to the recorded markers' shape."""
    outcome = turn.get("outcome")
    if outcome is not None:
        return outcome in ("ANSWERED", "WEB_ANSWERED")
    text = str(turn.get("text") or "")
    return bool(text) and not text.startswith("(the ")


def _replay_answer(question: str, turns: list[dict]) -> str | None:
    """The text of an earlier answer to this exact question, if this
    chat has one: the NEWEST matching ask whose following assistant
    turn was a real answer (a repeat asked twice gets its best, latest
    answer). None when the ask never got answered — the turn re-plans
    normally, which is right: the situation may have changed."""
    target = _norm_text(question)
    if not target:
        return None
    for i in range(len(turns) - 1, -1, -1):
        if turns[i].get("role") != "user" or \
                _norm_text(str(turns[i].get("text") or "")) != target:
            continue
        for later in turns[i + 1:]:
            if later.get("role") != "assistant":
                break        # the ask after it, not its answer
            if _is_answered_turn(later):
                return str(later.get("text") or "").strip()
            break
    return None



_STATUS_RE = re.compile(
    r"^(status|context status|what'?s my status|what tools|which tools|"
    r"list tools|show tools|what can you|capabilit)", re.I)
_RUN_RE = re.compile(
    r"(?:^|\n|:|`)\s*(?:run|execute|exec)\s+(.{3,})$|(?:^|\s)`([^`]{3,})`",
    re.I | re.S)
_GREP_RE = re.compile(r"\b(?:grep|find matches|search (?:the )?(?:files|tree|"
                      r"directory|sources) for|look for)\s+(?:['\"](.+?)['\"]|`([^`]+)`|(\S+))",
                      re.I)
_LIST_FILES_RE = re.compile(
    r"\b(list|show|what)( the)? (files|sources|documents)\b.*\b(in|of)?\b",
    re.I)
_SUMMARIZE_RE = re.compile(r"\b(summari[sz]e|what does .* say|overview of|"
                           r"tl;?dr)\b", re.I)
_ANALYZE_RE = re.compile(r"\b(analy[sz]e|stats?|statistics) (this |the )?"
                         r"(data|csv|table|spreadsheet|numbers)\b", re.I)
# "send me the report": ship a file to the browser. A named file goes as
# itself; no name means the agent composes one first (write_file ->
# send_file -> the download card in the UI).
_SEND_RE = re.compile(
    r"\b(send|ship|export|download|give me)\b.*\b"
    r"(file|report|summary|csv|data|document|it|them|the)\b", re.I)
_FILE_NAME_RE = re.compile(r"\b([A-Za-z0-9][\w .-]{0,60}\.[A-Za-z0-9]{1,6})\b")
# The eyes' vocabulary (see plan_tools' image rows): what an ask about
# a picture sounds like, which extensions ARE images, and which are
# the containers that carry them. The two FILE regexes are stricter
# than _FILE_NAME_RE on purpose — no spaces — so an ask's own words
# can never end up inside a filename ("what does red.png" is not a
# file). _ASK_OPEN_RE guards the direct-file row against hijacking a
# delivery ask ("send me red.png" is not a look): an ask that OPENS
# with a question word wants the file's content, not its shipment.
_IMAGE_WORDS_RE = re.compile(
    r"\b(picture|photo|photograph|image|figure|chart|diagram|graph|"
    r"drawing|illustration|screenshot|logo|map|icon|sketch|plot|"
    r"thumbnail|scan)\w*\b", re.I)
# The extensions that ARE images are the ONE shared vocabulary,
# lava.defaults.IMAGE_EXTS — the same list the file tools' zip-extractor
# filters by — and the filename alternation is DERIVED from it,
# longest-first so an extension that is a prefix of another (jpg/jpeg,
# tif/tiff) can never shadow its longer twin. The set that recognizes
# an image URL and the pattern that finds an image filename in an ask
# are one list now, never two encodings that could disagree about what
# an image is (the pair this replaces — a suffix set written beside
# its own regex twin, plus a container set nothing ever read — was
# exactly that).
_IMAGE_EXT_ALT = "|".join(
    sorted((e.lstrip(".") for e in IMAGE_EXTS), key=lambda x: (-len(x), x)))
_IMAGE_URL_RE = re.compile(r"\b(https?://[^\s<>\"')\]]+)", re.I)
_IMAGE_FILE_RE = re.compile(
    rf"\b([\w.-]+\.(?:{_IMAGE_EXT_ALT}))\b", re.I)
_CONTAINER_FILE_RE = re.compile(
    r"\b([\w.-]+\.(?:pdf|docx|pptx|xlsx))\b", re.I)
_ASK_OPEN_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:what|who|when|where|why|how|which|is|are|does|do|describe|"
    r"tell\s+me|explain|read|look\s+at|show|analy[sz]e|identify|"
    r"name|transcribe)\b", re.I)


def plan_tools(question: str, ctx: ToolContext) -> list[tuple[str, dict]]:
    """A deterministic plan: (tool, args) pairs, in order.

    The plan mirrors how a careful agent reads the question: status
    first (cheap), then the request's own intent (command / grep /
    summarize / analyze / the eyes / web), and the corpus retrieval as
    the workhorse default — reading the strongest hit after retrieving, so
    the answer is built from text that was actually READ, not from a
    retrieval snippet alone.
    """
    q = (question or "").strip()
    # --- status: report the context + toolkit -------------------------- #
    if _STATUS_RE.match(q) or q.lower() in ("status", "context"):
        return [("context_status", {})]
    # --- Gate 1, row one: meta / greeting — answer directly, no tools -- #
    # A greeting plans nothing; the composer's meta answer describes what
    # lava can do RIGHT NOW (built from the live registry and this
    # chat's actual sources — no tool call is needed to say it). Calling
    # tools on small talk is noise.
    if _is_meta(q):
        return []
    # --- explicit command: run it (unless refused as unsafe) ---------- #
    m = _RUN_RE.search(q)
    if m:
        command = (m.group(1) or m.group(2) or "").strip().strip("`\"'")
        if _UNSAFE_COMMANDS.search(command):
            return []                       # the composer refuses (UNSAFE)
        if command:
            return [("bash", {"command": command})]
    # --- explicit grep across the tree -------------------------------- #
    m = _GREP_RE.search(q)
    if m:
        pattern = (m.group(1) or m.group(2) or m.group(3) or "").strip()
        if pattern:
            return [("grep", {"pattern": pattern, "path": ".",
                              "context": 1})]
    # --- the eyes: an ask about an image (extract, then analyze) ----- #
    # Documents are containers — a docx/pptx/xlsx IS a zip with its
    # media in word/media/ &c., a PDF embeds its pictures — so an ask
    # about a picture in one plans the extraction (read_file
    # mode=images, offline-safe: no model needed to walk a zip), then
    # the look at what came out (__IMAGES_TOP__ carries the first
    # image's path; the look itself is the vision model's, and says so
    # honestly when the service is not configured). An image already
    # on disk or an image URL skips straight to the look. The ask
    # itself rides along as the prompt — the question IS what to ask
    # about the picture.
    m = _IMAGE_URL_RE.search(q)
    if m:
        url = m.group(1).rstrip(".,;:!?")
        if _IMAGE_WORDS_RE.search(q) or \
                Path(url).suffix.lower() in IMAGE_EXTS:
            return [("view_image", {"url": url, "prompt": q})]
    m = _IMAGE_FILE_RE.search(q)
    if m and (_IMAGE_WORDS_RE.search(q) or _ASK_OPEN_RE.match(q)):
        return [("view_image", {"path": m.group(1), "prompt": q})]
    m = _CONTAINER_FILE_RE.search(q)
    if m and _IMAGE_WORDS_RE.search(q):
        return [
            ("read_file", {"path": m.group(1), "mode": "images"}),
            ("view_image", {"path": IMAGES_TOP, "prompt": q}),
        ]
    # --- time-sensitive / web: search, then read the best pages -------- #
    # Gate 1 triage first, the claim-verification fork: an INTERNAL fact
    # (a named document, ours-words, or the corpus's own terms covering
    # the ask) stays in the corpus even when a recency marker whispers
    # "web" — the web is irrelevant to the user's own documents. An
    # explicit web request outranks every inference (an instruction
    # beats a guess). And a PUBLIC fact — an ask that is not internal
    # with NOTHING indexed behind it — is a web ask outright: the
    # corpus has nothing to say about a question it holds no documents
    # for, so the search engine is picked by whether the fact MOVES
    # (news, dated) or not (web, undated), and the plan fetches the
    # primary page AND a second, different-site page for the
    # cross-reference.
    if _EXPLICIT_WEB_RE.search(q):
        return _web_plan(q, ctx)
    internal = _internal_question(q, ctx)
    if not internal and (_marker_re("web").search(q) or _corpus_empty(ctx)):
        return _web_plan(q, ctx)
    # --- analyze tabular data: write the analyzer, run it ------------- #
    if _ANALYZE_RE.search(q):
        csv = _first_data_file(ctx)
        if csv is not None:
            return [
                ("write_file", {"path": "analyze.py",
                                "content": _ANALYZE_SCRIPT}),
                ("bash", {"command": f"python3 analyze.py "
                                     f"{_shq(str(csv))}"}),
            ]
    # --- ship a file to the browser ----------------------------------- #
    # Three delivery shapes, strongest first: the ask NAMES the file it
    # wants ("send me red.png" — the artifact itself, whatever words
    # ride along); the ask is a delivery with NO subject ("send me the
    # report" — the corpus manifest IS that ask's report); the ask is a
    # delivery verb over a SUBJECT ("give me a summary of the guide") —
    # a content ask whose FILE is written after composition (the
    # deliverable step, Agent._deliverable_step), not a blind manifest
    # send, so it falls through to the workhorse below.
    if _SEND_RE.search(q):
        named = _FILE_NAME_RE.search(q)
        if named:
            return [("send_file", {"path": named.group(1)})]
        if not _reports_on_a_subject(q):
            return [
                ("write_file", {"path": "report.md",
                                "content": _corpus_report(ctx)}),
                ("send_file", {"path": "report.md"}),
            ]
    # --- the workhorse: decompose, then let the predicate drive -------- #
    # The four typed slots (lava.decompose): the PREDICATE picks the
    # retrieval strategy (Step 2), the CONSTRAINTS filter (a named doc
    # scopes the search to it), the corpus's own vocabulary anchors the
    # terms (Step 3), and the composer grades against the CONTRACT.
    q = anchor_terms(decompose(question), corpus_vocabulary(ctx))
    if q.predicate == COMPARISON and len(q.sides) == 2:
        # parallel queries for both sides, then read both best passages:
        # the alignment trap is answering one side only. The two
        # searches share nothing — different queries, no placeholder
        # between them — so they form a FORK group and run concurrently
        # (the plan declares the dependency structure; ``_execute``
        # honors it); the reads depend on them and wait their turn.
        return [
            ("fork", [
                ("local_search", _retrieval_args(q, q.queries[0], 6)),
                ("local_search", _retrieval_args(q, q.queries[1], 6)),
            ]),
            ("read_file", {"path": CORPUS_TOP_1, "limit": 4000}),
            ("read_file", {"path": CORPUS_TOP_2, "limit": 4000}),
        ]
    read: dict = {"path": CORPUS_TOP}
    limit = 6
    if _SUMMARIZE_RE.search(question):
        pass            # a summarize ask keeps the whole read
    elif q.predicate == PROCEDURE:
        # ordered extraction: more hits, a fuller passage — the trap
        # is collapsing the sequence
        read["limit"] = 9000
        limit = 8
    else:
        read["limit"] = 6000
    return [
        ("local_search", _retrieval_args(q, q.queries[0], limit)),
        ("read_file", read),
    ]


def _retrieval_args(q: Question, query: str, limit: int) -> dict:
    """local_search args for one retrieval query. The constraint slot's
    doc filter rides along — a named document scopes the search to it
    (Step 1: constraints FILTER, they don't retrieve)."""
    args = {"query": query, "limit": limit}
    if q.constraints.get("doc"):
        args["file"] = q.constraints["doc"]
    return args


def _web_plan(question: str, ctx: ToolContext | None = None) -> list:
    """The web turn's plan: search — the engine picked by whether the
    fact MOVES (news, whose results carry a date; web, undated, for
    stable facts) — then fetch the PRIMARY page and, beside it, a
    second page from a DIFFERENT site: cross-reference is a step in the
    plan, not an accident (two pages on one site are one source). The
    two fetches share nothing but the search, so they form a FORK
    group and run concurrently; the placeholders pick the urls after
    the search's ranking is known. The verdict carries the turn's
    context: a live gateway referees a marker-less ask by the
    property; offline, the markers decide."""
    engine = "news" if _changing_verdict(question, ctx) else "web"
    return [
        # prefetch=1: the search VERIFIES its leads on-page in-call —
        # the query's own terms are grepped on the fetched pages and
        # the first page that carries them wins (never answer from an
        # unverified snippet when a page will do)
        ("search", {"query": _search_query(question), "engine": engine,
                    "depth": _search_depth(question), "max_results": 5,
                    "prefetch": 1}),
        ("fork", [
            ("fetch_content", {"url": SEARCH_TOP}),
            ("fetch_content", {"url": SEARCH_TOP_2}),
        ]),
    ]


def _search_query(q: str) -> str:
    """Strip the conversational wrapper: engines want the question."""
    return re.sub(r"\b(please|could you|can you|would you|for me)\b", "",
                  q, flags=re.I).strip() or q


# complex queries earn the deep search: comparison/research phrasing, or
# a question long enough to have several moving parts. Everything else
# stays "basic" — the latency default.
_COMPLEX_QUERY_RE = re.compile(
    r"\b(compare|comparison|analy[sz]e|research|investigate|pros and cons|"
    r"why (?:is|do|does|are|was)|how (?:does|do|can|should))\b", re.I)


def _search_depth(question: str) -> str:
    if _COMPLEX_QUERY_RE.search(question):
        return "advanced"
    return "advanced" if len(question.split()) >= 14 else "basic"


def _first_data_file(ctx: ToolContext) -> Path | None:
    """The chat's corpus: the first csv/tsv (the analyzer's input)."""
    corpus = getattr(ctx, "corpus", None)
    if corpus is None:
        return None
    corpus_dir = corpus.corpus_dir_for(ctx.chat_id or None)
    if not corpus_dir.is_dir():
        return None
    for p in sorted(corpus_dir.iterdir()):
        if p.suffix.lower() in (".csv", ".tsv"):
            return p
    return None


def _corpus_report(ctx: ToolContext) -> str:
    """The composed report for an unnamed 'send me the report' turn: the
    corpus manifest itself — files, chunk counts, unreadable members."""
    corpus = getattr(ctx, "corpus", None)
    lines = ["# corpus report", ""]
    sources = corpus.sources(ctx.chat_id or None) if corpus else []
    if not sources:
        lines.append("(no sources indexed in this chat yet)")
    for src in sources:
        note = f"{src['chunks']} chunk(s)" if src.get("chunks") \
            else "placeholder (unreadable)"
        lines.append(f"- {src['file']} — {note}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# the deliverable builders — the rules path's report files                     #
# --------------------------------------------------------------------------- #
# A DOCUMENT-contract ask (a summary, an analysis — lava.decompose) ends in a
# FILE (Agent._deliverable_step). These builders turn the FINISHED answer
# into that file's write args — the content is what the turn actually found,
# shaped for a reader holding the artifact, never a pointer back at the chat.

def _report_path(d: Question, suffix: str) -> str:
    """The deliverable's workspace filename: the ask's own subject
    terms, dash-joined — "summarize the benefits guide" becomes
    benefits-guide-report.md (the delivery words drop out: the name
    describes WHAT was reported on, not THAT a report was asked for).
    ``d`` already decomposed; a flat workspace name, the files tools'
    own convention — the workspace is the deliverables' shelf."""
    terms = _subject_terms(d)[:3]
    slug = "-".join(terms)[:40].strip("-")
    kind = "analysis" if suffix == ".xlsx" else "report"
    return f"{slug}-{kind}{suffix}" if slug else f"{kind}{suffix}"


def _markdown_report(question: str, answer: dict, path: str) -> dict:
    """The prose report's write_file args: the ask (verbatim — the
    report's own subject heading), the finished answer's sentences
    exactly as the chat read them (markers and all), and the sources
    the markers point at, numbered to match — a document that stands
    alone in a reader. overwrite=true: a repeated report ask is a
    re-ask — replace, never refuse."""
    lines = [f"# {str(question or '').strip()}", ""]
    body = re.sub(r"\s+", " ", str(answer.get("text") or "")).strip()
    if body:
        lines.append(body)
        lines.append("")
    cites = list(answer.get("citations") or [])
    if cites:
        lines.append("## Sources")
        lines.append("")
        lines.extend(f"{i}. {c}" for i, c in enumerate(cites, 1))
    return {"path": path, "content": "\n".join(lines) + "\n",
            "overwrite": True}


def _analysis_workbook(path: str, stdout: str) -> dict:
    """The analyzer's workbook — the computed stats as REAL cells, not
    a text dump wearing a .xlsx name: every line the analyzer printed
    becomes one row (the item it measured, the finding it printed —
    extractive of the COMPUTATION, verbatim). The bash step wrote
    nothing to disk; this is where the numbers become a file."""
    rows = [["Item", "Finding"]]
    for line in str(stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        item, sep, finding = line.partition(":")
        if not sep:
            continue
        rows.append([item.strip() or "—", finding.strip() or "—"])
    return {"path": path, "sheets": [{
        "name": "analysis", "header": True, "rows": rows,
        "widths": [28, 88]}]}


def _findings_rows(answer: dict) -> list[list[str]]:
    """The findings table's rows — a sheet-format ask's answer as a
    workbook: one row per finding, the answer's OWN [n] marker resolved
    to its source in the next column (the same numbers the chat's
    citation renderer uses — one mapping, never two). Splitting happens
    on the markers themselves, not on sentence boundaries: the
    composer's markers trail their sentences inside one joined text,
    and a sentence-splitter would strand every marker at the head of
    the NEXT piece — a finding/source table that is wrong by one row,
    every row. A marker that points past the citations list (or a tail
    with no marker at all) leaves the source honestly empty; the
    header row always ships, so an empty body is a zero-row table the
    caller refuses to write."""
    rows: list[list[str]] = [["Finding", "Source"]]
    cites = list(answer.get("citations") or [])
    text = re.sub(r"\s+", " ", str(answer.get("text") or "")).strip()
    parts = re.split(r"\[(\d+)\]", text)
    # parts runs chunk, marker, chunk, marker, …, trailing chunk; each
    # chunk BEFORE a marker is one finding and that marker names it
    for i in range(0, len(parts) - 1, 2):
        finding = parts[i].strip()
        if not finding:
            continue
        idx = int(parts[i + 1]) - 1
        source = cites[idx] if 0 <= idx < len(cites) else ""
        rows.append([finding, source])
    if len(parts) > 1 and parts[-1].strip():
        # text past the last marker — a finding with no source claimed
        rows.append([parts[-1].strip(), ""])
    return rows


def _shq(value: str) -> str:
    """Single-quote a shell word (the analyzer's path argument)."""
    return "'" + value.replace("'", "'\\''") + "'"


_ANALYZE_SCRIPT = '''"""Tabular analysis, stdlib csv only (written by the agent)."""
import csv, statistics, sys

path = sys.argv[1]
with open(path, newline="", encoding="utf-8", errors="replace") as fh:
    rows = list(csv.reader(fh))
rows = [r for r in rows if any(c.strip() for c in r)]
print(f"file: {path}")
print(f"rows: {len(rows) - 1} (header) + 1  columns: {len(rows[0]) if rows else 0}")
if not rows:
    sys.exit(0)
header = [c.strip() for c in rows[0]]
for i, name in enumerate(header):
    vals = [r[i].strip() for r in rows[1:] if i < len(r) and r[i].strip()]
    nums = []
    for v in vals:
        try:
            nums.append(float(v.replace(",", "")))
        except ValueError:
            break
    if nums and len(nums) > len(vals) * 0.6:
        print(f"{name or f'col{i+1}'}: numeric — min {min(nums):g}, "
              f"max {max(nums):g}, mean {statistics.fmean(nums):.2f} "
              f"({len(nums)} values)")
    else:
        uniq = sorted(set(vals))[:5]
        print(f"{name or f'col{i+1}'}: text — {len(set(vals))} distinct, "
              f"e.g. {', '.join(uniq)}")
'''


# --------------------------------------------------------------------------- #
# the composer                                                                  #
# --------------------------------------------------------------------------- #

def _extracted_images(read: ToolResult | None) -> list:
    """The images an images-mode read_file pulled to disk — the list
    ``__IMAGES_TOP__`` resolves its path from and the composer's vision
    branch counts. A read that is not an extraction (text/tables mode,
    a failed call) carries no images list: empty, never an error — the
    placeholder skips the look, the composer says what happened."""
    if read is None or not read.ok:
        return []
    images = (read.data or {}).get("images")
    return [str(p) for p in images] if isinstance(images, list) else []


def compose_answer(question: str, ctx: ToolContext, trace: list[dict],
                   agent: Agent, results: dict[str, ToolResult]) -> dict:
    """Build the answer event from the trace's tool results.

    ``results`` maps tool name -> its LAST ToolResult (a plan may call a
    tool twice; the composer reads the last one). Verdict/outcome
    semantics: SUPPORTED — multiple strong hits read and cited; PARTIAL —
    a hit but thin coverage; UNSUPPORTED — corpus searched, nothing
    matched; WEB_ANSWERED — the web tools carried the answer;
    REFUSED+UNSAFE — a command the pipeline refuses to run.
    """
    base = {"tools": trace}

    # --- status turns: describe the context + toolkit ------------------ #
    status = results.get("context_status")
    if status is not None and status.ok:
        return _status_answer(status, base, ctx, agent)

    # --- delivery turns: the offer card already landed in the log ------ #
    send = results.get("send_file")
    if send is not None and send.ok:
        name = Path(str((send.data or {}).get("path", ""))).name
        return {**base, "type": "answer",
                "text": f"Sent {name} — the download card is in the log "
                        f"(the link stays valid for a day).",
                "outcome": "ANSWERED", "verdict": None}
    if send is not None and not send.ok:
        return {**base, "type": "answer",
                "text": f"Couldn't send that: "
                        f"{(send.data or {}).get('error', 'see the trace')}",
                "outcome": "REFUSED", "verdict": None}

    # --- command turns: bash ran (or was refused as unsafe) ------------ #
    bash = results.get("bash")
    if bash is not None and bash.ok:
        data = bash.data or {}
        out = str(data.get("stdout", "")).strip()
        if not out:
            out = f"(no output, exit {data.get('returncode')})"
        return {**base, "type": "answer", "text": out[:_MAX_ANSWER_CHARS],
                "outcome": "ANSWERED", "verdict": None}
    m = _RUN_RE.search(question or "")
    if m and _UNSAFE_COMMANDS.search((m.group(1) or m.group(2) or "")):
        return {**base, "type": "answer",
                "text": "I won't run that — it can break the host "
                        "(destructive system command). Everything else in "
                        "the shell is fair game: build, convert, compute, "
                        "inspect.",
                "outcome": "REFUSED", "verdict": "UNSAFE"}

    # --- web turns: compose from the fetched pages --------------------- #
    # the forked plan fetched TWO pages (primary + corroborator): any
    # readable one carries the answer — the last-declared child is not
    # special (a failed corroborator must not bury a readable primary,
    # and a readable corroborator must not be buried by a failed one).
    # A fetch that 'succeeded' onto a client-side-redirector shell is
    # NOT a readable page (the tool says so as data: kind=shell) — it
    # counts as unreadable here, so the turn concedes honestly instead
    # of quoting two words of JS-shell chrome as evidence.
    fetch = results.get("fetch_content")
    fetches = _fetch_results(results) or \
        ([fetch] if isinstance(fetch, ToolResult) else [])
    if not fetches:
        prefetched = _prefetched_fetch(results)
        if prefetched is not None:
            fetch, fetches = prefetched, [prefetched]
    if any(f.ok and (f.data or {}).get("kind") != "shell"
           for f in fetches):
        return _web_answer(question, fetch, results, base)
    search = results.get("search")
    if search is not None and (not search.ok or
                               search.data.get("offline")):
        return {**base, "type": "answer",
                "text": "The web search is unreachable from this host — "
                        "I can't answer that from the local corpus. Add "
                        "sources and I'll answer from them with citations.",
                "outcome": "REFUSED", "verdict": None}
    if search is not None and search.ok and \
            not (search.data or {}).get("results"):
        # reachable, but the engine returned nothing usable: say that,
        # never a silent fallthrough into the corpus branch
        return {**base, "type": "answer",
                "text": "The web search returned nothing usable for that. "
                        "Try rephrasing, or ask me from the sources you've "
                        "added — I'll cite them.",
                "outcome": "WEB_ANSWERED", "verdict": "PARTIAL"}
    if search is not None and search.ok:
        # leads found but the page never got read — the fetch failed
        # (paywall, dead link, offline) or nothing among the results
        # was fetchable. A snippet is a lead, never proof, so nothing
        # is verified here — and the concession is said, not hidden
        # behind a corpus answer that never ran
        return _unreadable_page_answer(
            fetch, (search.data or {}).get("results") or [], base)

    # --- vision turns: the eyes answered, or honestly couldn't -------- #
    # An ask about a picture ran the extract→analyze pair (or a lone
    # look). The look's own result is the answer when it worked; when
    # it didn't, the extraction that DID work is still said — the
    # assistant degraded honestly, never a silent fallthrough into a
    # corpus answer about a question no search could serve.
    view = results.get("view_image")
    read = results.get("read_file")
    ran_extraction = read is not None and isinstance(
        (read.data or {}).get("images"), list)
    if view is not None or ran_extraction:
        return _vision_answer(view, read, base)

    # --- Gate 1, row one: meta / greeting — the zero-tool answer ------ #
    # nothing ran (the plan was empty by triage) and nothing else above
    # claimed the turn: answer directly, built from what lava actually
    # is right now — never a gap answer about a question nobody asked
    if not trace and _is_meta(question or ""):
        return _meta_answer(base, ctx, agent, question or "")

    # --- corpus turns: extractive sentences with citations ------------- #
    # every retrieval the turn ran — both sides of a comparison, both
    # rounds of a re-query — merged and deduped by chunk, not just the
    # last search's hits
    hits = _merged_hits(results)
    read = results.get("read_file")
    reads = _read_results(results) or ([read] if read is not None else [])
    analyze = str((bash.data or {}).get("stdout", "")) if bash else ""

    if analyze.strip():                      # the analyze turn: bash ran it
        cite = _first_data_citation(ctx)
        # the citation only ships as a reference the answer actually
        # carries a [1] marker for — and only when there is one to cite
        return {**base, "type": "answer",
                "text": analyze[:_MAX_ANSWER_CHARS] + (" [1]" if cite else ""),
                "outcome": "ANSWERED", "verdict": "SUPPORTED",
                "citations": [cite] if cite else []}
    q = decompose(question)
    ran = _ran_queries(results)
    # The file count in a named gap must describe the index the searches
    # actually read. A fresh stats read can cross an ingest and report
    # 11 files while the search saw the previous 4-file snapshot.
    stats = _index_stats(results) or _corpus_stats(ctx)
    if stats.get("complete") is False:
        # The manifest exists but its payload does not (a crash, or a
        # writer outside this process). That is not a corpus miss, and
        # it must never be reported as "nothing in N files covers it."
        return {**base, "type": "answer",
                "text": "The search index is still being rebuilt or is "
                        "incomplete, so I can't search it yet. Try again "
                        "in a moment.",
                "outcome": "REFUSED", "verdict": None}
    files = stats["files"]
    if not hits and read is None:
        if files:
            # Step 4's named gap: the queries that ran and came back
            # empty, in the answer — a scored-correct miss, never a
            # confident silent fill-in
            return _gap_answer(q, ran, files, base)
        return {**base, "type": "answer",
                "text": "This chat has no sources yet — open + above the "
                        "chatbox, add documents (pdf, docx, xlsx, csv, md…), "
                        "and ask me anything in them.",
                "outcome": "REFUSED", "verdict": None}
    return _corpus_answer(q, ran, files, hits, reads, base)


def _vision_answer(view: ToolResult | None, read: ToolResult | None,
                   base: dict) -> dict:
    """The eyes' turn: the look's description when it worked, the
    honest degradation when it couldn't. The extraction (when one ran)
    is reported either way — the images it wrote to disk are real work
    the ask produced, and an empty extraction IS the answer ("no
    pictures in that document"), never an error dressed up as one.
    Offline this is the $0 path's own contract: the extraction
    walks a zip with no model involved, and the look says exactly why
    it can't look."""
    images = _extracted_images(read)
    name = Path(str((read.data or {}).get("path", ""))).name \
        if read is not None else ""
    if view is not None and view.ok:
        text = " ".join(str((view.data or {}).get("description", ""))
                        .split())
        return {**base, "type": "answer",
                "text": (text[:_MAX_ANSWER_CHARS]
                         or "(the vision model returned nothing)"),
                "outcome": "ANSWERED", "verdict": None}
    if view is not None and not view.ok:
        error = (view.summary or "the vision chain failed").rstrip(".")
        if images:
            out_dir = (read.data or {}).get("out_dir", "media")
            return {**base, "type": "answer",
                    "text": f"I pulled {len(images)} image(s) out of "
                            f"{name} (saved under {out_dir}), but I can't "
                            f"look at them: {error}. The files are on "
                            f"disk — with the model service configured "
                            f"(an API key) I'd describe what they show.",
                    "outcome": "REFUSED", "verdict": None}
        return {**base, "type": "answer",
                "text": f"I can't look at that image: {error}.",
                "outcome": "REFUSED", "verdict": None}
    # the look was skipped: either the container wouldn't open, or it
    # opened and carried no pictures at all
    if read is not None and not read.ok:
        error = (read.data or {}).get("error", "see the trace")
        return {**base, "type": "answer",
                "text": f"Couldn't look inside: {error}",
                "outcome": "REFUSED", "verdict": None}
    return {**base, "type": "answer",
            "text": f"{name} carries no embedded images — there's "
                    f"nothing to look at.",
            "outcome": "ANSWERED", "verdict": None}


def _corpus_answer(q: Question, ran: list[str], files: int,
                   hits: list[dict], reads: list[ToolResult],
                   base: dict) -> dict:
    """Extractive composition: the strongest sentences from the strongest
    hits, citation-numbered in the order used.

    The decomposed contract grades the candidates (lava.decompose): a
    number wants the sentence that carries the digit (extractive means
    verbatim — the copy cannot round or recompute); a procedure keeps
    its sequence and gets room for it; a comparison answers BOTH sides
    or names the missing one; an existence says its yes/no explicitly —
    and a hit no sentence of which answers an existence question is a
    miss in substance: the negative, never a 'Yes' built from an
    irrelevant chunk. Every sentence is still a sentence from a hit,
    by construction."""
    q_terms = content_terms(q.text)
    candidates: list[tuple[float, int, str, dict]] = []  # score, pos, sent, hit
    position = 0
    for hit in hits:
        # a read of this hit's file supplies the fuller passage; the
        # hit's own chunk text is the fallback
        text = None
        for read in reads:
            data = read.data or {}
            body = data.get("content")
            if body and Path(str(data.get("path", ""))).name == hit["file"]:
                text = str(body)
                break
        if text is None:
            text = hit.get("text", "")
        for sent in split_sentences(text):
            if len(sent) < 25:
                continue
            sent = re.sub(r"\s+", " ", sent)     # file line breaks are not
            #                                    # the reader's business
            terms = content_terms(sent)
            score = len(terms & q_terms) / (1 + len(terms) * 0.02)
            if score > 0:
                candidates.append((score + hit.get("score", 0) * 0.01 +
                                   _contract_bonus(sent, q),
                                   position, sent, hit))
            position += 1
    if not candidates:
        if hits:
            best = hits[0]
            if q.predicate == EXISTENCE or best.get("bm25", 0) <= 0:
                # nothing answers, and the best 'hit' is not even a
                # lexical match (dense-only noise): the named gap —
                # never a confident fill-in from an irrelevant chunk
                return _gap_answer(q, ran, files, base)
            return {**base, "type": "answer",
                    "text": re.sub(
                        r"\s+", " ", best["text"][:_MAX_ANSWER_CHARS]).strip()
                        + " [1]",
                    "verdict": "PARTIAL", "outcome": "ANSWERED",
                    "citations": [best["citation"]]}
        return _gap_answer(q, ran, files or 0, base)
    candidates.sort(key=lambda c: (-c[0], c[1]))
    cap = _MAX_ANSWER_SENTENCES
    if q.contract in ("steps", "list"):
        cap = 8                   # a sequence or a list needs its room
    chosen: list[tuple[float, int, str, dict]] = []
    if q.predicate == COMPARISON and len(q.sides) == 2:
        # the alignment trap: answer both sides or name the missing one —
        # the strongest sentence from EACH side first, then fill by score
        for _phrase, side in q.sides:
            want = set(side)
            for cand in candidates:
                if cand not in chosen and content_terms(cand[2]) & want:
                    chosen.append(cand)
                    break
        for cand in candidates:
            if len(chosen) >= cap:
                break
            if cand not in chosen:
                chosen.append(cand)
    else:
        chosen = candidates[:cap]
    chosen.sort(key=lambda c: c[1])          # answer in document order
    if q.predicate == HARD_NUMBER and len(chosen) > 1:
        # a value question leads with its value: the digit-carrying
        # sentence comes first, whatever page it sits on — the ask was
        # "how much", the answer opens with the number
        best = max(chosen, key=lambda c: c[0])
        chosen.remove(best)
        chosen.insert(0, best)
    citations: list[str] = []
    markers: list[str] = []
    for _score, _pos, sent, hit in chosen:
        if hit["citation"] not in citations:
            citations.append(hit["citation"])
        markers.append(f"{sent} [{citations.index(hit['citation']) + 1}]")
    text = " ".join(markers)
    if q.predicate == COMPARISON and len(q.sides) == 2:
        # the side no passage covered, named explicitly — never a
        # confident silent fill-in
        for _phrase, side in q.sides:
            if not any(content_terms(c[2]) & set(side) for c in chosen):
                text += f" — nothing in the sources covers {_phrase}."
    if q.predicate == EXISTENCE:
        text = "Yes — " + text
    if len(text) > _MAX_ANSWER_CHARS:
        text = text[:_MAX_ANSWER_CHARS].rsplit(" ", 1)[0] + " …"
    verdict = "SUPPORTED" if len(citations) > 1 or len(chosen) >= 3 \
        else "PARTIAL"
    return {**base, "type": "answer", "text": text, "verdict": verdict,
            "outcome": "ANSWERED", "citations": citations}


_STEP_MARKER_RE = re.compile(
    r"\b(?:first|second|third|then|next|after that|finally|lastly|step)\b"
    r"|\d+\s*[).:]", re.I)


def _contract_bonus(sent: str, q: Question) -> float:
    """The CONTRACT slot grades the candidates: a hard number wants the
    digit-carrying sentence, a procedure wants its step markers. Small
    honest nudges — they reorder what retrieval already found, they
    never fabricate a sentence no source said."""
    if (q.predicate == HARD_NUMBER or q.contract == "number") and \
            re.search(r"\d", sent):
        return 1.0
    if q.contract == "steps" and _STEP_MARKER_RE.search(sent):
        return 0.5
    return 0.0


def _gap_answer(q: Question, ran: list[str], files: int,
                base: dict) -> dict:
    """The named gap — Step 4's honest miss: the queries that ran and
    came back empty, in the answer, so the miss is auditable. An
    existence gets its negative explicitly ('No — nothing mentions…');
    every predicate gets where to go next."""
    searched = ", ".join(f"'{r}'" for r in ran[:4]) or "the corpus"
    if q.predicate == EXISTENCE:
        text = (f"No — nothing in this chat's {files} indexed file(s) "
                f"mentions that. I searched {searched} and the corpus "
                f"doesn't cover it. Add the document that does and I'll "
                f"cite it.")
    else:
        text = (f"Nothing in this chat's {files} indexed file(s) covers "
                f"that. I searched {searched} and found nothing. Add the "
                f"document that covers it and I'll cite it.")
    return {**base, "type": "answer", "text": text,
            "outcome": "ANSWERED", "verdict": "UNSUPPORTED",
            "citations": []}


def _is_corpus_gap(answer: dict) -> bool:
    """The named-gap miss's structural signature: an answer, ANSWERED,
    UNSUPPORTED, nothing cited — what ``_gap_answer`` produces and
    nothing else (the unreadable-page miss answers WEB_ANSWERED).
    Matched by fields, never by wording: the gap text can be reworded,
    this signature can't drift."""
    return (answer.get("type") == "answer"
            and answer.get("outcome") == "ANSWERED"
            and answer.get("verdict") == "UNSUPPORTED"
            and not answer.get("citations"))


def _llm_down_answer(gap: dict, exc: LLMUnavailable) -> dict:
    """What the turn says when the model chain died before it and the
    rules path's own miss is all there is: in place of the gap
    answer's claim that the corpus doesn't cover the ask. The files
    may well cover it; what's missing is the smart path, and the gap
    text would send the user hunting for a document that is already
    indexed. The WORDS live in prompts.yaml (``llm_unavailable_answer``,
    validated at boot like every prompt key — nothing user-facing is
    written here); the user-facing words carry NO model-service
    internals (no model names, HTTP codes or finish reasons — those
    live in the log and the trace), and the shipped template uses no
    ``{failures}`` slot — the replace below keeps it available to a
    rewording that ever wants the reasons back. The outcome is ERROR,
    so the turn never replays (``_is_answered_turn``): a service
    outage is transient, and its answer must not freeze over a
    recovered world — a refusal's discipline."""
    template = load_prompts()["llm_unavailable_answer"]
    # one slot, filled by replace: format() would let a stray brace in
    # a reworded template crash the whole turn on its own words
    text = template.replace(
        "{failures}", str(exc).strip() or "every configured model failed")
    return {**gap, "type": "answer", "text": text,
            "outcome": "ERROR", "verdict": "UNSUPPORTED",
            "citations": []}


def _web_down_answer(answer: dict, exc: LLMUnavailable,
                     results: dict) -> dict:
    """The web-turn twin of ``_llm_down_answer``: the loop's service
    death landed on a turn whose trace has a search but NO fetch — the
    composer's unreadable/unfetchable concession would claim the pages
    could not be read when in fact NO page was ever attempted (the
    model service died between the search and the first fetch). The
    words keep the leads visible ({count}, {name} — the search's own
    data, not re-derived) and, like ``llm_unavailable_answer``, carry
    NO model-service internals (the {failures} slot exists but the
    shipped words don't use it — the reasons live in the log); the
    outcome is ERROR, so a transient outage's answer never freezes
    into the replay store (``_is_answered_turn`` skips ERROR)."""
    sr = results.get("search")
    hits = (sr.data or {}).get("results") or [] if sr is not None else []
    top = hits[0] if hits else {}
    template = load_prompts()["web_answer_service_down"]
    text = template.replace(
        "{count}", str(len(hits))).replace(
        "{name}", str(top.get("title") or top.get("url")
                      or "the top result")).replace(
        "{failures}", str(exc).strip() or "every configured model failed")
    return {**answer, "text": text, "outcome": "ERROR",
            "verdict": "UNSUPPORTED", "citations": []}


def _search_results(results: dict) -> list[ToolResult]:
    """Every local_search the turn ran, in run order (the per-step
    ``local_search#seq`` results — see Agent._execute): both sides of
    a comparison, both rounds of a re-query, not just the last one."""
    found: list[tuple[int, ToolResult]] = []
    for key, value in results.items():
        if isinstance(value, ToolResult) and key.startswith("local_search#") \
                and key.split("#", 1)[1].isdigit():
            found.append((int(key.split("#", 1)[1]), value))
    found.sort(key=lambda pair: pair[0])
    return [value for _seq, value in found]


def _read_results(results: dict) -> list[ToolResult]:
    """Every read_file the turn ran, in run order — the composer pairs
    each with the hits it covers (a comparison reads both sides)."""
    found: list[tuple[int, ToolResult]] = []
    for key, value in results.items():
        if isinstance(value, ToolResult) and key.startswith("read_file#") \
                and key.split("#", 1)[1].isdigit():
            found.append((int(key.split("#", 1)[1]), value))
    found.sort(key=lambda pair: pair[0])
    return [value for _seq, value in found]


def _prefetched_fetch(results: dict) -> ToolResult | None:
    """The search tool's in-call page read (``prefetch=1``) IS a fetch:
    when the turn never ran an explicit fetch_content, the prefetched
    page is surfaced as the fetch it represents — the degraded composer
    then answers from real page text instead of conceding that nothing
    was read (which would be a lie: the page WAS read, in-call)."""
    search = results.get("search")
    if not isinstance(search, ToolResult) or not search.ok:
        return None
    hits = (search.data or {}).get("results") or []
    page = hits[0].get("page") if hits else None
    if not isinstance(page, dict) or not page.get("text"):
        return None
    url = page.get("url") or ""
    summary = f"{url.split('/')[2] if '//' in url else url}: " \
              f"{page.get('kind', 'html')} (read in-call by search)"
    return ToolResult("fetch_content", True, page, summary=summary)


def _fetch_results(results: dict) -> list[ToolResult]:
    """Every fetch_content the turn ran, in run order — the web
    composer reads them ALL: the forked plan fetched the primary page
    and the corroborating one, and a sequential plan may have fetched
    just the one. Run order is the plan's ranking (primary first)."""
    found: list[tuple[int, ToolResult]] = []
    for key, value in results.items():
        if isinstance(value, ToolResult) and \
                key.startswith("fetch_content#") \
                and key.split("#", 1)[1].isdigit():
            found.append((int(key.split("#", 1)[1]), value))
    found.sort(key=lambda pair: pair[0])
    return [value for _seq, value in found]


def _merged_hits(results: dict) -> list[dict]:
    """Every retrieval's hits in run order, deduped by chunk — a chunk
    both comparison queries found appears once, at its best score."""
    merged: list[dict] = []
    seen: dict = {}
    for result in _search_results(results):
        if not result.ok:
            continue
        for hit in (result.data or {}).get("hits", []):
            cid = hit.get("chunk_id")
            if cid is not None and cid in seen:
                i = seen[cid]
                merged[i]["score"] = max(merged[i].get("score", 0.0),
                                         hit.get("score", 0.0))
                continue
            if cid is not None:
                seen[cid] = len(merged)
            merged.append(dict(hit))
    return merged


def _ran_queries(results: dict) -> list[str]:
    """Every local_search query the turn ran, both rounds — the 'I
    searched X, Y, Z' of the named gap, taken from what actually ran."""
    queries: list[str] = []
    for result in _search_results(results):
        if not result.ok:
            continue
        query = (result.data or {}).get("query")
        if query and query not in queries:
            queries.append(str(query))
    return queries


def _index_stats(results: dict) -> dict | None:
    """The index snapshot the turn's searches actually saw.

    ``local_search`` reports the manifest/chunk counts from the Index
    object it queried. The composer prefers those over a fresh
    ``corpus.stats()`` read, because an ingest can land between the
    search and the composition: without this, a gap says '11 indexed
    files' while the search only ever saw the previous 4.
    """
    for result in reversed(_search_results(results)):
        data = result.data or {}
        if result.ok and isinstance(data, dict) and "index_files" in data:
            return {
                "files": int(data.get("index_files") or 0),
                "chunks": int(data.get("index_chunks") or 0),
                "placeholders": int(data.get("index_placeholders") or 0),
            }
    return None


# rule 3's url signals — DATA, not code, like the triage markers: the
# paths and hosts where the ISSUING BODY publishes the fact itself (the
# official docs, the release notes, the filing, the press release) live
# in settings.yaml (triage.primary_url_patterns). A blog summarizing it
# is none of these; the source that created the fact is the one that
# knows when it changed. Compiled once per content (settings.yaml is
# mtime-cached, so a re-read is cheap), case-blind.
_PRIMARY_URL_CACHE: tuple[tuple[str, ...], re.Pattern] | None = None


def _primary_url_re() -> re.Pattern:
    """The issuing-body url signals as one compiled alternation, built
    from settings.yaml's triage.primary_url_patterns (cached by
    content — the file re-read finds the cache invalid). Every entry is
    a regex fragment, joined with '|'; the empty vocabulary matches
    nothing — no page is primary, every web answer is labeled secondary
    until the file says otherwise."""
    global _PRIMARY_URL_CACHE
    patterns = tuple(str(p).strip() for p in
                    settings()["triage"]["primary_url_patterns"]
                    if str(p).strip())
    if _PRIMARY_URL_CACHE is not None and _PRIMARY_URL_CACHE[0] == patterns:
        return _PRIMARY_URL_CACHE[1]
    pattern = re.compile("|".join(patterns), re.I) if patterns \
        else re.compile(r"(?!)")        # empty vocabulary: nothing matches
    _PRIMARY_URL_CACHE = (patterns, pattern)
    return pattern


def _fetch_candidates(search: ToolResult | None, count: int = 2) -> list[str]:
    """The pages worth fetching, best first, deduped by HOST — the
    cross-reference's fetch list. Rule 3's score ranks every result
    (the issuing body's own page +2, a dated one +1, a TITLE that
    speaks the query's own terms scores by how many it speaks — an
    engine can rank a literal python-snake story first for a
    python-VERSION ask, and the question's terms in the title are the
    topical vote; the engine's
    ranking breaks ties — first-with-max wins, never overridden by
    this score), then hosts dedupe the walk: two pages on one site are
    one source, so the SECOND candidate is the best result from a
    DIFFERENT site — the corroborator. ``count`` caps the list; one
    candidate means a single-source answer, labeled as one."""
    if search is None or not search.ok:
        return []
    query = str((search.data or {}).get("query") or "")
    q_terms = content_terms(query) or None
    scored: list[tuple[int, int, str]] = []
    for i, hit in enumerate((search.data or {}).get("results", [])):
        url = hit.get("url", "")
        if not url.startswith("http"):
            continue
        score = 1
        if _primary_url_re().search(url):
            score += 2          # the issuing body's own page
        if hit.get("published"):
            score += 1           # dated: recency is provable
        if q_terms:
            # the topical vote, by COUNT: a title that speaks more of
            # the question's own words is the better page to read (an
            # engine can rank a literal python-snake story first for a
            # python-VERSION ask; both match 'python', but only the
            # real story matches 'version' and 'stable' too)
            score += len(content_terms(str(hit.get("title") or "")) & q_terms)
        scored.append((-score, i, url))
    scored.sort()                # stable: ties keep the engine's order
    out: list[str] = []
    hosts: set[str] = set()
    for _score, _i, url in scored:
        host = urlsplit(url).netloc.lower()
        if host in hosts:
            continue
        hosts.add(host)
        out.append(url)
        if len(out) >= count:
            break
    return out


def _best_search_url(search: ToolResult | None) -> str | None:
    """Which search result to fetch — the recency discipline's rule 3:
    primary source beats aggregator. The tool's order is the relevance
    ranking; within it, the issuing body's own page wins over a blog
    summarizing it, and a dated result beats an undated one (its
    recency is at least provable). First wins ties — the tool's ranking
    is the tiebreaker, never overridden by this score."""
    candidates = _fetch_candidates(search, count=1)
    return candidates[0] if candidates else None


def _web_answer(question: str, fetch: ToolResult, results: dict,
                base: dict) -> dict:
    """A web answer opens with the fact (no announcement — the trace
    chips already said search + fetch): extractive sentences from the
    fetched page, cited — and DATED evidence only, per the recency
    discipline:

    * rule 2 — the PAGE's own publication date (fetch_content reads it
      off the page) leads; the search listing's date is the fallback,
      because a headline can be recent while the article is stale, or
      vice versa;
    * rule 4 — a page that shows no date anywhere is marked UNDATED —
      never dressed up as current (an undated number is not a current
      number); when the page and its listing disagree, the page's date
      leads and the listing's is said, not hidden;
    * rule 5 — a dated figure's AGE is computed against the host clock
      (``lava.utils.age_words``, from the ts the tools parsed — never
      re-derived from a year string) and stated in the lead: "Reported
      2026-11-30 (2 days old):", the reader spared the arithmetic. And
      it is ENFORCED, not just stated: for an ask whose fact MOVES
      (``_is_changing``), evidence older than ``search.stale_after_days``
      is labeled stale and the verdict capped at PARTIAL — corroboration
      may stand, SUPPORTED never blesses stale evidence for a moving
      fact (a stable fact may rest on an old page: a definition does
      not expire, and no stale label fires for it);
    * the cross-reference — the plan fetched a SECOND page from a
      different site (``_web_plan``): when it states the same thing,
      its own sentence is quoted beside the answer and it joins the
      citations; when its date disagrees with the primary's, the
      disagreement is said, never averaged (the primary page's leads,
      it is the better-sourced one); when there is no second page — or
      it never answered — the answer is labeled single-source; and when
      the page the answer rests on is not the issuing body's own (rule
      3's url signals), it is labeled secondary. The LABELS are
      prompts.yaml's (``web_answer_*``) — words from the file, facts
      from the tools, nothing user-facing written here.
    """
    prompts = load_prompts()
    # shells excluded: a fetched redirector page (kind=shell) is a
    # technical success with nothing readable inside — the composer
    # reads only pages that carry text
    pages = [p for p in _fetch_results(results) or [fetch]
             if p is not None and p.ok and isinstance(p.data, dict)
             and (p.data or {}).get("kind") != "shell"]
    search = results.get("search")
    search_results = (search.data or {}).get("results", []) if search else []

    def page_facts(result: ToolResult) -> dict:
        """One fetched page's evidence: its text, its url, the date on
        the PAGE itself (rule 2) with the listing's as fallback, the
        sentences that answer the ask — and the ts that date parses
        to (rule 5: the age's anchor — the fetch attached it, or the
        date strings re-parse, whichever the page offered)."""
        page = result.data or {}
        q_terms = content_terms(question)
        picked = [sent for sent in split_sentences(str(page.get("text", "")))
                  if len(sent) >= 30 and content_terms(sent) & q_terms][:4]
        listed = ""
        for hit in search_results:
            if hit.get("url") == page.get("url"):
                listed = hit.get("published") or ""
                break
        on_page = str(page.get("published") or "")
        ts = (page.get("published_ts")          # attached by the fetch
              or _parse_date(on_page) or _parse_date(listed))
        return {"page": page, "src": str(page.get("url") or ""),
                "picked": picked, "listed": listed, "on_page": on_page,
                "published": on_page or listed, "ts": ts}

    facts = [page_facts(p) for p in pages]
    if not facts:
        return _unreadable_page_answer(fetch, search_results, base)
    primary = facts[0]
    corroborator = facts[1] if len(facts) > 1 else None
    # the primary page never answered, but the second source did:
    # compose from the one that speaks (still extractive, still cited)
    if not primary["picked"] and corroborator and corroborator["picked"]:
        primary, corroborator = corroborator, None

    page, src, picked = primary["page"], primary["src"], primary["picked"]
    listed, on_page, published = (primary["listed"], primary["on_page"],
                                   primary["published"])
    ts, age = primary["ts"], age_words(primary["ts"])
    conflict = bool(on_page and listed and on_page != listed)
    if published:
        lead = prompts["web_answer_dated_lead"].replace("{date}", published)
        # rule 5: the computed age rides the lead — "Reported {date}
        # ({age}): " — the reader never does the date math. A date that
        # won't parse back to a ts keeps its slot dropped rather than
        # a guessed age beside it
        if age:
            lead = lead.replace("{age}", age)
        else:
            lead = lead.replace(" ({age})", "")
    else:
        # rule 4: an undated figure is marked undated — never dressed
        # up as current (an undated number is not a current number)
        lead = prompts["web_answer_undated_lead"]
    # rule 5's enforcement: for a fact that MOVES, dated evidence past
    # the window is labeled stale and its verdict capped — computed
    # here against the host clock, never judged from the year string.
    # The window is data (search.stale_after_days, matching the news
    # engine's week default); a stable fact never trips this — an old
    # page is a fine place for a definition to live
    stale = ""
    if ts is not None and _changing_verdict(question):
        try:
            window = float(settings()["search"]["stale_after_days"])
        except (KeyError, TypeError, ValueError):
            window = 7.0
        if age_seconds(ts) / 86400 > window:
            stale = prompts["web_answer_stale"].replace("{age}", age)
    # rule 4: a disagreement is said, not hidden or averaged — the
    # page's date leads (it is the better-sourced date), the listing's
    # is named after the fact
    note = (prompts["web_answer_date_note"]
            .replace("{on_page}", on_page)
            .replace("{listed}", listed)) if conflict else ""
    if not picked:                            # no page answered: say so
        return {**base, "type": "answer",
                "text": lead + prompts["web_answer_page_mute"]
                        .replace("{url}", src),
                "outcome": "WEB_ANSWERED", "verdict": "PARTIAL",
                "citations": []}
    answer = " ".join(picked)[:_MAX_ANSWER_CHARS]
    # only the page the answer cites ships as a reference: the other
    # search results were leads the composer did not use, and a source
    # nothing cites is not a reference — the row below the bubble must
    # not grow one
    citations: list[str] = [_cite_with_date(src, published)]
    text = f"{lead}{answer}{note} [1]"
    # corroboration is what earns SUPPORTED — a page alone, however
    # many of its sentences carried the answer, is a PARTIAL (the
    # single-source label below says the same in words)
    verdict = "PARTIAL"
    # --- the cross-reference (a second page from a different site) --- #
    corroborated = False
    if corroborator is not None and corroborator["picked"]:
        # topical corroboration, checked not assumed: the second page's
        # answer and the first's must share content terms — the same
        # subject, independently stated
        corroborated = bool(
            content_terms(" ".join(corroborator["picked"]))
            & content_terms(" ".join(picked)))
        c_src = corroborator["src"]
        c_published = corroborator["published"]
        if corroborated:
            host = urlsplit(c_src).netloc or c_src
            quote = corroborator["picked"][0][:140]
            clause = prompts["web_answer_corroborated"] \
                .replace("{host}", host).replace("{quote}", quote)
            text += f" ({clause} [2])"
            citations.append(_cite_with_date(c_src, c_published))
            verdict = "SUPPORTED"
            # a dated disagreement between two corroborating pages is
            # said, not hidden (discrepancy is data) — the primary
            # page's date leads (the better-sourced one), the second's
            # is named beside it, never averaged away. Only when both
            # actually state a date; an undated page cannot disagree
            if published and c_published and published != c_published:
                clause = prompts["web_answer_date_conflict"] \
                    .replace("{primary}", published) \
                    .replace("{other}", c_published)
                text += f" ({clause})"
    if not corroborated:
        # no second page, or the second never said the same thing: one
        # source alone states the figure — labeled, not disguised
        text += f" ({prompts['web_answer_single_source']})"
    if not _primary_url_re().search(src):
        # the answer rests on a page that is not the issuing body's own:
        # secondary is a label, not a secret (rule 2)
        text += f" ({prompts['web_answer_secondary']})"
    if stale:
        # dated, corroborated even — but too old for a fact that moves:
        # the label says the age, the verdict refuses to bless it
        text += f" ({stale})"
        verdict = "PARTIAL"
    return {**base, "type": "answer", "text": text,
            "verdict": verdict, "outcome": "WEB_ANSWERED",
            "citations": citations}


def _cite_with_date(url: str, published: str) -> str:
    """A citation that carries its date when it has one: 'url (date)' —
    a web answer's evidence ages, and the citation should say how."""
    if published:
        return f"{url} ({published})"
    return url


def _unreadable_page_answer(fetch: ToolResult | None, leads: list[dict],
                             base: dict) -> dict:
    """Gate 4's web concession: the search found leads, but the page
    never got read — the fetch failed (paywall, dead link, offline), or
    nothing among the results was a fetchable page. A snippet is a
    lead, never proof, so nothing is verified here: the answer says
    exactly that (UNVERIFIED is a defined, honest output — never a
    plausible-looking composition from snippets) and offers the lead it
    could not read, instead of silently dropping it. The words are
    prompts.yaml's (``web_answer_unreadable`` / ``unfetchable``);
    the facts ({count}, {name}, {why}) are the tools' own."""
    prompts = load_prompts()
    top = leads[0] if leads else {}
    name = (top.get("title") or top.get("url") or "the top result")
    if fetch is not None:
        why = str((fetch.data or {}).get("error") or fetch.summary
                  or "the fetch failed")
        text = (prompts["web_answer_unreadable"]
                .replace("{count}", str(len(leads)))
                .replace("{name}", name)
                .replace("{why}", why))
    else:
        text = (prompts["web_answer_unfetchable"]
                .replace("{count}", str(len(leads)))
                .replace("{name}", name))
    return {**base, "type": "answer", "text": text,
            "outcome": "WEB_ANSWERED", "verdict": "UNSUPPORTED",
            "citations": []}


def _meta_answer(base: dict, ctx: ToolContext, agent,
                  question: str = "") -> dict:
    """Gate 1, row one's zero-tool answer: who lava is and what it can
    do RIGHT NOW — built from the live registry and this chat's actual
    sources (the same facts context_status reports, read from the
    objects the turn already holds — no tool call is needed to say
    them, and none is made).

    An identity ask (``about.identity_ask`` — "who created you", "who
    are you") also names the AUTHOR — from the package's own metadata
    (``lava.about``, whose single source of truth is pyproject.toml),
    never a string written here. No metadata names one: the line is
    omitted, not invented. A bare greeting keeps the short intro; the
    creator is named when asked about, not at every hello."""
    groups = sorted(_group_summary(agent.registry)) if \
        getattr(agent, "registry", None) is not None else []
    sources: list[str] = []
    corpus = getattr(ctx, "corpus", None)
    if corpus is not None:
        try:
            sources = [s["file"] for s in
                       corpus.sources(ctx.chat_id or None)]
        except Exception:
            sources = []
    lines = ["Hi — I'm lava, the assistant on this machine."]
    made_by = author() if identity_ask(question or "") else ""
    if made_by:
        lines.append(f"I was created by {made_by}.")
    if groups:
        lines.append(f"I work in {', '.join(groups)} — "
                     f"{len(agent.tools)} tools in all.")
    if sources:
        shown = ", ".join(sources[:5]) + (" …" if len(sources) > 5 else "")
        lines.append(f"This chat has {len(sources)} indexed source(s): "
                     f"{shown}.")
    else:
        lines.append("No sources indexed in this chat yet — add documents "
                     "and I'll read them and cite them.")
    lines.append("What would you like to do?")
    return {**base, "type": "answer", "text": " ".join(lines),
            "outcome": "ANSWERED", "verdict": None}


def _status_answer(status: ToolResult, base: dict, ctx: ToolContext,
                   agent: Agent) -> dict:
    """The status turn: context fill, notes, corpus, toolkit — the exact
    picture the Settings button asks for."""
    data = status.data or {}
    corpus_stats = _corpus_stats(ctx)
    fill = data.get("context_fill", "0%")
    notes = data.get("notes", [])
    lines = [
        f"Context: {fill} of the working window "
        f"({data.get('context_used_chars', 0):,} of "
        f"{data.get('context_budget_chars', 0):,} chars); "
        f"{len(notes)} note(s) survive turns.",
        f"Corpus (this chat): {corpus_stats['files']} file(s), "
        f"{corpus_stats['chunks']} chunks, "
        f"{corpus_stats['placeholders']} unreadable.",
    ]
    if notes:
        lines.append("Notes: " + ", ".join(notes[:8]) +
                     (" …" if len(notes) > 8 else ""))
    lines.append(f"Toolkit ({len(agent.tools)} tools): " +
                 ", ".join(agent.tools) + ".")
    stack = _stack_line(agent)
    if stack:
        lines.append(stack)
    return {**base, "type": "answer", "text": " · ".join(lines),
            "outcome": "ANSWERED", "verdict": None}


def _stack_line(agent: Agent) -> str:
    """The configured model/provider stack, one line — what hello also
    carries (LLM primary + fallback + temperature, search provider)."""
    config = getattr(agent, "config", None)
    if config is None:
        return f"Planner: {agent.planner_kind}." if \
            getattr(agent, "planner_kind", None) else ""
    s = config.stack_summary()
    llm = s["llm"]
    search = s["search"]
    planner = getattr(agent, "planner_kind", "rules")
    return (f"Planner: {planner} · LLM: {llm['primary']} "
            f"(temp {llm['temperature']}) with {llm['fallback']} as "
            f"fallback{' — configured' if llm['configured'] else ' (no key: rule planner)'} · "
            f"Search: {search['provider']} (fallback: duckduckgo).")


# --------------------------------------------------------------------------- #
# small helpers                                                                 #
# --------------------------------------------------------------------------- #

def _corpus_stats(ctx: ToolContext) -> dict:
    corpus = getattr(ctx, "corpus", None)
    if corpus is None:
        return {"files": 0, "chunks": 0, "placeholders": 0}
    try:
        return corpus.stats(ctx.chat_id or None)
    except Exception:
        return {"files": 0, "chunks": 0, "placeholders": 0}


def _corpus_empty(ctx: ToolContext) -> bool:
    """True when this chat has NOTHING indexed (or no corpus is wired
    at all) — the triage row's own boundary: nothing is internal, so a
    non-internal ask is a PUBLIC fact and the web is where it lives
    (the corpus has nothing to say about a question it holds no
    documents for). An ours-worded or doc-named ask still says internal
    and stays with the workhorse: an internal miss is a named gap, not
    a web question."""
    return _corpus_stats(ctx)["files"] == 0


def _first_data_citation(ctx: ToolContext) -> str:
    p = _first_data_file(ctx)
    return p.name if p else ""


# planning placeholders the agent resolves between calls (see
# Agent._resolve_placeholders): the plan could not know the search's
# best url, the retrieval's top file, or which image the extraction
# pulled out when it was written. _1/_2 are the comparison plan's two
# sides (parallel queries, aligned reads); SEARCH_TOP_2 is the
# cross-reference's corroborator (the best result on a second site)
SEARCH_TOP = "__SEARCH_TOP__"
SEARCH_TOP_2 = "__SEARCH_TOP_2__"
CORPUS_TOP = "__CORPUS_TOP__"
CORPUS_TOP_1 = "__CORPUS_TOP_1__"
CORPUS_TOP_2 = "__CORPUS_TOP_2__"
IMAGES_TOP = "__IMAGES_TOP__"
