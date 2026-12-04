"""The agentic loop — lava's real execution engine.

    understand → plan → select tools → execute → observe → evaluate
                 ↑                                          │
                 └────────────── continue ──────────────────┘
                                    │
                              respond

The deterministic planner (``agent.plan_tools``) lays out a whole plan
before anything runs; this loop is the other thing: an LLM that works
one step at a time and READS what each tool returned before it decides
the next one. That difference is the whole point — a search that comes
back empty redirects the loop, a bash error gets fixed, a partial
answer gets one more call, and "verify it worked" is a real step, not
a hopeful assumption.

The protocol (``config/prompts.yaml``, ``agentic_system``): every LLM
reply is ONE JSON object — ``{"thought": …, "tool": …, "args": …}`` to
act, ``{"answer": …}`` to respond — plus the dependency-management
form: ``{"thought": …, "calls": […]}`` fires the INDEPENDENT calls of
one decision CONCURRENTLY (declared order preserved in the
observations, the citations and the trace), while a call that needs
another's result is issued after the observation it reads. The
thought is lava's live narration: it rides the ``agent_progress``
event (the UI's status line).

Every step is validated against the tool registry before it can run
(a hallucinated tool or parameter becomes an observation the loop
adapts to, never a crash), and the whole loop degrades honestly:
gateway down with nothing done → the deterministic planner answers;
gateway down mid-loop or steps exhausted → the extractive composer
builds the answer from the trace that DID run. A turn that can
neither finish nor fail is cut by the step/wall-clock guardrails.

Interruption belongs here too, not as an afterthought: the loop checks
the turn's cancel event before every gateway call and every tool call
(a Stop must cut the THINKING, not just the tail), and the
observations it builds are the same text the answer cites from.

And the window is ENGINEERED, not endured: the opening conversation
rides graduated (recent turns whole, older answers folded to digests —
``_open_messages``), and past 95% of the working-set budget the loop
folds its own oldest observations into store-backed one-liners
(``_fold_for_window``) — the full texts live behind the same
``result_read`` paging the oversized tool results use, so the window
is managed by code that moves data out of it, never by hope that it
holds.
"""

from __future__ import annotations

import datetime
import json
import re
import threading
import time
from pathlib import Path

from lava.about import author, identity_ask
from lava.answer.citations import keep_cited
from lava.config import load_prompts
from lava.llm import LLMUnavailable
from lava.utils import get_logger

log = get_logger("lava.agentic")


def _is_unsafe(command: str) -> bool:
    """The bash denylist, shared with the deterministic planner (a
    deferred import — lava.agent imports this module first)."""
    from lava.agent import is_unsafe_command
    return is_unsafe_command(command)

_MAX_OBS_CHARS = 2600     # an observation's rendered cap (the store
#                          # holds the rest; result_read pages it back)
_MAX_BATCH_CALLS = 3      # one decision's concurrent calls — more is a
#                          # smell, not a strategy; sequence them instead
_MAX_BATCH_OBS_CHARS = _MAX_OBS_CHARS * 2   # a batch block's total cap
_CONTEXT_PRESSURE = 0.8    # the working set's fill that warns once:
#                          # notes go down BEFORE the boundary bites
_COMPACT_PRESSURE = 0.95   # the fill where the code stops advising and
#                          # folds — the window is managed, not hoped at
_COMPACT_RELIEF = 0.8      # fold until the set (with the incoming
#                          # observation) is back under the warn line
_COMPACT_KEEP_OBS = 2      # newest observations that stay verbatim —
#                          # the loop's freshest evidence, and the
#                          # incoming one counts first among them
_ECHO_CHARS = 800          # the decision echo's cap (a working-set cost)
# the opening set is graduated, not raw: recent turns verbatim (a
# follow-up resolves from them), older ones as digests — the question
# always whole, the answer folded
_HISTORY_VERBATIM = 4
_HISTORY_DIGEST_CHARS = 240

# the loop's words are prompts.yaml's — nudges, the context counsel,
# the fold notice, the bash-refusal sentence — read here per use (the
# file is mtime-cached, so a read is a stat and a dict hit). The
# mechanism around them stays code: the "OBSERVATION — " envelope the
# fold detector pattern-matches, the echo JSON, the store pointers.
# Words here, structure there — the split every prompt keeps.


def _nudge_json() -> str:
    """What the loop replies when a model reply was not one JSON
    object (prompts.yaml ``agentic_nudge_json``): the protocol
    restated as an instruction — tone from the file, the JSON shapes
    part of what it teaches."""
    return load_prompts()["agentic_nudge_json"]


def _nudge_final() -> str:
    """What the loop says when the steps ran out and the answer must
    be forced anyway (prompts.yaml ``agentic_nudge_final``)."""
    return load_prompts()["agentic_nudge_final"]


def _pressure_line(percent: int) -> str:
    """The 80% context counsel, one line appended to an observation
    (prompts.yaml ``agentic_context_pressure``; {percent} filled by
    replace — a reworded template's stray brace must never crash a
    turn on its own words)."""
    return (load_prompts()["agentic_context_pressure"]
            .replace("{percent}", str(percent)))


def _folded_notice() -> str:
    """The 95% fold notice, appended to the observation that crossed
    the boundary (prompts.yaml ``agentic_context_folded``): what the
    code did, told to the model that has to keep working in it."""
    return load_prompts()["agentic_context_folded"]


def _bash_refusal() -> str:
    """The refusal's SENTENCE (prompts.yaml ``agentic_bash_refusal``)
    — the "OBSERVATION — bash REFUSED: " envelope is the loop's like
    every observation's; the sentence is the tone, so the file's."""
    return load_prompts()["agentic_bash_refusal"]


def _working_set_chars(messages: list[dict], incoming: str) -> int:
    """The chars the NEXT gateway call carries: the conversation so
    far, the observation about to join it, and the decision echo's
    cap — the loop's true window, the thing that fills while nobody
    is watching it."""
    return (sum(len(m.get("text") or "") for m in messages)
            + len(incoming) + _ECHO_CHARS)


def _fold_for_window(messages: list[dict], ctx,
                      incoming_len: int) -> int:
    """Fold the oldest working-set entries into one-liners until the
    set fits — the 95% boundary's mechanical half.

    The 80% pressure line is COUNSEL ("note_write the findings");
    this is the code that acts when counsel is not enough: the oldest
    observation messages fold into a one-line summary whose FULL text
    goes into the turn's ResultStore — the same store, the same
    ``result_read`` paging, the oversized tool results already use —
    and the oldest decision echoes fold to their act line. The
    newest ``_COMPACT_KEEP_OBS`` observations (the incoming one
    counts as the first) stay verbatim: the loop's freshest evidence
    is the last thing the window should lose. Folding stops at the
    relief line — the set, incoming observation and echo cap counted,
    back under 80% — or when nothing foldable remains (a window whose
    two newest observations already fill it folds what it can and
    says nothing was lost, because the store holds it). Returns how
    many entries folded (0: nothing foldable, or nothing needed)."""
    target = ctx.budget_chars * _COMPACT_RELIEF - incoming_len - _ECHO_CHARS

    def payload() -> int:
        return sum(len(m.get("text") or "") for m in messages)

    # foldable, oldest first: the observations not among the newest
    # kept, and the decision echoes. An already-folded line starts
    # "[folded", so neither matcher ever picks it up twice.
    obs_idx = [i for i, m in enumerate(messages)
               if m.get("role") == "user"
               and str(m.get("text") or "").startswith("OBSERVATION — ")]
    keep = set(obs_idx[-(_COMPACT_KEEP_OBS - 1):]) if _COMPACT_KEEP_OBS > 1 \
        else set()
    echo_idx = [i for i, m in enumerate(messages)
                if m.get("role") == "assistant"
                and str(m.get("text") or "").startswith('{"')]
    foldable = sorted((set(obs_idx) - keep) | set(echo_idx))
    folded = 0
    for i in foldable:
        if payload() <= target:
            break
        m = messages[i]
        full = str(m.get("text") or "")
        if m["role"] == "user":
            # an observation: the store pages the whole thing back
            rid = ctx.results.put(full)
            new_text = (f"[folded observation — result_read {rid} "
                        f"pages the full text back] {full[:100]}…")
        else:
            # a decision echo: the act line, thought's head kept
            new_text = f"[folded act] {full[:90]}…"
        if len(new_text) >= len(full):
            continue          # a fold must pay for itself: never grow
            #                   # the window to shrink it
        m["text"] = new_text
        folded += 1
    return folded
_MAX_STEPS_DEFAULT = 10
_UNPARSEABLE_LIMIT = 2    # two bad replies in a row: stop nudging
# THINKING SHARES THIS BUDGET (Gemini 3.x/4.x think before they write —
# thinking tokens count against maxOutputTokens). A decision is a few
# hundred visible tokens; the rest is the model's thinking room. Too
# small = the model returns NO parts at all (the "no completion in
# response: 'parts'" failure this replaced).
_MAX_GATEWAY_TOKENS = 8192
# the citation markers the UI styles (see lava.js messageNode) — the
# post-generation check keeps only the ones that resolve
_CITE_RE = re.compile(r"\s*\[(\d{1,2})\]")


def _clock_line() -> str:
    """The CURRENT CLOCK the system prompt ends on — the recency
    discipline's one missing fact, restated per turn.

    The prompt tells the model HOW to date evidence (the page's own
    date, the primary source, undated is not current) but never WHEN
    now is, so "is this figure current?" and "what's today" resolved
    against training time — wrong by months, by construction. The fact
    is the host's own clock, the machine the person is
    actually talking to, read fresh on every call (``_system_prompt``
    rebuilds the line each ask; a boot-time stamp would freeze and
    silently age on a long-running server — the exact failure the
    clock exists to prevent). Local time with its UTC offset, no
    timezone guessing: the host's own zone is the truth available.
    Words from prompts.yaml (``agentic_now_line``), the date from
    the host — the words/facts split every prompt here keeps."""
    stamp = datetime.datetime.now().astimezone().strftime(
        "%A %Y-%m-%d %H:%M UTC%z")
    return load_prompts()["agentic_now_line"].replace("{now}", stamp)


class AgenticLoop:
    """One ask, worked to completion: the LLM decides, tools act,
    observations come back, until the LLM answers.

    Constructed with the ``Agent`` it runs for (it borrows the agent's
    registry, gateway, history and the ``_call`` path so the trace,
    the live events and the transcript stay ONE pipeline whichever
    path a turn takes).
    """

    def __init__(self, agent) -> None:
        self.agent = agent
        self.system_prompt = load_prompts()["agentic_system"]

    # ------------------------------------------------------------------ #
    # the loop                                                            #
    # ------------------------------------------------------------------ #

    def run(self, question: str, ctx, cancel) -> dict:
        """Work ``question`` to an answer event.

        Raises ``InterruptedError`` (the turn was stopped) and
        ``LLMUnavailable`` when the gateway dies BEFORE anything ran
        (the caller then falls back to the deterministic planner; a
        mid-loop death degrades to the extractive composer instead —
        re-running the rules would repeat the tools for nothing).
        """
        agent = self.agent
        gateway = agent.gateway
        system = self._system_prompt(ctx, question)
        messages = self._open_messages(question, ctx)
        trace: list[dict] = []
        results: dict = {}
        citations: list[str] = []
        steps = 0
        unparseable = 0
        context_warned = False      # the pressure warning fires once
        started = time.monotonic()

        while steps < agent.agent_max_steps:
            if cancel.is_set():
                raise InterruptedError("turn interrupted")
            if time.monotonic() - started > agent.agent_budget_s:
                log.info("agentic loop: budget spent (%.0fs)",
                         time.monotonic() - started)
                break
            try:
                text = gateway.chat(messages, system=system,
                                    max_tokens=_MAX_GATEWAY_TOKENS,
                                    json_mode=True)
            except LLMUnavailable as exc:
                if not trace:
                    raise              # nothing done yet: rules take over
                return self._degrade(question, ctx, trace, results,
                                     failure=exc)
            steps += 1
            decision = self._parse(text)
            if decision is None:
                unparseable += 1
                if unparseable >= _UNPARSEABLE_LIMIT:
                    log.info("agentic loop: two unparseable replies")
                    break
                messages.append({"role": "assistant",
                                  "text": (text or "")[:400]})
                messages.append({"role": "user", "text": _nudge_json()})
                continue
            unparseable = 0
            # the seam that matters: a decision that arrived AFTER a
            # preemption must not act — the gateway call was already in
            # flight when the cancel fired, and answering (or running a
            # tool) now would let a superseded turn speak over its
            # successor
            if cancel.is_set():
                raise InterruptedError()
            if "answer" in decision:
                return self._answer_event(decision["answer"], trace,
                                           citations)
            # -- act: one call, or a batch of independent ones -------- #
            # The loop's dependency management: calls that don't depend
            # on each other fire in ONE decision and run CONCURRENTLY
            # (each becomes its own observation, in declared order); a
            # call that needs another's result is sequenced the only
            # honest way — issued after the observation it reads.
            batch = decision.get("calls")
            if isinstance(batch, list) and batch and \
                    all(isinstance(c, dict) for c in batch) and \
                    "tool" not in decision:
                thought = str(decision.get("thought") or "").strip() \
                    or "running the independent calls together"
                if ctx.emit:
                    ctx.emit({"type": "agent_progress", "step": steps,
                              "text": thought[:200]})
                observation = self._batch_act(
                    ctx, batch, trace, results, citations, cancel)
                echo = {"thought": thought, "calls": [
                    {"tool": str(c.get("tool") or ""),
                     "args": c.get("args") if isinstance(
                         c.get("args"), dict) else {}}
                    for c in batch[:_MAX_BATCH_CALLS]]}
            else:
                tool = str(decision.get("tool") or "").strip()
                raw_args = decision.get("args")
                args = raw_args if isinstance(raw_args, dict) else {}
                thought = str(decision.get("thought") or "").strip() \
                    or f"working on it — {tool}"
                if ctx.emit:
                    ctx.emit({"type": "agent_progress", "step": steps,
                              "text": thought[:200]})
                result, failure = self._run_call(
                    ctx, tool, args, len(trace) + 1, trace, cancel)
                if failure:
                    observation = failure
                else:
                    results[tool] = result
                    try:
                        ctx.record(tool, result.render())
                    except InterruptedError:
                        raise
                    observation = self._observation(tool, result,
                                                    citations)
                echo = {"thought": thought, "tool": tool, "args": args}
            # -- context pressure: counsel at 80%, folding at 95% -- #
            # Discipline, graduated: at 80% the working set crossing
            # the budget is ANNOUNCED, once per turn — persist the
            # load-bearing findings (notes survive the window; the
            # store keeps every oversized result behind result_read;
            # a nag loop would burn the very context it warns about).
            # At 95% the warning stops being advice and the CODE acts:
            # the oldest observations fold into store-backed
            # one-liners — the same result_read paging oversized
            # results use — so the window is managed mechanically,
            # never trusted to hold.
            working = _working_set_chars(messages, observation)
            if not context_warned and \
                    working > ctx.budget_chars * _CONTEXT_PRESSURE:
                context_warned = True
                observation = (
                    observation + "\n"
                    + _pressure_line(round(
                        100 * working / ctx.budget_chars))).rstrip()
            if working > ctx.budget_chars * _COMPACT_PRESSURE:
                folded = _fold_for_window(messages, ctx,
                                          len(observation))
                if folded:
                    observation = (
                        observation + "\n" + _folded_notice()).rstrip()
            messages.append({
                "role": "assistant",
                "text": json.dumps(echo, ensure_ascii=False)[:800]})
            messages.append({"role": "user", "text": observation})

        # -- steps spent (budget, unparseable, or the model kept acting):
        #    one forced answer, else the extractive composer -------- #
        if cancel.is_set():
            raise InterruptedError("turn interrupted")
        messages.append({"role": "user", "text": _nudge_final()})
        death: LLMUnavailable | None = None
        try:
            text = gateway.chat(messages, system=system,
                                max_tokens=_MAX_GATEWAY_TOKENS,
                                json_mode=True)
            decision = self._parse(text)
            if decision is not None and \
                    str(decision.get("answer") or "").strip():
                return self._answer_event(decision["answer"], trace,
                                          citations)
        except LLMUnavailable as exc:
            death = exc             # a service death, not a step spent
        return self._degrade(question, ctx, trace, results, failure=death)

    # ------------------------------------------------------------------ #
    # acts: one call, or a batch of independent ones                       #
    # ------------------------------------------------------------------ #

    def _run_call(self, ctx, tool: str, args: dict, seq: int, trace: list,
                  cancel) -> tuple[object, str]:
        """One act's validate-refuse-execute path, shared by the lone
        call and every call of a batch. Returns ``(result, failure)``
        with exactly one set: a validation error or an unsafe-command
        refusal is a CONTAINED failure (an observation the loop adapts
        to — never a crash, and never a batch-killer: the other calls
        still run); a clean run returns the ``Agent._call`` result
        (live events + trace + elapsed). Raises ``InterruptedError``
        when the turn was stopped."""
        validated, err = self.agent.registry.validate(tool, args)
        if err:
            log.info("agentic step dropped: %s (%s)", tool, err)
            return None, (f"OBSERVATION — {tool} FAILED: {err}. "
                          f"{_param_repair_hint(self.agent.registry, tool)}")
        if tool == "bash" and _is_unsafe(str(validated.get("command")
                                             or "")):
            # the same denylist the deterministic planner applies —
            # the loop must never be the way around it. The sentence
            # is prompts.yaml's (agentic_bash_refusal); the envelope
            # is the loop's, like every observation's
            log.info("agentic step refused (unsafe command)")
            return None, ("OBSERVATION — bash REFUSED: "
                          + _bash_refusal())
        if cancel.is_set():
            raise InterruptedError("turn interrupted")
        return self.agent._call(ctx, seq, tool, validated, trace), ""

    def _batch_act(self, ctx, batch: list, trace: list, results: dict,
                   citations: list, cancel) -> str:
        """The batch act: the decision's INDEPENDENT calls, run
        concurrently — dependency management as execution structure.
        Each call is validated (or refused) on its own, so one bad
        call is a contained observation, never a batch-killer. Seqs are
        assigned in DECLARED order and the trace is re-sorted by seq
        after the join (workers append in completion order — the live
        events stay honest, the shipped trace stays deterministic);
        observations, citations and result bookkeeping assemble in
        declared order too, so [n] numbering is stable. A worker that
        raised (a Stop cutting a tool) re-raises after the join."""
        specs = [(str(call.get("tool") or "").strip(),
                  call.get("args") if isinstance(call.get("args"), dict)
                  else {}) for call in batch[:_MAX_BATCH_CALLS]]
        note = (f"\n(batch capped at {_MAX_BATCH_CALLS} calls — issue "
                f"the rest after reading these observations)"
                if len(batch) > _MAX_BATCH_CALLS else "")
        runs: list = [None] * len(specs)
        raised: list = [None] * len(specs)
        trace_base = len(trace)

        def worker(i: int, tool: str, args: dict, seq: int) -> None:
            try:
                runs[i] = self._run_call(ctx, tool, args, seq,
                                        trace, cancel)
            except BaseException as exc:   # re-raised in the loop thread
                raised[i] = exc

        threads = [threading.Thread(
            target=worker, args=(i, tool, args, len(trace) + 1 + i),
            name=f"lava-batch-{i}")
            for i, (tool, args) in enumerate(specs)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        trace[trace_base:] = sorted(trace[trace_base:],
                                     key=lambda step: step["seq"])
        blocks: list[str] = []
        for i, (tool, _args) in enumerate(specs):
            if raised[i] is not None:
                raise raised[i]              # the interrupt, surfaced
            result, failure = runs[i]
            if failure:
                blocks.append(failure)       # contained, observed, moved on
                continue
            results[tool] = result
            try:
                ctx.record(tool, result.render())
            except InterruptedError:
                raise
            blocks.append(self._observation(tool, result, citations))
        return ("\n".join(blocks)[:_MAX_BATCH_OBS_CHARS] + note).strip()

    # ------------------------------------------------------------------ #
    # the prompt                                                          #
    # ------------------------------------------------------------------ #

    def _system_prompt(self, ctx, question: str = "") -> str:
        """The persona + protocol prompt, plus THIS agent's tool
        catalog and this chat's sources — everything the loop needs to
        choose a tool by intent rather than by name.

        The persona's one runtime fact rides along too, but only when
        THIS ask is about lava itself (``about.identity_ask`` — "who
        created you"): who made lava, read from the package's own
        metadata (``lava.about`` — pyproject.toml is the single source
        of truth), never a hardcoded name, and no metadata means no
        line, not a guess. On every other turn the fact stays OUT of
        the model's context — an always-on name gets volunteered at
        every hello ("Hi, I'm lava, created by …" to someone who only
        said hi), so the name is not there to volunteer: asked, it is
        stated; greeted, it is not.

        The clock rides EVERY turn, unasked (``_clock_line``) — unlike
        the identity fact, "now" is load-bearing for every recency
        judgement and the ask that needs it does not always say so (a
        bare "is this still the price?" carries no marker): the
        persona's other runtime fact, the one the recency discipline
        could not work without. Read fresh per call, not boot time — a
        long-running server must not carry yesterday's clock.
        """
        catalog = []
        for schema in self.agent.registry.schemas():
            params = ", ".join(_param_line(p) for p in schema["params"]) \
                or "no parameters"
            catalog.append(f"- {schema['name']}({params}): "
                           f"{schema['description']}")
        corpus = getattr(ctx, "corpus", None)
        sources = corpus.sources(ctx.chat_id) if corpus else []
        if sources:
            names = ", ".join(s["file"] for s in sources[:20])
            source_line = (
                f"{names} — retrieve across them with local_search(query); "
                f"to read, search or send ONE of them, pass its exact name "
                f"as the path (e.g. path \"{sources[0]['file']}\"). Never "
                f"invent a path: a name from this list, or local_search")
        else:
            source_line = "none indexed yet"
        made_by = author() if identity_ask(question) else ""
        identity_line = (f"\n\nYou were created by {made_by} — that is "
                         f"the fact to state when asked who made or "
                         f"created you.") if made_by else ""
        return (f"{self.system_prompt}\n\n"
                f"Tool catalog:\n" + "\n".join(catalog) +
                f"\n\nThis chat's indexed sources: {source_line}."
                + identity_line
                + "\n\n" + _clock_line())

    def _open_messages(self, question: str, ctx) -> list[dict]:
        """The conversation before this ask — the part that makes
        follow-ups and references resolve — then this turn's request.

        Graduated, not raw: the last ``_HISTORY_VERBATIM`` turns ride
        verbatim (a follow-up resolves from them), the older ones as
        digests — the QUESTION always whole (a reference resolves
        from the ask; folding a question breaks the very thing
        history is for), the ANSWER folded to a digest with its marker
        said. Twelve turns of whole answers is a window spent before
        the work starts; twelve digests plus four whole turns is a
        window that still remembers everything that was ASKED and the
        gist of everything that was answered."""
        messages: list[dict] = []
        history = self.agent.history
        if history is not None:
            turns = [turn for turn in history.recent(ctx.chat_id, 12)
                     if str(turn.get("text") or "").strip()]
            digest_from = max(0, len(turns) - _HISTORY_VERBATIM)
            for i, turn in enumerate(turns):
                role = "assistant" if turn.get("role") == "assistant" \
                    else "user"
                text = str(turn.get("text") or "").strip()
                if i < digest_from and role == "assistant" and \
                        len(text) > _HISTORY_DIGEST_CHARS:
                    text = (text[:_HISTORY_DIGEST_CHARS].rstrip()
                            + " …[folded for the window]")
                if text:
                    messages.append({"role": role, "text": text})
        messages.append({"role": "user",
                         "text": f"NEW REQUEST: {question.strip()}"})
        return messages

    # ------------------------------------------------------------------ #
    # observations + citations                                            #
    # ------------------------------------------------------------------ #

    def _observation(self, tool: str, result, citations: list) -> str:
        """A tool result becomes the loop's next observation: the
        rendered digest (capped — the store holds the rest behind a
        result_read pointer), plus a numbered source list when the
        result carries citable sources. The [n] markers the model
        writes in its answer point at THIS list, which is exactly what
        the answer event ships as its citations."""
        body = result.render(limit=_MAX_OBS_CHARS)
        head = "ok" if result.ok else "FAILED"
        lines = [f"OBSERVATION — {tool} {head}: {body}"]
        fresh = _new_citations(tool, result, citations)
        if fresh:
            start = len(citations)
            marks = ", ".join(f"[{start + i + 1}] {c}"
                              for i, c in enumerate(fresh))
            citations.extend(fresh)
            lines.append(f"sources: {marks}")
        return "\n".join(lines)[:_MAX_OBS_CHARS + 400]

    # ------------------------------------------------------------------ #
    # outcomes                                                            #
    # ------------------------------------------------------------------ #

    def _answer_event(self, text, trace: list, citations: list) -> dict:
        """The loop's terminal event: the LLM-composed answer, with the
        trace (the UI renders it under the bubble) and the citations
        the observations numbered."""
        answer = str(text or "").strip()
        if not answer:
            answer = "I couldn't put that into words — ask again and " \
                     "I'll take another run at it."
        citations = citations[:8]
        # the post-generation citation check, both halves: a [n] marker
        # that resolves to nothing is a hallucinated citation (stripped),
        # and a source no marker points at is not a reference (dropped,
        # survivors renumbered) — the row below the bubble is a
        # reference list, not a reading list of what the tools saw.
        # (The extractive offline composer needs neither check — its
        # every sentence is a sentence from a retrieved hit, by
        # construction.)
        answer, dropped = _validate_citations(answer, citations)
        if dropped:
            log.info("citation post-check: dropped %d unresolvable "
                     "marker(s)", dropped)
        answer, citations, unused = keep_cited(answer, citations)
        if unused:
            log.info("citation post-check: dropped %d source(s) nothing "
                     "cites", unused)
        return {"type": "answer", "text": answer, "outcome": "ANSWERED",
                "verdict": None, "citations": citations,
                "tools": trace}

    def _degrade(self, question: str, ctx, trace: list, results: dict,
                 failure: LLMUnavailable | None = None) -> dict:
        """The gateway died mid-loop (or the loop spent its steps):
        answer from the trace that DID run, with the never-invents
        extractive composer. Re-running the deterministic planner here
        would repeat the tools for nothing.

        A SERVICE death that leaves only a gap answer gets the honest
        service error instead (``lava.agent._llm_down_answer``): the
        miss is not evidence the corpus lacks the answer when the
        smart path is what died. A step-budget death keeps the gap
        answer — the models answered, the steps ran out."""
        if not trace:
            raise LLMUnavailable("the agentic loop produced nothing usable")
        from lava.agent import (_is_corpus_gap, _llm_down_answer,
                                _web_down_answer, compose_answer)
        answer = compose_answer(question, ctx, trace, self.agent, results)
        answer.setdefault("citations", [])
        if failure is not None and _is_corpus_gap(answer):
            answer = _llm_down_answer(answer, failure)
        elif failure is not None and \
                answer.get("outcome") == "WEB_ANSWERED" and \
                not any(t.get("name") == "fetch_content" for t in trace):
            # a web turn the service died on BEFORE any page was read:
            # the composer's concession would claim the leads were
            # unfetchable — a lie (nothing was attempted). Name the
            # service failure instead; ERROR keeps it out of the replay
            answer = _web_down_answer(answer, failure, results)
        return answer

    # ------------------------------------------------------------------ #
    # the decision protocol                                               #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse(text: str):
        """One reply -> a decision dict ({"answer": …}, {"thought": …,
        "tool": …, "args": …}, or {"thought": …, "calls": […]} — the
        batch act for calls that do not depend on each other), or None
        when the reply is not one JSON object. Handles fenced replies
        and stray prose around the object; anything that is not a
        usable decision is None so the loop can nudge — never a guess
        at what the model 'meant'."""
        if not text:
            return None
        cleaned = re.sub(r"```(?:json)?|```", "", text)
        start = cleaned.find("{")
        if start < 0:
            return None
        try:
            value, _end = json.JSONDecoder().raw_decode(
                cleaned[start:])
        except ValueError:
            return None
        if not isinstance(value, dict):
            return None
        if isinstance(value.get("answer"), str) and value["answer"].strip():
            return {"answer": value["answer"].strip()}
        calls = value.get("calls")
        if isinstance(calls, list) and calls and \
                all(isinstance(c, dict) for c in calls) and \
                not (isinstance(value.get("tool"), str) and
                     value["tool"].strip()):
            # the batch act: every call {tool, args}, one decision
            return {"calls": calls,
                    "thought": value.get("thought") if isinstance(
                        value.get("thought"), str) else ""}
        tool = value.get("tool")
        if isinstance(tool, str) and tool.strip():
            args = value.get("args")
            return {"tool": tool.strip(),
                    "args": args if isinstance(args, dict) else {},
                    "thought": value.get("thought") if isinstance(
                        value.get("thought"), str) else ""}
        return None


def _param_line(p: dict) -> str:
    """One catalog parameter, compact: required params bare, optional
    with their default, never-required-without-default with a '?'."""
    name = p.get("name", "?")
    if p.get("required"):
        return name
    default = p.get("default")
    if default is None:
        return f"{name}?"
    return f"{name}={default!r}"


def _param_repair_hint(registry, name: str) -> str:
    """What a dropped call needs to be REISSUED correctly: the tool's
    own parameters, read from the registry at runtime — exact names,
    which are required, what each is for. 'Check the catalog' made the
    model guess parameter names a second time, and the same drop came
    back a wasted step later; the schema in the observation repairs the
    call in one. Nothing is copied here: this line and the catalog line
    are both built from the tool's one schema, so they cannot drift
    apart."""
    schema = registry.schema(name)
    if schema is None:
        return (f"'{name}' is not one of the tools; the tools are: "
                f"{', '.join(registry.names())}.")
    parts = []
    for p in schema["params"]:
        bit = (f"{p['name']} ({'required' if p['required'] else 'optional'},"
               f" {p['type']})")
        if p.get("help"):
            bit += f" — {p['help']}"
        parts.append(bit)
    return (f"{name}'s parameters: {'; '.join(parts)}. Reissue the call "
            f"with exactly those parameter names.")


def _validate_citations(text: str, citations: list) -> tuple[str, int]:
    """The post-generation citation check: every ``[n]`` marker in the
    answer must resolve into ``citations`` — the numbered source list
    built ONLY from sources the tools actually returned. Markers that
    resolve to nothing are hallucinated citations; they are stripped
    before the answer ships. Returns (clean_text, dropped_count).

    What this deliberately does NOT do: detect an uncited factual
    CLAIM (that needs a judge model this $0 assistant will not call).
    The extractive offline composer needs neither check — its every
    sentence is a sentence from a retrieved hit, by construction."""
    if not _CITE_RE.search(text):
        return text, 0
    limit = len(citations)
    dropped = 0

    def repl(match: re.Match) -> str:
        nonlocal dropped
        n = int(match.group(1))
        if 1 <= n <= limit:
            return match.group(0)
        dropped += 1
        return ""                     # the marker (and its lead space) go

    return _CITE_RE.sub(repl, text), dropped


def _new_citations(tool: str, result, citations: list) -> list[str]:
    """The citable sources a tool result carries, in first-seen order:
    search results and fetched pages are urls, retrieval hits carry
    their own citation strings, GitHub answers carry the repo page —
    and a file the loop READ cites by name (a read that never went
    through local_search is still a local document that contributed,
    and Gate 5's rule is local files by name — without this, its [n]
    markers resolve to nothing and get stripped as hallucinated).
    Capped — a citation list nobody reads is context burned for
    nothing."""
    existing = set(citations)
    fresh: list[str] = []
    data = result.data if isinstance(result.data, dict) else {}

    def add(value) -> None:
        if value and value not in existing and len(fresh) < 4:
            existing.add(value)
            fresh.append(str(value))

    if tool == "search":
        for hit in (data.get("results") or [])[:3]:
            add(hit.get("url"))
    elif tool == "fetch_content":
        add(data.get("url"))
    elif tool == "local_search":
        for hit in (data.get("hits") or [])[:3]:
            add(hit.get("citation"))
    elif tool in ("read_file", "search_document"):
        # a directory listing is not a source; a read file is. The bare
        # name skips when an earlier citation already covers the file
        # (a retrieval hit's "policy.pdf p. 2" says it better)
        if not data.get("directory"):
            name = Path(str(data.get("path") or "")).name
            if name and not any(str(c).startswith(name) for c in existing):
                add(name)
    else:
        add(data.get("html_url") or data.get("url"))
    return fresh
