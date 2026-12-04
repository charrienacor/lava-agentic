"""Web answers and their dates — the recency discipline, tested where
it actually lives:

* rule 1 — the PLAN picks the engine by whether the fact moves
  ("web" results are undated, "news" results are dated);
* rule 2 — ``_page_date`` reads the publication date on the PAGE
  itself (JSON-LD, meta tags, <time>) and the composer leads with it,
  the search listing's date being only the fallback;
* rule 3 — ``_best_search_url`` fetches the primary source (the
  issuing body's own docs/release/filing url), not the first link;
* rule 4 — undated answers are marked undated, never dressed up as
  current, and a page-vs-listing date disagreement is said, not hidden;
* rule 5 — a dated figure's AGE is computed against the host clock
  (``lava.utils.age_words`` / ``age_days`` on the hits), stated in
  the lead, and ENFORCED for a fact that moves: evidence past
  ``search.stale_after_days`` is labeled stale and capped at PARTIAL.

No network: every fixture is html the parsers eat, and the composer
tests fabricate the ToolResults the turn would really have. Composer
fixtures are dated RELATIVE TO TODAY (``_days_ago``) — the composer
now checks ages against the clock, so a hardcoded date would age into
the stale band and flip verdicts on some future run.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
import time
import unittest
import unittest.mock
from datetime import date, timedelta
from pathlib import Path

from lava.agent import (SEARCH_TOP, SEARCH_TOP_2, _best_search_url,
                        _fetch_candidates, _unreadable_page_answer,
                        _web_answer, compose_answer, plan_tools)
from lava.config import config_dir
from lava.tools.registry import ToolContext, ToolResult
from lava.tools.web import (_news_window_days, _page_date, _parse_date,
                            _prioritize_recent, _run_search)
from lava.utils import age_words

PAGE = ("Python 3.13.1 is the latest stable release of the Python "
        "language. The Python Software Foundation published this "
        "release on schedule, following the usual release cadence.")

PAGE_AGREEING = ("Python 3.13.1 is the newest release, announced "
                 "2026-11-30 by the Python Software Foundation.")


def _days_ago(n: int) -> str:
    """An ISO date n days before today. The composer checks ages
    against the host clock now, so a hardcoded fixture date is a time
    bomb: it ages into the stale band (past search.stale_after_days)
    and flips verdicts on some future run. Dated relative to TODAY,
    a fixture never ages — the suite stays as current as the answers
    it tests."""
    return (date.today() - timedelta(days=n)).isoformat()


def search_result(hits: list[dict]) -> ToolResult:
    return ToolResult("search", True,
                      {"engine": "news", "results": hits},
                      f"{len(hits)} result(s)")


class PageDateTest(unittest.TestCase):
    """Rule 2: the page's OWN publication date — structured signals,
    most explicit first; a date that doesn't parse is no date."""

    def test_json_ld_wins(self):
        raw = ('<script type="application/ld+json">'
               '{"@type":"NewsArticle",'
               '"datePublished":"2026-11-30T09:00:00Z"}</script>'
               '<meta property="article:published_time" '
               'content="2026-10-01T00:00:00Z">')
        self.assertEqual(_page_date(raw), "2026-11-30")

    def test_json_ld_graph_nesting(self):
        raw = ('<script type="application/ld+json">'
               '{"@graph":[{"@type":"Article",'
               '"datePublished":"2026-09-08"}]}</script>')
        self.assertEqual(_page_date(raw), "2026-09-08")

    def test_meta_in_either_attribute_order(self):
        self.assertEqual(_page_date(
            '<meta property="article:published_time" '
            'content="2026-11-30T12:00:00Z">'), "2026-11-30")
        self.assertEqual(_page_date(
            '<meta content="2026-05-05" name="date">'), "2026-05-05")

    def test_time_datetime(self):
        self.assertEqual(_page_date(
            'published <time datetime="2026-03-02">March 2</time>'),
            "2026-03-02")

    def test_unparseable_is_no_date(self):
        self.assertEqual(_page_date(
            '<meta property="article:published_time" '
            'content="whenever">'), "")

    def test_nothing_on_the_page(self):
        self.assertEqual(_page_date("<html><body>hi</body></html>"), "")

    def test_parse_date_shapes(self):
        self.assertIsNotNone(_parse_date("2026-11-30T09:00:00Z"))
        self.assertIsNotNone(_parse_date("Mon, 30 Nov 2026 09:00:00 GMT"))
        self.assertIsNone(_parse_date("soon, maybe"))


class BestSearchUrlTest(unittest.TestCase):
    """Rule 3: the issuing body's own page is the one fetched — a blog
    summarizing it is not, and the tool's ranking breaks ties."""

    def test_primary_source_beats_the_aggregator_ranked_first(self):
        hits = [
            {"url": "https://blog.example.com/python-3-13-1-is-out",
             "published": "2026-11-30"},
            {"url": "https://news.example.com/story/python",
             "published": "2026-11-29"},
            {"url": "https://docs.python.org/release/3.13.1/",
             "published": "2026-11-30"},
        ]
        self.assertEqual(_best_search_url(search_result(hits)),
                         "https://docs.python.org/release/3.13.1/")

    def test_dated_beats_undated(self):
        hits = [
            {"url": "https://first.example.com/gold", "published": ""},
            {"url": "https://second.example.com/gold",
             "published": "2026-11-30"},
        ]
        self.assertEqual(_best_search_url(search_result(hits)),
                         "https://second.example.com/gold")

    def test_first_wins_when_nothing_distinguishes(self):
        hits = [{"url": "https://a.example.com/1", "published": ""},
                {"url": "https://b.example.com/2", "published": ""}]
        self.assertEqual(_best_search_url(search_result(hits)),
                         "https://a.example.com/1")

    def test_nothing_usable(self):
        self.assertIsNone(_best_search_url(None))
        self.assertIsNone(_best_search_url(ToolResult(
            "search", False, {"error": "offline"}, "offline")))
        self.assertIsNone(_best_search_url(search_result(
            [{"url": "ftp://nope", "published": ""}])))

    def test_results_stay_newest_first_undated_last(self):
        hits = [{"url": "https://u/2", "published": ""},
                {"url": "https://u/1", "published": "2026-10-01"},
                {"url": "https://u/3", "published": "2026-12-01"}]
        ordered = [h["url"] for h in _prioritize_recent(hits)]
        self.assertEqual(ordered, ["https://u/3", "https://u/1",
                                   "https://u/2"])

    def test_dated_results_carry_their_computed_age(self):
        # rule 5: the age ships as DATA — attached where the date was
        # parsed, computed against the clock, never left for the model
        # (or the reader) to derive from the year string
        hits = [{"url": "https://u/1", "published": _days_ago(3)},
                {"url": "https://u/2", "published": ""}]
        out = _prioritize_recent(hits)
        self.assertEqual(out[0]["published"], _days_ago(3))
        # the fixture is a DATE (midnight) but the age runs on the wall
        # clock: a run just after midnight legitimately reads ~2.5
        self.assertTrue(2.4 < out[0]["age_days"] < 4.1,
                        msg=out[0]["age_days"])      # 3 days and change
        self.assertNotIn("age_days", out[1])        # undated: no age
        self.assertNotIn("published_ts", out[1])   # pretended
        # and the dated hit ships no raw epoch either: published +
        # age_days say everything, an epoch float is render noise the
        # model would have to arithmetic on (the one thing rule 5
        # forbids) — the ts stays in Python, where it belongs
        self.assertNotIn("published_ts", out[0])


class WebAnswerDateTest(unittest.TestCase):
    """Rules 2 + 4 in the composer: the page's own date leads, the
    listing's is the fallback, undated is said to be undated, and a
    disagreement is named — never averaged or hidden. Rule 5 rides
    every dated lead: the computed age in words, from the clock — so
    the fixtures are dated relative to TODAY, never hardcoded (the
    composer checks ages against the clock now, and a hardcoded date
    would age into the stale band and flip verdicts some future run)."""

    BASE = {"tools": []}
    QUESTION = "what is the latest stable python version"
    URL = "https://docs.python.org/release/3.13.1/"
    AGE = re.compile(r"\(\d+ (?:hours?|days?|months?) old\): ")

    def _answer(self, page_published: str, listed: str) -> str:
        fetch = ToolResult("fetch_content", True, {
            "url": self.URL, "kind": "html", "text": PAGE,
            "published": page_published,
        }, "docs.python.org: html")
        return _web_answer(self.QUESTION, fetch, {
            "search": search_result(
                [{"url": self.URL, "published": listed},
                 {"url": "https://blog.example.com/x",
                  "published": ""}]),
        }, self.BASE)["text"]

    def test_the_pages_own_date_leads(self):
        d, listed = _days_ago(2), _days_ago(4)
        text = self._answer(d, listed)
        self.assertTrue(text.startswith(f"Reported {d} ("), msg=text)
        self.assertRegex(text, self.AGE)          # the computed age
        self.assertIn("Python 3.13.1", text)          # the fact first
        self.assertIn(f"the page itself shows {d}", text)
        self.assertIn(f"the search listing said {listed}", text)

    def test_listing_date_is_the_fallback(self):
        d = _days_ago(5)
        text = self._answer("", d)
        self.assertTrue(text.startswith(f"Reported {d} ("), msg=text)
        self.assertRegex(text, self.AGE)
        self.assertNotIn("listing said", text)

    def test_undated_is_marked_undated_never_current(self):
        text = self._answer("", "")
        self.assertTrue(text.startswith("Undated — "), msg=text)
        self.assertIn("not verified current", text)
        self.assertNotIn(" old", text)            # no date: no age

    def test_no_conflict_note_when_the_dates_agree(self):
        d = _days_ago(2)
        text = self._answer(d, d)
        self.assertTrue(text.startswith(f"Reported {d} ("), msg=text)
        self.assertRegex(text, self.AGE)
        self.assertNotIn("listing said", text)


class ComputedAgeTest(unittest.TestCase):
    """Rule 5, the engineering half: the age is CLOCK ARITHMETIC,
    computed from the parsed ts and stated in the lead — and ENFORCED
    for a fact that moves: evidence past the window
    (search.stale_after_days, the shipped week) is labeled stale and
    its verdict caps at PARTIAL however well it corroborates. A
    stable fact may rest on an old page with no label — a definition
    does not expire."""

    BASE = {"tools": []}
    URL = "https://docs.python.org/release/3.13.1/"
    SECOND = "https://blog.example.com/python-3-13-1-is-out"
    QUESTION_MOVES = "what is the latest stable python version"
    QUESTION_STABLE = ("what does the python software foundation say "
                       "about the release cadence")

    def _fetch(self, url, published, page_text):
        return ToolResult("fetch_content", True, {
            "url": url, "kind": "html", "text": page_text,
            "published": published}, "ok")

    def _one_page_answer(self, question: str, days: int) -> dict:
        d = _days_ago(days)
        fetch = self._fetch(self.URL, d, PAGE)
        return _web_answer(question, fetch, {
            "search": search_result(
                [{"url": self.URL, "published": d},
                 {"url": "https://blog.example.com/x", "published": ""}])},
            self.BASE)

    def _two_page_answer(self, question: str, primary_days: int,
                          second_days: int) -> dict:
        p, s = _days_ago(primary_days), _days_ago(second_days)
        primary = self._fetch(self.URL, p, PAGE)
        second = self._fetch(self.SECOND, s, PAGE_AGREEING)
        return _web_answer(question, second, {
            "search": search_result(
                [{"url": self.URL, "published": p},
                 {"url": self.SECOND, "published": s}]),
            "fetch_content#1": primary,
            "fetch_content#2": second}, self.BASE)

    def test_the_lead_states_the_computed_age(self):
        d = _days_ago(2)
        answer = self._one_page_answer(self.QUESTION_MOVES, 2)
        # the lead: date, then the age measured against the clock —
        # the same words age_words computes from the same date
        self.assertTrue(answer["text"].startswith(
            f"Reported {d} ({age_words(_parse_date(d))}): "),
            msg=answer["text"])
        self.assertNotIn("stale", answer["text"])   # inside the week

    def test_stale_evidence_for_a_moving_fact_is_labeled_and_capped(self):
        answer = self._two_page_answer(self.QUESTION_MOVES, 40, 39)
        # both sources corroborate — and the verdict still caps:
        # SUPPORTED never blesses stale evidence for a fact that moves
        self.assertIn("[2]", answer["text"])
        self.assertEqual(len(answer["citations"]), 2)
        self.assertIn("stale —", answer["text"])
        self.assertIn("for a fact that moves", answer["text"])
        expected = age_words(_parse_date(_days_ago(40)))
        self.assertIn(f"stale — {expected}", answer["text"])
        self.assertEqual(answer["verdict"], "PARTIAL")

    def test_old_evidence_for_a_stable_fact_carries_no_stale_label(self):
        answer = self._one_page_answer(self.QUESTION_STABLE, 300)
        self.assertNotIn("stale", answer["text"])
        self.assertIn("months old", answer["text"])  # the age still said


class AgeWordsTest(unittest.TestCase):
    """Rule 5's arithmetic, unit-tested at its one home (lava.utils):
    hours under two days, days under three months, months under two
    years, years beyond — pluralized; no date is no age; a future
    stamp clamps to just-now, never a negative age."""

    def test_the_buckets_and_their_units(self):
        now = time.time()
        self.assertEqual(age_words(now - 3600), "1 hour old")
        self.assertEqual(age_words(now - 26 * 3600), "26 hours old")
        self.assertEqual(age_words(now - 3 * 86400), "3 days old")
        self.assertEqual(age_words(now - 100 * 86400), "3 months old")
        self.assertEqual(age_words(now - 400 * 86400), "13 months old")
        self.assertEqual(age_words(now - 3 * 365 * 86400), "3 years old")
        self.assertEqual(age_words(None), "")

    def test_a_future_stamp_reads_just_now_never_negative(self):
        self.assertEqual(age_words(time.time() + 86400), "1 hour old")


class NewsWindowTest(unittest.TestCase):
    """One recency window, BOTH providers: the RSS fallback takes its
    day count from the same resolution the Tavily path uses — an
    explicit time_range wins, the legacy days maps onto the
    vocabulary, and no signal at all is the week. Before this the
    fallback's days defaulted to 0 — no filter at all: one engine
    dated, the other anything-goes, exactly the asymmetry the
    recency discipline forbids."""

    def test_no_signal_at_all_is_the_week(self):
        self.assertEqual(_news_window_days({}), 7)

    def test_explicit_ranges_map_to_days(self):
        self.assertEqual(_news_window_days({"time_range": "day"}), 1)
        self.assertEqual(_news_window_days({"time_range": "week"}), 7)
        self.assertEqual(_news_window_days({"time_range": "month"}), 31)

    def test_legacy_days_maps_and_time_range_wins(self):
        self.assertEqual(_news_window_days({"days": 1}), 1)
        self.assertEqual(_news_window_days({"days": 30}), 31)
        self.assertEqual(_news_window_days({"time_range": "day",
                                            "days": 30}), 1)

    def test_an_unknown_word_is_the_week_never_a_crash(self):
        self.assertEqual(_news_window_days({"time_range": "quarter"}), 7)


class UnreadablePageTest(unittest.TestCase):
    """Gate 4's web concession: the search found leads, but the page
    never got read — the fetch failed (paywall, dead link) or nothing
    among the results was a fetchable page. The claim is labeled
    UNVERIFIED — a defined, honest output — never composed from
    snippets, and the lead it could not read is offered, not dropped."""

    QUESTION = "what is the current price of gold"
    BASE = {"tools": []}

    def _answer(self, fetch: ToolResult | None) -> dict:
        search = ToolResult("search", True,
                            {"engine": "web", "results": [
                                {"title": "Gold prices today",
                                 "url": "https://x.example.com/gold",
                                 "snippet": "gold is shiny, spot $2600 today",
                                 "published": ""}]},
                            "1 result(s)")
        trace = [{"seq": 1, "name": "search", "status": "done",
                  "summary": "ok"}]
        results = {"search": search}
        if fetch is not None:
            trace.append({"seq": 2, "name": "fetch_content",
                          "status": "error", "summary": fetch.summary})
            results["fetch_content"] = fetch
        return compose_answer(self.QUESTION, ToolContext(workspace=Path(".")),
                               trace, None, results)

    def test_a_failed_fetch_is_said_and_labeled_unverified(self):
        fetch = ToolResult("fetch_content", False,
                           {"error": "HTTP 403 Forbidden"}, "HTTP 403")
        answer = self._answer(fetch)
        # the sentinel: nothing was read, so nothing is verified
        self.assertIn("Unverified", answer["text"])
        self.assertIn("couldn't read the page", answer["text"])
        self.assertIn("HTTP 403", answer["text"])
        # the lead is named and offered, never silently dropped
        self.assertIn("Gold prices today", answer["text"])
        self.assertTrue(answer["text"].endswith("?"))
        self.assertEqual(answer["verdict"], "UNSUPPORTED")
        self.assertEqual(answer["outcome"], "WEB_ANSWERED")
        self.assertEqual(answer["citations"], [])

    def test_nothing_fetchable_among_the_results(self):
        answer = self._answer(None)          # the fetch never ran
        self.assertIn("nothing got read", answer["text"])
        self.assertEqual(answer["verdict"], "UNSUPPORTED")

    def test_snippets_are_never_composed_into_the_answer(self):
        fetch = ToolResult("fetch_content", False,
                           {"error": "HTTP 403 Forbidden"}, "HTTP 403")
        answer = self._answer(fetch)
        # the snippet's words never leak in as if the page had been read
        self.assertNotIn("shiny", answer["text"])
        self.assertNotIn("$2600", answer["text"])


class WebCrossReferenceTest(unittest.TestCase):
    """Steps 4-5 of the verification workflow, in the offline composer:
    the plan fetched a SECOND page from a different site — corroboration
    quotes the second source's own sentence and cites it, a dated
    disagreement between two READ pages is said (never averaged, never
    hidden; the primary's date leads), one readable page alone is
    labeled single-source, an answer resting on a page that is not the
    issuing body's own is labeled secondary, and a failed primary does
    not bury a readable corroborator."""

    BASE = {"tools": []}
    QUESTION = "what is the latest stable python version"
    PRIMARY = "https://docs.python.org/release/3.13.1/"
    SECOND = "https://blog.example.com/python-3-13-1-is-out"

    def _fetch(self, url: str, published: str, text: str, ok: bool):
        data = ({"url": url, "kind": "html", "text": text,
                 "published": published} if ok else
                {"url": url, "error": "HTTP 403 Forbidden"})
        return ToolResult("fetch_content", ok, data,
                          "ok" if ok else "HTTP 403")

    def _turn(self, *, primary_text=PAGE, second_text=PAGE_AGREEING,
              primary_published=_days_ago(2), second_published=_days_ago(3),
              primary_failed=False, second_failed=False) -> dict:
        primary = self._fetch(self.PRIMARY, primary_published,
                              primary_text, not primary_failed)
        second = self._fetch(self.SECOND, second_published,
                             second_text, not second_failed)
        search = ToolResult("search", True, {
            "engine": "news", "results": [
                {"url": self.PRIMARY, "published": primary_published},
                {"url": self.SECOND, "published": second_published}]},
            "2 result(s)")
        results = {"search": search,
                   "fetch_content": second,          # the last declared child
                   "fetch_content#1": primary,
                   "fetch_content#2": second}
        trace = [{"seq": 1, "name": "search", "status": "done",
                  "summary": "ok"}]
        for i, result in enumerate((primary, second), start=2):
            trace.append({"seq": i, "name": "fetch_content",
                          "status": "done" if result.ok else "error",
                          "summary": result.summary})
        return compose_answer(self.QUESTION, ToolContext(workspace=Path(".")),
                              trace, None, results)

    def test_corroboration_quotes_and_cites_the_second_source(self):
        answer = self._turn()
        self.assertIn("second source — blog.example.com", answer["text"])
        # the corroborator's own sentence, verbatim, is quoted
        self.assertIn("newest release", answer["text"])
        self.assertIn("[2]", answer["text"])
        # both pages ship as references, dated as each page stated
        self.assertEqual(answer["citations"], [
            f"{self.PRIMARY} ({_days_ago(2)})",
            f"{self.SECOND} ({_days_ago(3)})"])
        self.assertEqual(answer["verdict"], "SUPPORTED")
        self.assertNotIn("single-source", answer["text"])

    def test_a_dated_disagreement_between_two_read_pages_is_said(self):
        p, s = _days_ago(2), _days_ago(5)
        answer = self._turn(primary_published=p, second_published=s)
        self.assertIn("disagree on when", answer["text"])
        self.assertIn(f"this page says {p}", answer["text"])
        self.assertIn(f"the second source says {s}", answer["text"])
        self.assertIn("leading with the primary", answer["text"])
        # the primary's date still leads the answer — not the average,
        # not the second's — with its computed age riding the lead
        self.assertTrue(answer["text"].startswith(f"Reported {p} ("),
                        msg=answer["text"])

    def test_one_readable_page_is_labeled_single_source(self):
        answer = self._turn(second_text="")     # the second page went silent
        self.assertIn("single-source", answer["text"])
        self.assertNotIn("second source", answer["text"])
        self.assertEqual(len(answer["citations"]), 1)
        self.assertEqual(answer["verdict"], "PARTIAL")

    def test_a_non_primary_page_is_labeled_secondary(self):
        answer = self._turn()
        self.assertNotIn("secondary source", answer["text"])  # primary page
        answer = self._turn(second_failed=True, primary_failed=True)
        # both failed: the concession, nothing composed from snippets
        self.assertIn("Unverified", answer["text"])

    def test_a_failed_primary_does_not_bury_a_readable_second(self):
        answer = self._turn(primary_failed=True)
        # composed from the corroborator's page, extractively
        self.assertIn("newest release", answer["text"])
        self.assertEqual(answer["citations"],
                         [f"{self.SECOND} ({_days_ago(3)})"])
        # one readable page, and not the issuing body's own: both labels
        self.assertIn("single-source", answer["text"])
        self.assertIn("secondary source", answer["text"])


class ChangingVerdictTest(unittest.TestCase):
    """The CHANGING verdict is decided by the PROPERTY when a live
    gateway rides the turn's context, by the marker vocabulary when it
    does not — and a referee that cannot run changes nothing. The
    verdict is cached per question: the planner's engine pick and the
    composer's staleness label read the SAME decision."""

    MARKERLESS = "what did the committee decide at their meeting"

    @staticmethod
    def _ctx(gateway):
        ctx = ToolContext(workspace=Path("."))
        ctx.gateway = gateway
        return ctx

    def setUp(self):
        from lava import agent
        agent._CHANGING_CACHE.clear()

    def test_gateway_refines_a_markerless_ask(self):
        from lava.agent import _changing_verdict

        class GW:
            available = True
            calls = 0

            def complete(self, prompt, **kw):
                GW.calls += 1
                return "CHANGING"

        ctx = self._ctx(GW())
        self.assertTrue(_changing_verdict(self.MARKERLESS, ctx))
        # the composer reads the SAME verdict from the cache — no
        # second call, no disagreement
        self.assertTrue(_changing_verdict(self.MARKERLESS))
        self.assertEqual(GW.calls, 1)

    def test_gateway_saying_stable_keeps_the_web_engine(self):
        from lava.agent import _changing_verdict

        class GW:
            available = True

            def complete(self, prompt, **kw):
                return "STABLE"

        self.assertFalse(_changing_verdict(self.MARKERLESS,
                                           self._ctx(GW())))

    def test_markers_win_without_asking_the_gateway(self):
        from lava.agent import _changing_verdict

        class GW:
            available = True
            calls = 0

            def complete(self, prompt, **kw):
                GW.calls += 1
                return "STABLE"

        ctx = self._ctx(GW())
        # "latest" is an explicit marker: no referee call is spent
        self.assertTrue(_changing_verdict(
            "what is the latest stable python version", ctx))
        self.assertEqual(GW.calls, 0)

    def test_a_dead_gateway_changes_nothing(self):
        from lava.agent import _changing_verdict
        from lava.llm import LLMUnavailable

        class GW:
            available = True

            def complete(self, prompt, **kw):
                raise LLMUnavailable("chain down")

        self.assertFalse(_changing_verdict(self.MARKERLESS,
                                           self._ctx(GW())))

    def test_no_gateway_means_markers_only(self):
        from lava.agent import _changing_verdict
        self.assertFalse(_changing_verdict(self.MARKERLESS,
                                           ToolContext(workspace=Path("."))))


class PlanEngineTest(unittest.TestCase):
    """Rule 1: the plan picks the engine by whether the fact moves —
    a recency question never runs the undated general search; a stable
    public fact with nothing indexed behind it is a web ask outright
    (the claim-verification fork's public arm), and the plan FETCHES
    TWO pages — the primary source and a second, different-site
    corroborator (the fork runs them concurrently)."""

    def setUp(self):
        self.ctx = ToolContext(workspace=Path("."))

    def _web_plan(self, question: str) -> list:
        plan = plan_tools(question, self.ctx)
        self.assertEqual(plan[0][0], "search")
        self.assertEqual(plan[1][0], "fork")
        self.assertEqual([name for name, _ in plan[1][1]],
                         ["fetch_content", "fetch_content"])
        return plan

    def test_recency_questions_use_the_dated_engine(self):
        plan = self._web_plan("what is the latest stable python version")
        self.assertEqual(plan[0][1]["engine"], "news")

    def test_a_price_is_a_changing_fact_the_dated_engine(self):
        # the guide's table: price is a CHANGING fact — the news
        # engine's date field is the evidence, never the undated web
        plan = self._web_plan("what is the current price of gold")
        self.assertEqual(plan[0][1]["engine"], "news")

    def test_who_holds_what_is_a_changing_fact_even_without_legacy_markers(self):
        plan = self._web_plan("who is the CEO of OpenAI right now")
        self.assertEqual(plan[0][1]["engine"], "news")

    def test_stable_public_facts_use_the_general_engine(self):
        # no corpus, no recency marker, not internal: a public STABLE
        # fact — the undated web engine
        plan = self._web_plan("how does a TLS handshake work")
        self.assertEqual(plan[0][1]["engine"], "web")

    def test_the_forks_placeholders_are_the_two_fetch_candidates(self):
        plan = self._web_plan("how does a TLS handshake work")
        urls = [args["url"] for _name, args in plan[1][1]]
        self.assertEqual(urls, [SEARCH_TOP, SEARCH_TOP_2])


class FetchCandidatesTest(unittest.TestCase):
    """The cross-reference's fetch list: ranked by rule 3 (the issuing
    body's own page first, dated beats undated, the engine's ranking
    breaks ties), deduped by HOST — a second page on the first page's
    own site is not a second source."""

    def test_primary_first_then_a_different_site(self):
        hits = [
            {"url": "https://blog.example.com/python-3-13-1-is-out",
             "published": "2026-11-30"},
            {"url": "https://blog.example.com/again", "published": ""},
            {"url": "https://docs.python.org/release/3.13.1/",
             "published": "2026-11-30"},
        ]
        self.assertEqual(_fetch_candidates(search_result(hits), 2),
                         ["https://docs.python.org/release/3.13.1/",
                          "https://blog.example.com/python-3-13-1-is-out"])

    def test_one_host_only_means_one_candidate(self):
        hits = [{"url": "https://one.example.com/a", "published": ""},
                {"url": "https://one.example.com/b", "published": ""}]
        self.assertEqual(_fetch_candidates(search_result(hits), 2),
                         ["https://one.example.com/a"])

    def test_nothing_usable(self):
        self.assertEqual(_fetch_candidates(None), [])
        self.assertEqual(_fetch_candidates(ToolResult(
            "search", False, {"error": "offline"}, "offline")), [])
        self.assertEqual(_fetch_candidates(search_result(
            [{"url": "ftp://nope", "published": ""}])), [])


# --------------------------------------------------------------------------- #
# the no-hardcode proofs for the composer's OWN words and rule 3's url     #
# vocabulary: prompts.yaml / settings.yaml are DATA — swap the config dir    #
# for one that says different words, and the composer follows the FILE      #
# (same proof as the routing markers, for the answer's sentences)          #
# --------------------------------------------------------------------------- #

@contextlib.contextmanager
def _swapped_config(*, prompts_edits: dict[str, str] | None = None,
                   settings_text: str | None = None):
    """A temp config dir: the real files copied (so every boot-validated
    key stays present), prompts.yaml surgically re-worded and/or
    settings.yaml replaced wholesale, LAVA_CONFIG_DIR pointed at it for
    the block and restored after — the caches key on the path, so the
    swap re-reads the file and the restore reads the real one back."""
    cfg = Path(tempfile.mkdtemp())
    try:
        for name in ("settings.yaml", "prompts.yaml", "markup.yaml"):
            source = config_dir() / name
            if source.is_file():
                shutil.copy(source, cfg / name)
        if prompts_edits:
            path = cfg / "prompts.yaml"
            text = path.read_text(encoding="utf-8")
            for old, new in prompts_edits.items():
                assert old in text, f"prompts.yaml: {old!r} not found"
                text = text.replace(old, new)
            path.write_text(text, encoding="utf-8")
        if settings_text is not None:
            (cfg / "settings.yaml").write_text(settings_text,
                                                encoding="utf-8")
        with unittest.mock.patch.dict(os.environ,
                                      {"LAVA_CONFIG_DIR": str(cfg)}):
            yield cfg
    finally:
        shutil.rmtree(cfg, ignore_errors=True)


class ComposerWordsAreDataTest(unittest.TestCase):
    """The composer's date lead ("Reported …"), the page-vs-listing
    conflict note, the page-mute reply and the unreadable-page
    concessions are prompts.yaml's — swap the file's words and the
    composer follows it, never a sentence baked into the Python."""

    BASE = {"tools": []}
    QUESTION = "what is the latest stable python version"
    URL = "https://docs.python.org/release/3.13.1/"

    def _answer(self, page_published: str, listed: str,
                page_text: str = PAGE) -> str:
        fetch = ToolResult("fetch_content", True, {
            "url": self.URL, "kind": "html", "text": page_text,
            "published": page_published,
        }, "docs.python.org: html")
        return _web_answer(self.QUESTION, fetch, {
            "search": search_result(
                [{"url": self.URL, "published": listed},
                 {"url": "https://blog.example.com/x", "published": ""}]),
        }, self.BASE)["text"]

    def test_the_date_leads_words_follow_the_file(self):
        with _swapped_config(prompts_edits={
                "Reported {date} ({age}): ": "Stated {date} ({age}): ",
                "the page itself shows": "the page shows"}):
            d, listed = _days_ago(2), _days_ago(4)
            text = self._answer(d, listed)
        self.assertTrue(text.startswith(
            f"Stated {d} ({age_words(_parse_date(d))}): "), msg=text)
        self.assertNotIn("Reported", text)          # the code never had it
        self.assertIn(f"(the page shows {d}", text)
        self.assertIn(f"the search listing said {listed}", text)

    def test_the_page_mute_words_follow_the_file(self):
        with _swapped_config(prompts_edits={
                "I fetched {url}": "Fetched {url}"}):
            # a page that never answers: the mute reply, from the file
            d = _days_ago(1)
            text = self._answer(d, d,
                                page_text="nothing about anything else")
        self.assertIn("Fetched " + self.URL, text)
        self.assertNotIn("I fetched", text)

    def test_the_unreadable_concession_words_follow_the_file(self):
        with _swapped_config(prompts_edits={
                "The search found": "Search found"}):
            fetch = ToolResult("fetch_content", False,
                               {"error": "HTTP 403 Forbidden"}, "HTTP 403")
            answer = _unreadable_page_answer(fetch, [
                {"title": "Gold prices today",
                 "url": "https://x.example.com/gold", "published": ""}],
                self.BASE)
        self.assertTrue(answer["text"].startswith("Search found"),
                        msg=answer["text"])
        self.assertNotIn("The search found", answer["text"])
        # the sentinel is the workflow's, not the file's tone: still
        # unverified, still no citation
        self.assertIn("Unverified", answer["text"])
        self.assertEqual(answer["verdict"], "UNSUPPORTED")
        self.assertEqual(answer["citations"], [])


_MINIMAL_SETTINGS = (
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
    "  user_agent: 'LavaProbe/1'\n"
    "  accept_language: 'tl-PH,tl;q=0.9'\n"
    "  ddg_kl: ph-tl\n"
    "  news_hl: tl-PH\n"
    "  news_gl: PH\n"
    "  news_ceid: PH:tl\n"
    "  time_ranges:\n"
    "    - day\n"
    "  stale_after_days: 7\n"
    "triage:\n"
    "  web_markers:\n"
    "    - latest\n"
    "  news_markers:\n"
    "    - latest\n"
    "  primary_url_patterns:\n"
    "    - '{pattern}'\n"
)


class PrimaryUrlVocabularyIsDataTest(unittest.TestCase):
    """Rule 3's primary-source vocabulary is settings.yaml's
    (triage.primary_url_patterns), not a regex baked into the Python:
    swap the config dir for one whose patterns recognize ONLY /official/
    pages, and the fetch list promotes the page the FILE names while
    docs.python.org — primary under the shipped vocabulary — loses the
    primary score and the secondary label attaches to it."""

    def _with_patterns(self, pattern: str):
        # .replace, not .format: the api_url below carries a literal
        # {model} placeholder that format would eat
        return _swapped_config(
            settings_text=_MINIMAL_SETTINGS.replace("{pattern}", pattern))

    def test_the_fetch_list_follows_the_file_not_the_code(self):
        hits = [
            {"url": "https://blog.example.com/python-3-13-1-is-out",
             "published": "2026-11-30"},
            {"url": "https://docs.python.org/release/3.13.1/",
             "published": "2026-11-30"},
            {"url": "https://www.python.org/official/3.13.1/",
             "published": "2026-11-30"},
        ]
        # the shipped vocabulary: docs.python.org is primary
        self.assertEqual(_fetch_candidates(search_result(hits), 2),
                         ["https://docs.python.org/release/3.13.1/",
                          "https://blog.example.com/python-3-13-1-is-out"])
        with self._with_patterns("/official/"):
            # the FILE's vocabulary: only /official/ is primary — the
            # official page outranks the blog, and docs is demoted to a
            # tie with it that the engine's order breaks
            self.assertEqual(_fetch_candidates(search_result(hits), 2),
                             ["https://www.python.org/official/3.13.1/",
                              "https://blog.example.com/"
                              "python-3-13-1-is-out"])
        # and back: the restore reads the shipped file again
        self.assertEqual(_fetch_candidates(search_result(hits), 2),
                         ["https://docs.python.org/release/3.13.1/",
                          "https://blog.example.com/python-3-13-1-is-out"])

    def test_the_secondary_label_follows_the_file_too(self):
        URL = "https://docs.python.org/release/3.13.1/"
        d = _days_ago(1)
        fetch = ToolResult("fetch_content", True, {
            "url": URL, "kind": "html", "text": PAGE,
            "published": d,
        }, "docs.python.org: html")
        results = {"search": search_result(
            [{"url": URL, "published": d},
             {"url": "https://blog.example.com/x", "published": ""}])}
        base = {"tools": []}
        # shipped vocabulary: docs is the issuing body — no label
        self.assertNotIn("secondary source",
                         _web_answer("what is the latest stable python "
                                     "version", fetch, results, base)["text"])
        with self._with_patterns("/official/"):
            text = _web_answer("what is the latest stable python version",
                               fetch, results, base)["text"]
        # the file's vocabulary doesn't cover docs anymore: the answer
        # resting on it says so — secondary is a label, not a secret
        self.assertIn("secondary source", text)


class SearchIdentityIsDataTest(unittest.TestCase):
    """WHO the requests say they are and WHERE the fallback engines
    search from are settings.yaml's (search.user_agent /
    accept_language, and the region keys — ddg_kl, the Google News
    hl/gl/ceid triple), never constants in the Python: swap the config
    dir for one whose identity says a probe agent in the Philippine
    region, and the WIRE carries exactly that — request headers and the
    engines' region parameters both. The proof is the same one the
    marker vocabulary and the url patterns get: swap the file, read what
    left the process."""

    ARGS = {"query": "python release", "engine": "web", "depth": "basic",
            "time_range": None, "days": None, "max_results": 5}

    class _Reply:
        """The smallest response object urlopen's caller needs."""

        def __init__(self, body: bytes):
            self.body = body
            self.headers = {"Content-Type": "text/html"}

        def read(self, _n: int = -1) -> bytes:
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _captured(self, body: bytes, engine: str):
        """One search run against a fake network: what the wire saw
        (headers lower-cased — urllib capitalizes its own way) and the
        ToolResult the run built."""
        seen: dict = {}

        def fake_urlopen(req, timeout=None):
            seen["headers"] = {k.lower(): v for k, v in req.headers.items()}
            seen["url"] = req.full_url
            return self._Reply(body)

        ctx = ToolContext(workspace=Path("."))
        with unittest.mock.patch("urllib.request.urlopen",
                                 side_effect=fake_urlopen):
            result = _run_search({**self.ARGS, "engine": engine}, ctx)
        return seen, result

    def test_the_wire_carries_the_files_identity_not_the_codes(self):
        with _swapped_config(settings_text=_MINIMAL_SETTINGS):
            seen, result = self._captured(b"", "web")
        self.assertTrue(result.ok)
        self.assertEqual(seen["headers"].get("user-agent"), "LavaProbe/1")
        self.assertEqual(seen["headers"].get("accept-language"),
                         "tl-PH,tl;q=0.9")
        self.assertIn("kl=ph-tl", seen["url"])   # DuckDuckGo's region
        self.assertIn("q=python+release", seen["url"])

    def test_the_news_edition_follows_the_file_too(self):
        rss = (b'<?xml version="1.0"?>'
               b'<rss><channel></channel></rss>')
        with _swapped_config(settings_text=_MINIMAL_SETTINGS):
            seen, result = self._captured(rss, "news")
        self.assertTrue(result.ok)
        # the engine that answered is named for what it is — Google
        # News RSS, not the web fallback's name
        self.assertEqual(result.data["provider"], "google-news-rss")
        self.assertIn("hl=tl-PH", seen["url"])
        self.assertIn("gl=PH", seen["url"])
        self.assertIn("ceid=PH%3Atl", seen["url"])

    def test_the_shipped_file_still_carries_a_browser_identity(self):
        # no swap: the shipped settings.yaml's values ride the wire —
        # a real browser UA (an engine's 403 page to a UA it doesn't
        # recognize is indistinguishable from a bad query), an
        # Accept-Language, and a region set, exactly as shipped
        seen, _ = self._captured(b"", "web")
        self.assertIn("Mozilla", seen["headers"].get("user-agent", ""))
        self.assertTrue(seen["headers"].get("accept-language"))
        self.assertIn("kl=", seen["url"])


# --------------------------------------------------------------------------- #
# the unfetchable-links fix: a search engine's LINK is not always the         #
# article's url. Google News RSS answers with news.google.com redirectors      #
# whose target is computed client-side — a stdlib GET lands on a JS shell     #
# whose text is two words, and a 'latest' ask degrades to no answer. These      #
# tests pin the chain that keeps a FETCHABLE answer on the board: shells       #
# detected, Bing News RSS as the news fallback (its apiclick links resolved    #
# to the real article), and the DDG anomaly wall named as unavailable.         #
# --------------------------------------------------------------------------- #

class _FakeReply:
    """The smallest response object urlopen's caller needs."""

    def __init__(self, body: bytes, url: str = ""):
        self.body = body
        self.url = url or "https://engine.example/feed"
        self.headers = {"Content-Type": "text/html"}

    def read(self, _n: int = -1) -> bytes:
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _google_news_rss(items: list[bytes]) -> bytes:
    """A Google News RSS body: the given <item> bytes verbatim."""
    body = b'<?xml version="1.0"?><rss><channel>'
    body += b"".join(items)
    return body + b"</channel></rss>"


_NEWS_ITEM_SHELL = (
    b"<item><title>Astral ships ty 1.0</title>"
    b"<link>https://news.google.com/rss/articles/CBMi8gFBVV95</link>"
    b"<pubDate>Tue, 01 Dec 2026 16:00:00 GMT</pubDate>"
    b"<source>InfoWorld</source></item>")

_NEWS_ITEM_REAL = (
    b"<item><title>Astral ships ty 1.0</title>"
    b"<link>https://www.infoworld.com/article/ty-1-0</link>"
    b"<pubDate>Tue, 01 Dec 2026 16:00:00 GMT</pubDate>"
    b"<source>InfoWorld</source></item>")


class UnfetchableLinksTest(unittest.TestCase):
    """The news chain: Google's shell links trigger the Bing fallback,
    and Bing's apiclick links are RESOLVED to the article they point
    at (so the hit's url names the article's host, not bing.com's)."""

    ARGS = {"query": "latest python release", "engine": "news",
            "depth": "basic", "max_results": 5, "time_range": "week",
            "days": None}

    def _search(self, pages: dict[str, bytes | _FakeReply]):
        """One news search over a fake net: the engines' BASE urls map
        to canned replies (any query the ladder forms is served by the
        base's reply — the rung terms are the engine's own business,
        not the fake net's). The bases are the SHIPPED config's engine
        urls, which the code resolves from settings.yaml; the fakes
        echo their request url back as 'where they landed' (a
        redirector's fake must name ITSELF, or the resolver reads a
        fabricated redirect)."""
        google = "https://news.google.com/rss/search"
        bing = "https://www.bing.com/news/search"
        full = dict(pages)
        for old, new in (("https://n?", google + "?"),
                         ("https://bn?", bing + "?")):
            for key in [k for k in full if k.startswith(old)]:
                full[new + key[len(old):]] = full.pop(key)
        # any '?q=...' form also answers at its base, for ladder rungs;
        # a SHELL link's resolver probe is answered by the base too (the
        # shell answering itself: no Location, the hit is dropped)
        for base in (google, bing):
            first = next((k for k in full
                          if k.startswith(base + "?")), None)
            if first is not None:
                full[base] = full[first]
        shell_base = "https://news.google.com/rss/articles/CBMi8gFBVV95"
        if any(b"CBMi8gFBVV95" in (v if isinstance(v, bytes)
                                   else v.body) for v in full.values()):
            full.setdefault(shell_base,
                            _FakeReply(b"", url=shell_base))

        def fake_urlopen(req, timeout=None):
            key = req.full_url
            if key not in full:
                key = req.full_url.split("?")[0]
            reply = full[key]
            if isinstance(reply, _FakeReply):
                return reply
            return _FakeReply(reply, url=req.full_url)

        ctx = ToolContext(workspace=Path("."))
        with unittest.mock.patch("urllib.request.urlopen",
                                 side_effect=fake_urlopen):
            return _run_search(dict(self.ARGS), ctx)

    def test_google_shell_links_move_the_query_to_bing(self):
        # Google answers — with three shells. The chain hands the query
        # to Bing, whose answer (dated, apiclick-resolved) becomes the
        # result: provider says bing, and every url is fetchable
        result = self._search({
            "https://n?q=latest+python+release&hl=en-US&gl=US&ceid=US%3Aen":
                _google_news_rss([_NEWS_ITEM_SHELL] * 3),
            "https://bn?q=latest+python+release&format=rss":
                _google_news_rss([_NEWS_ITEM_REAL]),
        })
        self.assertTrue(result.ok)
        self.assertEqual(result.data["provider"], "bing-news-rss")
        self.assertEqual(len(result.data["results"]), 1)
        self.assertTrue(result.data["results"][0]["url"].startswith(
            "https://www.infoworld.com/"))

    def test_google_real_links_stay_google(self):
        # Google answering with FETCHABLE links keeps the query: no
        # needless Bing call, the provider is Google's own
        result = self._search({
            "https://n?q=latest+python+release&hl=en-US&gl=US&ceid=US%3Aen":
                _google_news_rss([_NEWS_ITEM_REAL]),
        })
        self.assertTrue(result.ok)
        self.assertEqual(result.data["provider"], "google-news-rss")

    def test_bing_apiclick_links_resolve_to_the_article(self):
        # Bing's own link is bing.com/news/apiclick.aspx?...&url=...:
        # resolved at search time, the hit's url names the PUBLISHER,
        # so the cross-reference's host dedupe sees two sites, not one
        apiclick = (b"<item><title>ty 1.0 ships</title>"
                    b"<link>http://www.bing.com/news/apiclick.aspx"
                    b"?ref=FexRss&amp;url=http%3A%2F%2Fwww.infoworld.com"
                    b"%2Farticle%2Fty</link>"
                    b"<pubDate>Tue, 01 Dec 2026 16:00:00 GMT</pubDate>"
                    b"</item>")
        result = self._search({
            "https://n?q=latest+python+release&hl=en-US&gl=US&ceid=US%3Aen":
                _google_news_rss([_NEWS_ITEM_SHELL]),
            "https://bn?q=latest+python+release&format=rss":
                _google_news_rss([apiclick]),
        })
        self.assertTrue(result.ok)
        self.assertEqual(result.data["provider"], "bing-news-rss")
        urls = [hit["url"] for hit in result.data["results"]]
        self.assertEqual(urls, ["http://www.infoworld.com/article/ty"])

    def test_all_google_shells_and_bing_empty_says_nothing_usable(self):
        # both engines answered with nothing fetchable: the result says
        # zero results — honest, and the composer's 'nothing usable'
        # branch (never a fabricated url to fill the silence). The
        # shell resolver's one redirect-follow attempt is answered by
        # the base-mapping fake (the shell answering itself: no
        # Location, resolving to nothing, the hit is dropped)
        result = self._search({
            "https://n?q=latest+python+release&hl=en-US&gl=US&ceid=US%3Aen":
                _google_news_rss([_NEWS_ITEM_SHELL]),
            "https://bn?q=latest+python+release&format=rss":
                _google_news_rss([]),
        })
        self.assertTrue(result.ok)
        self.assertEqual(result.data["results"], [])
        # empty Google feed alone stays Google's: answered, no hits
        result = self._search({
            "https://n?q=latest+python+release&hl=en-US&gl=US&ceid=US%3Aen":
                _google_news_rss([]),
        })
        self.assertEqual(result.data["provider"], "google-news-rss")


class ShellPageTest(unittest.TestCase):
    """fetch_content on a client-side redirector: the bytes arrive but
    the text is chrome — the page is reported kind=shell, and the
    composer counts it UNREADABLE (never quotes two words of it)."""

    SHELL_HTML = (
        b"<html><head><title>Google News</title>"
        b"<script>var x=1;</script><script>boot('c-wiz');</script>"
        b"</head><body><c-wiz>redirecting</c-wiz></body></html>")

    def _fetch(self, body: bytes):
        from lava.tools.web import _run_fetch_content
        with unittest.mock.patch(
                "urllib.request.urlopen",
                return_value=_FakeReply(
                    body, url="https://news.google.com/rss/articles/CBMi8g")):
            return _run_fetch_content(
                {"url": "https://news.google.com/rss/articles/CBMi8g",
                 "extract_media": False},
                ToolContext(workspace=Path(".")))

    def test_a_js_shell_is_kind_shell_not_a_readable_page(self):
        result = self._fetch(self.SHELL_HTML)
        self.assertTrue(result.ok)          # the fetch itself succeeded
        self.assertEqual(result.data["kind"], "shell")
        self.assertIn("no readable text", result.data["note"])

    def test_a_real_small_page_is_not_a_shell(self):
        # the shell verdict needs BOTH near-empty text AND the shell
        # signature: a small real page stays an ordinary html page
        result = self._fetch(b"<html><body><p>short but real page"
                             b"</p></body></html>")
        self.assertEqual(result.data["kind"], "html")


class DdgAnomalyTest(unittest.TestCase):
    """DuckDuckGo's bot wall: named as the engine being UNAVAILABLE,
    never returned as 'no results' — a zero-result answer built on the
    wall would be a lie the answer could stand on."""

    ANOMALY = (b"<html><body><form class='challenge-form'>"
               b"anomaly detected</form></body></html>")

    def _search_web(self, body: bytes):
        ctx = ToolContext(workspace=Path("."))
        with unittest.mock.patch(
                "urllib.request.urlopen",
                return_value=_FakeReply(
                    body, url="https://html.duckduckgo.com/html/")):
            return _run_search({"query": "python release", "engine": "web",
                                "depth": "basic", "max_results": 5}, ctx)

    def test_an_anomaly_page_is_unavailable_not_zero_results(self):
        result = self._search_web(self.ANOMALY)
        self.assertFalse(result.ok)
        self.assertTrue(result.data["offline"])
        self.assertIn("anomaly", result.data["error"])

    def test_a_result_page_still_answers(self):
        result = self._search_web(
            b"<html><body><a class='result__a' href='https://x.org/a'>"
            b"the python release notes page</a></body></html>")
        self.assertTrue(result.ok)
        self.assertEqual(len(result.data["results"]), 1)


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------- #
# weak hosts: user-generated content is not a source for facts                 #
# --------------------------------------------------------------------------- #

class WeakHostsTest(unittest.TestCase):
    """A social post quoting a price is a rumor with a screenshot: when
    the same search returns editorial/official pages, results from the
    weak hosts (settings.yaml's search.weak_hosts) are DROPPED. All-weak
    result sets stay (degraded, honest); an unconfigured host list never
    filters."""

    ARGS = {"query": "gcash stock price", "engine": "web", "depth": "basic",
            "time_range": None, "days": None, "max_results": 5}

    @staticmethod
    def _cfg(weak):
        from types import SimpleNamespace
        return SimpleNamespace(
            tavily_key="k", tavily_url="https://tavily.test",
            search_weak_hosts=("facebook.com",) if weak else ())

    @staticmethod
    def _body():
        return json.dumps({"results": [
            {"url": "https://www.facebook.com/market/posts/123",
             "title": "Market close recap",
             "content": "GCASH closed at a made-up number"},
            {"url": "https://www.investing.com/equities/mynt",
             "title": "Mynt (GCASH) profile",
             "content": "GCASH price and company profile"},
            {"url": "https://facebook.com/other/posts/9",
             "title": "Another post", "content": "hearsay"},
        ]}).encode()

    def _search(self, cfg):
        ctx = ToolContext(workspace=Path("."))
        ctx.config = cfg
        with unittest.mock.patch("urllib.request.urlopen",
                                 side_effect=lambda req, timeout=None:
                                 SearchIdentityIsDataTest._Reply(
                                     WeakHostsTest._body())):
            return _run_search({**self.ARGS}, ctx)

    def test_social_hits_dropped_when_editorial_exists(self):
        result = self._search(self._cfg(weak=True))
        urls = [h["url"] for h in result.data["results"]]
        self.assertEqual(
            urls, ["https://www.investing.com/equities/mynt"])
        self.assertEqual(result.data["dropped_weak"], 2)
        self.assertIn("2 social result(s) dropped", result.summary)

    def test_all_social_is_kept_degraded_not_emptied(self):
        body = json.dumps({"results": [
            {"url": "https://facebook.com/a", "title": "a", "content": "x"},
            {"url": "https://www.facebook.com/b", "title": "b",
             "content": "y"}]}).encode()
        cfg = self._cfg(weak=True)
        ctx = ToolContext(workspace=Path("."))
        ctx.config = cfg
        with unittest.mock.patch(
                "urllib.request.urlopen",
                side_effect=lambda req, timeout=None:
                SearchIdentityIsDataTest._Reply(body)):
            result = _run_search({**self.ARGS}, ctx)
        self.assertEqual(len(result.data["results"]), 2)
        self.assertNotIn("dropped_weak", result.data)

    def test_no_weak_hosts_configured_never_filters(self):
        result = self._search(self._cfg(weak=False))
        self.assertEqual(len(result.data["results"]), 3)
        self.assertNotIn("dropped_weak", result.data)


# --------------------------------------------------------------------------- #
# prefetch: the top lead's page, read inside the search call                   #
# --------------------------------------------------------------------------- #

class StrictFilteringTest(unittest.TestCase):
    """The metadata filters that never yield: exclude_domains drops a
    banned host UNCONDITIONALLY (policy, not preference), and the news
    window cuts BOTH ways — a dated hit older than the window is
    dropped, undated ones stay (no metadata to filter on), and a
    cutoff that would empty the set keeps the stale hits LABELED
    (stale_kept) rather than handing back silence."""

    ARGS = {"query": "river flood warning", "engine": "news",
            "depth": "basic", "time_range": "week", "days": None,
            "max_results": 5, "prefetch": 0}

    @staticmethod
    def _cfg(extra=()):
        from types import SimpleNamespace
        return SimpleNamespace(
            tavily_key="k", tavily_url="https://tavily.test",
            search_weak_hosts=(), search_exclude_domains=extra,
            search_user_agent="LavaProbe/1", search_accept_language="en")

    @staticmethod
    def _news_body():
        return json.dumps({"results": [
            {"url": "https://news.example.com/flood",
             "title": "River flood warning issued",
             "content": "warning", "published_date": "2026-12-01"},
            {"url": "https://www.spammy-aggregator.example/flood",
             "title": "Flood", "content": "aggregator",
             "published_date": "2026-12-02"},
            {"url": "https://old.example.org/flood",
             "title": "Flood season recap", "content": "old",
             "published_date": "2026-09-01"},
        ]}).encode()

    def _search(self, cfg, body=None):
        body = body if body is not None else self._news_body()
        ctx = ToolContext(workspace=Path("."))
        ctx.config = cfg
        with unittest.mock.patch(
                "urllib.request.urlopen",
                side_effect=lambda req, timeout=None:
                SearchIdentityIsDataTest._Reply(body)):
            return _run_search({**self.ARGS}, ctx)

    def test_excluded_domain_dropped_even_alone(self):
        # the aggregator is the FIRST hit: banned means banned — dropped
        # though a week-window news search would otherwise rank it
        cfg = self._cfg(("spammy-aggregator.example",))
        result = self._search(cfg)
        urls = [h["url"] for h in result.data["results"]]
        self.assertNotIn("https://www.spammy-aggregator.example/flood",
                         urls)
        self.assertEqual(result.data["dropped_excluded"], 1)

    def test_excluded_subdomain_matches(self):
        # banning example.com drops its SUBDOMAIN news.example.com —
        # label-based: old.example.org (a different TLD) and
        # spammy-aggregator.example (a different LABEL) are not it
        cfg = self._cfg(("example.com",))
        result = self._search(cfg)
        urls = [h["url"] for h in result.data["results"]]
        self.assertTrue(all("news.example.com" not in u for u in urls))
        self.assertEqual(result.data["dropped_excluded"], 1)
        # the month-old hit is dropped by the WEEK window too (a strict
        # news search cuts both ways) — one survivor: the aggregator
        self.assertEqual(result.data["dropped_stale"], 1)
        self.assertEqual(len(urls), 1)

    def test_news_window_drops_the_stale_straggler(self):
        # 2026-09-01 is ~3 months old against a WEEK window: dropped,
        # the fresh hit and the undated one stay
        result = self._search(self._cfg())
        urls = [h["url"] for h in result.data["results"]]
        self.assertNotIn("https://old.example.org/flood", urls)
        self.assertEqual(result.data["dropped_stale"], 1)
        self.assertEqual(len(urls), 2)

    def test_undated_news_hits_survive_the_cutoff(self):
        body = json.dumps({"results": [
            {"url": "https://news.example.com/flood",
             "title": "River flood", "content": "no date stated"},
        ]}).encode()
        result = self._search(self._cfg(), body)
        self.assertEqual(len(result.data["results"]), 1)
        self.assertNotIn("dropped_stale", result.data)

    def test_cutoff_that_would_empty_keeps_and_labels(self):
        # EVERY hit is three months old against a week window: the
        # cutoff yields, the stale set stays, and the result SAYS so
        body = json.dumps({"results": [
            {"url": "https://old.example.org/a", "title": "A",
             "content": "old", "published_date": "2026-09-01"},
            {"url": "https://old.example.org/b", "title": "B",
             "content": "old too", "published_date": "2026-08-15"},
        ]}).encode()
        result = self._search(self._cfg(), body)
        self.assertEqual(len(result.data["results"]), 2)
        self.assertEqual(result.data["stale_kept"], 2)
        self.assertIn("stale kept", result.summary)


class PrefetchTest(unittest.TestCase):
    """Verification, never contentment: the search tool GREPS the top
    leads' pages against the query's own terms IN-CALL and the first
    page that carries the topical vote wins (`verified: true` + its
    text as `page`). A lead that was read and did not carry the terms
    says `verified: false`; the walk stops at the first verifying page.
    The result names the host clock it ran at (`now`). Failures are
    data on the hit, never raised."""

    ARGS = {"query": "gcash stock price", "engine": "web", "depth": "basic",
            "time_range": None, "days": None, "max_results": 5,
            "prefetch": 1}

    @staticmethod
    def _cfg():
        from types import SimpleNamespace
        return SimpleNamespace(
            tavily_key="k", tavily_url="https://tavily.test",
            search_weak_hosts=("facebook.com",),
            search_user_agent="LavaProbe/1", search_accept_language="en")

    @staticmethod
    def _search_body():
        return json.dumps({"results": [
            {"url": "https://www.investing.com/equities/mynt",
             "title": "Mynt (GCASH)", "content": "quote page"},
            {"url": "https://www.marketwatch.com/x", "title": "MW",
             "content": "quote page 2"},
        ]}).encode()

    def _search(self, cfg, responder, prefetch=True):
        args = {**self.ARGS}
        args["prefetch"] = 1 if prefetch else 0
        ctx = ToolContext(workspace=Path("."))
        ctx.config = cfg
        with unittest.mock.patch("urllib.request.urlopen",
                                 side_effect=responder):
            return _run_search(args, ctx)

    def test_verified_lead_carries_its_evidence(self):
        # the page SPEAKS the query's vocabulary ("gcash" + "stock"):
        # verified on the first lead, no walk needed
        page_html = (b"<html><head><title>Mynt</title></head><body>"
                     b"<p>GCASH stock closed at 7.25 PHP today, up from"
                     b" 7.26.</p></body></html>")
        calls = []

        def responder(req, timeout=None):
            calls.append(req.full_url)
            body = (self._search_body() if "tavily" in str(req.full_url)
                    else page_html)
            return SearchIdentityIsDataTest._Reply(body)

        result = self._search(self._cfg(), responder)
        top = result.data["results"][0]
        self.assertTrue(top["verified"])
        self.assertIn("7.25", top["page"]["text"])
        self.assertIn("gcash", top["matched_terms"])
        self.assertIn("stock", top["matched_terms"])
        self.assertEqual(result.data["prefetched"], top["page"]["url"])
        self.assertEqual(result.data["verified"], top["page"]["url"])
        self.assertIn("verified on-page", result.summary)
        self.assertEqual(len(calls), 2)      # tavily + the one page
        self.assertNotIn("verified",         # the walk stopped: lead 2
                         result.data["results"][1])   # was never read

    def test_walk_passes_a_lead_that_lacks_the_terms(self):
        # lead 1's page never says "gcash"/"stock"/"price" — read and
        # PASSED OVER (verified: false, as data); lead 2 verifies
        bodies = {
            "https://www.investing.com/equities/mynt":
                b"<html><body><p>Markets closed for the holiday week."
                b" See our full coverage after the break.</p></body></html>",
            "https://www.marketwatch.com/x":
                b"<html><body><p>GCASH stock rose 3% to 7.25 PHP at the"
                b" close, traders said.</p></body></html>",
        }
        calls = []

        def responder(req, timeout=None):
            calls.append(req.full_url)
            if "tavily" in str(req.full_url):
                return SearchIdentityIsDataTest._Reply(self._search_body())
            for url, body in bodies.items():
                if url in str(req.full_url):
                    return SearchIdentityIsDataTest._Reply(body)
            raise AssertionError("unexpected fetch " + str(req.full_url))

        result = self._search(self._cfg(), responder)
        first, second = result.data["results"]
        self.assertFalse(first["verified"])
        self.assertEqual(first["matched_terms"], [])
        self.assertTrue(second["verified"])
        self.assertIn("7.25", second["page"]["text"])
        self.assertEqual(len(calls), 3)      # tavily + two pages
        self.assertEqual(result.data["verified"],
                         "https://www.marketwatch.com/x")

    def test_no_lead_verified_says_so(self):
        # neither page speaks the query's vocabulary: nothing pretends
        # — every read lead is verified: false and the result says the
        # answer may only restate the leads
        dead = b"<html><body><p>Markets closed for the holiday week." \
               b" Full coverage after the break.</p></body></html>"

        def responder(req, timeout=None):
            if "tavily" in str(req.full_url):
                return SearchIdentityIsDataTest._Reply(self._search_body())
            return SearchIdentityIsDataTest._Reply(dead)

        result = self._search(self._cfg(), responder)
        self.assertIsNone(result.data["verified"])
        for hit in result.data["results"]:
            self.assertFalse(hit["verified"])
        self.assertIn("NO lead verified", result.summary)

    def test_no_prefetch_without_the_flag(self):
        result = self._search(self._cfg(), lambda req, timeout=None:
                              SearchIdentityIsDataTest._Reply(
                                  self._search_body()), prefetch=False)
        self.assertNotIn("page", result.data["results"][0])
        self.assertNotIn("prefetched", result.data)
        self.assertNotIn("verified", result.data)

    def test_search_names_the_clock_it_ran_at(self):
        result = self._search(self._cfg(), lambda req, timeout=None:
                              SearchIdentityIsDataTest._Reply(
                                  self._search_body()), prefetch=False)
        self.assertIn("now", result.data)
        # a date the composer can read: YYYY-MM-DD ...
        self.assertRegex(result.data["now"], r"^\d{4}-\d{2}-\d{2} ")

    def test_prefetch_failure_is_data_not_a_crash(self):
        import urllib.error

        def responder(req, timeout=None):
            if "tavily" in str(req.full_url):
                return SearchIdentityIsDataTest._Reply(self._search_body())
            raise urllib.error.HTTPError(str(req.full_url), 404,
                                         "Not Found", None, None)

        result = self._search(self._cfg(), responder)
        self.assertTrue(result.ok)
        self.assertIn("error", result.data["results"][0]["page"])
        self.assertFalse(result.data["results"][0]["verified"])
        self.assertIsNone(result.data["verified"])
        self.assertIn("NO lead verified", result.summary)
