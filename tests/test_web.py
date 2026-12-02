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
  current, and a page-vs-listing date disagreement is said, not hidden.

No network: every fixture is html the parsers eat, and the composer
tests fabricate the ToolResults the turn would really have.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from lava.agent import (_best_search_url, _web_answer, compose_answer,
                        plan_tools)
from lava.tools.registry import ToolContext, ToolResult
from lava.tools.web import _page_date, _parse_date, _prioritize_recent

PAGE = ("Python 3.13.1 is the latest stable release of the Python "
        "language. The Python Software Foundation published this "
        "release on schedule, following the usual release cadence.")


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


class WebAnswerDateTest(unittest.TestCase):
    """Rules 2 + 4 in the composer: the page's own date leads, the
    listing's is the fallback, undated is said to be undated, and a
    disagreement is named — never averaged or hidden."""

    BASE = {"via": "chat", "tools": []}
    QUESTION = "what is the latest stable python version"
    URL = "https://docs.python.org/release/3.13.1/"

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
        text = self._answer("2026-11-30", "2026-11-28")
        self.assertTrue(text.startswith("Reported 2026-11-30: "),
                        msg=text)
        self.assertIn("Python 3.13.1", text)          # the fact first
        self.assertIn("the page itself shows 2026-11-30", text)
        self.assertIn("the search listing said 2026-11-28", text)

    def test_listing_date_is_the_fallback(self):
        text = self._answer("", "2026-11-25")
        self.assertTrue(text.startswith("Reported 2026-11-25: "),
                        msg=text)
        self.assertNotIn("listing said", text)

    def test_undated_is_marked_undated_never_current(self):
        text = self._answer("", "")
        self.assertTrue(text.startswith("Undated — "), msg=text)
        self.assertIn("not verified current", text)

    def test_no_conflict_note_when_the_dates_agree(self):
        text = self._answer("2026-11-30", "2026-11-30")
        self.assertTrue(text.startswith("Reported 2026-11-30: "),
                        msg=text)
        self.assertNotIn("listing said", text)


class UnreadablePageTest(unittest.TestCase):
    """Gate 4's web concession: the search found leads, but the page
    never got read — the fetch failed (paywall, dead link) or nothing
    among the results was a fetchable page. The claim is labeled
    UNVERIFIED — a defined, honest output — never composed from
    snippets, and the lead it could not read is offered, not dropped."""

    QUESTION = "what is the current price of gold"
    BASE = {"via": "chat", "tools": []}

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


class PlanEngineTest(unittest.TestCase):
    """Rule 1: the plan picks the engine by whether the fact moves —
    a recency question never runs the undated general search."""

    def setUp(self):
        self.ctx = ToolContext(workspace=Path("."))

    def test_recency_questions_use_the_dated_engine(self):
        plan = plan_tools("what is the latest stable python version",
                          self.ctx)
        self.assertEqual(plan[0][0], "search")
        self.assertEqual(plan[0][1]["engine"], "news")
        self.assertEqual(plan[1][0], "fetch_content")

    def test_stable_fact_questions_use_the_general_engine(self):
        plan = plan_tools("what is the current price of gold",
                          self.ctx)
        self.assertEqual(plan[0][1]["engine"], "web")


if __name__ == "__main__":
    unittest.main()
