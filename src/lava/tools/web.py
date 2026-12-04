"""Web tools: search and fetch_content.

``search`` is web (undated) or news (dated) search;
``fetch_content`` grabs a page's text, images, and video links, with
PDFs handled (the PDF reader behind the fetch).

The search stack: **Tavily is the primary provider** — general searches
run topic="general" with search_depth="basic" by default ("advanced"
only for complex queries, the tool's ``depth`` parameter), news searches
run topic="news" with a time_range (day/week/month) and
include_published_date=true. **DuckDuckGo (web) and Google News RSS
(news) are the fallbacks**: a missing key, a network failure or a bad
response hands the query to them, and the result says which provider
answered. Dated results are verified (parsed, not trusted) and sorted
newest-first — recent sources come first, undated ones last.

Same rules as the rest of the codebase: stdlib only (urllib), a
browser-y User-Agent resolved from the config (settings.yaml's
``search.user_agent`` / ``accept_language`` — never one pinned in the
Python, where a Chrome build hard-coded today is a 403 in a year), a
polite timeout, and HARD FAILURE when the network is unreachable —
offline the tool says "no network" instead of hanging the turn or
faking results.

Dated results carry their AGE, computed here against the host clock
(``age_days`` on every dated hit and on a fetched page that states
a date — lava.utils.age_seconds): the observation hands the model
(and the composer) the number, so nobody downstream re-derives an
age from a year string — the recency discipline's rule 5, as data
on the wire rather than advice in a prompt. The news fallback
honors the same day/week/month window the primary does, in days
(``_news_window_days``): Tavily-news and the RSS fallback filter by
the SAME clock, never one dated and the other anything-goes.
"""

from __future__ import annotations

import datetime
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path
from xml.etree import ElementTree

from lava.config import settings
from lava.tools import pdf as pdfmod
from lava.tools.registry import Param, Tool, ToolContext, ToolResult
from lava.tools.readers import html_text
from lava.utils import (age_seconds, age_words, content_terms,
                        get_logger)

log = get_logger("lava.tools.web")

_TIMEOUT_S = 15
_PREFETCH_TEXT = 6_000        # the in-call page read: lean for the
                              # decision prompt; the full page is one
                              # explicit fetch_content away
_MAX_FETCH_BYTES = 5 << 20           # 5 MiB: text pages, not video files
_MAX_INLINE_TEXT = 20_000            # inline page-text cap
_MIN_PAGE_TEXT = 200                 # less than this is no readable page


def _request_headers(cfg) -> dict:
    """The identity every outbound request carries — WHO it says it is
    (``search.user_agent``) and WHAT language it asks for
    (``search.accept_language``), both resolved from the turn's config,
    both editable in settings.yaml. Never a constant here: a
    User-Agent pinned to one browser build in the code is a 403
    waiting for the build to age out, and fixing it meant a code
    release — as data it is an edit. The Accept header rides along
    (a constant is fine there: it names content TYPES, not an identity
    that ages)."""
    return {
        "User-Agent": cfg.search_user_agent,
        "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8",
        "Accept-Language": cfg.search_accept_language,
    }

# the news window in DAYS — the same day/week/month vocabulary Tavily's
# news topic takes, mapped, so the RSS FALLBACK filters by the same
# clock the primary does (an unknown vocabulary word maps to the week:
# graceful, never a KeyError on someone's extended time_ranges list)
_RANGE_DAYS = {"day": 1, "week": 7, "month": 31}


def _news_window_days(args: dict) -> int:
    """The news window in days, from the SAME resolution the Tavily
    path uses (``_time_range_for``: an explicit time_range wins, the
    legacy ``days`` maps onto it, no signal at all is the week). Both
    providers filter by one window — before this, a missing ``days`` gave
    Tavily the week and the RSS fallback NOTHING: one engine dated,
    the other anything-goes, which is exactly the asymmetry the
    recency discipline forbids."""
    return _RANGE_DAYS.get(_time_range_for(args), 7)


def _attach_age(entry: dict, published) -> float | None:
    """The clock's arithmetic attached to a dated thing (a search hit,
    a fetched page): ``published_ts`` + ``age_days`` written into the
    entry, computed HERE — the observation carries the age as data,
    and neither the model nor the composer re-derives it from a year
    string. Returns the parsed ts (the caller sorts or checks by it),
    or None when the string is no date (an unparseable date is no
    date — never a wrong one)."""
    ts = _parse_date(published)
    if ts is None:
        return None
    entry["published_ts"] = ts
    entry["age_days"] = round(age_seconds(ts) / 86400, 1)
    return ts


class WebUnavailable(ValueError):
    """Offline / blocked: the tool ran and could not reach the network."""


def _http_get(url: str, cfg, *, timeout: int = _TIMEOUT_S,
              max_bytes: int = _MAX_FETCH_BYTES) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers=_request_headers(cfg))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = resp.headers.get("Content-Type", "")
        data = resp.read(max_bytes)     # bounded: never buffer a movie
    return data, ctype


# --------------------------------------------------------------------------- #
# search: Tavily primary, DuckDuckGo / Google News RSS fallback                #
# --------------------------------------------------------------------------- #

def _cfg(ctx: ToolContext):
    """The stack config, from the turn's context (the agent wires it) or
    the environment (library/tests) — never re-derived ad hoc."""
    from lava.config import Config
    return getattr(ctx, "config", None) or Config.from_env()


def _parse_date(value) -> float | None:
    """A published date (RFC 822 from RSS, ISO 8601 from Tavily) ->
    epoch seconds, or None. Date VERIFICATION runs on this: an
    unparseable date is no date (never a wrong one)."""
    if not value:
        return None
    text = str(value).strip()
    import email.utils
    parsed = email.utils.parsedate_tz(text)
    if parsed is not None:
        return email.utils.mktime_tz(parsed)
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", text)   # ISO: date is enough
    if m:
        import calendar
        try:
            return calendar.timegm((int(m.group(1)), int(m.group(2)),
                                    int(m.group(3)), 0, 0, 0))
        except ValueError:
            return None
    return None


def _fmt_date(ts: float | None) -> str:
    """A short, sortable-but-readable date for citations ("2026-11-30")."""
    if not ts:
        return ""
    import time as _t
    return _t.strftime("%Y-%m-%d", _t.gmtime(ts))


def _time_range_for(args: dict) -> str:
    """Tavily's news vocabulary: day | week | month. An explicit
    time_range wins; else the legacy ``days`` maps onto it (<=1 day,
    <=7 week, more month); news without either defaults to the week —
    news older than that is usually not news anymore."""
    value = str(args.get("time_range") or "").strip().lower()
    if value in settings()["search"]["time_ranges"]:
        return value
    days = args.get("days") or 0
    if not days:
        return "week"
    try:
        days = int(days)
    except (TypeError, ValueError):
        return "week"
    if days <= 1:
        return "day"
    if days <= 7:
        return "week"
    return "month"


def _tavily_search(cfg, query: str, *, topic: str, depth: str,
                   time_range: str | None, max_results: int) -> list[dict]:
    """Tavily's search API (primary provider): topic general or news,
    search_depth basic or advanced, time_range + include_published_date
    for news. Raises on any failure — the caller falls back to
    DuckDuckGo, which is the whole point of having it."""
    payload: dict = {
        "query": query,
        "topic": topic,                       # "general" | "news"
        "search_depth": depth,                 # "basic" | "advanced"
        "max_results": max_results,
    }
    if topic == "news":
        payload["time_range"] = time_range    # "day" | "week" | "month"
        payload["include_published_date"] = True
    req = urllib.request.Request(
        cfg.tavily_url, data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {cfg.tavily_key}"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
        body = json.loads(resp.read(2 << 20) or b"{}")
    results: list[dict] = []
    for hit in body.get("results", [])[:max_results]:
        if not hit.get("url"):
            continue
        results.append({
            "title": (hit.get("title") or hit.get("url") or "")[:160],
            "url": hit["url"],
            "snippet": (hit.get("content") or "")[:300],
            "published": hit.get("published_date") or "",
        })
    return results


def _ddg_links(raw: str) -> list[dict]:
    """DuckDuckGo's HTML results: the link extractor yields every anchor;
    result anchors carry uddg= redirect params that decode back to the
    real url, and the engine's own chrome is filtered out."""
    links: list[dict] = []
    _text, anchors, _img, _vid = html_text(raw)
    for a in anchors:
        url = a["href"]
        if url.startswith("//"):          # duckduckgo's protocol-relative
            url = "https:" + url
        if not url.startswith(("http://", "https://")):
            continue
        m = re.search(r"[?&]uddg=([^&]+)", url)
        if m:
            url = urllib.parse.unquote(m.group(1))
        text = (a["text"] or "").strip()
        if text and _is_result(url, text):
            links.append({"title": text[:160], "url": url,
                          "snippet": "", "published": ""})
    return links


def _is_result(url: str, text: str) -> bool:
    """Filter the engine's own chrome (help pages, settings) out of
    results — a search hit must point somewhere else than the engine."""
    host = urllib.parse.urlsplit(url).netloc.lower()
    if host.endswith("duckduckgo.com"):
        return False
    return len(text) > 8


def _ddg_web(cfg, query: str, max_results: int) -> list[dict]:
    """The fallback for general search: DuckDuckGo's HTML endpoint,
    asking in the region the config names (``search.ddg_kl`` — the
    engine's own region-dialect parameter, editable where the rest of
    the stack is, never hard-wired to one country's results). An
    anomaly page (the engine's bot wall — no result anchors, an
    anomaly marker in the body) raises as UNREACHABLE rather than
    answering 'no results': the wall is the engine being down for this
    client, and a zero-result answer built on it would be a lie."""
    url = cfg.ddg_url + "?" + urllib.parse.urlencode(
        {"q": query, "kl": cfg.search_ddg_kl})
    raw = _http_get(url, cfg)[0].decode("utf-8", "replace")
    if _is_ddg_anomaly(raw):
        raise WebUnavailable(
            "duckduckgo anomaly page (bot wall), not a result page")
    return _ddg_links(raw)[:max_results]


def _news_rss(cfg, query: str, days: int, max_results: int) -> list[dict]:
    """The fallback for news: Google News RSS, dated by construction,
    in the edition the config names (``search.news_hl / gl / ceid`` —
    the engine's own edition triple, so a host in another region reads
    its country's news, not a hard-wired one)."""
    url = (cfg.news_url + "?" +
           urllib.parse.urlencode({"q": query, "hl": cfg.search_news_hl,
                                   "gl": cfg.search_news_gl,
                                   "ceid": cfg.search_news_ceid}))
    data, _ctype = _http_get(url, cfg)
    root = ElementTree.fromstring(data)
    out: list[dict] = []
    now = time.time()
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        src = item.find("source")
        source = (src.text or "").strip() if src is not None else ""
        if not title or not link:
            continue
        ts = _parse_date(pub)
        if days and ts and (now - ts) > days * 86400:
            continue
        # no age computed here: every dated hit — RSS included — is
        # aged and normalized in ONE place, _prioritize_recent, where
        # the date is parsed against the one clock (a second inline
        # computation here once disagreed with it by the seconds
        # between them; undated entries ship no age at all, same as
        # the Tavily path)
        out.append({"title": title, "url": link, "published": pub,
                    "source": source})
        if len(out) >= max_results:
            break
    return out


# --------------------------------------------------------------------------- #
# redirector resolution — an engine's LINK is not always the article's url     #
# --------------------------------------------------------------------------- #
# Google News RSS answers with news.google.com/rss/articles/<blob> links whose
# target is computed CLIENT-SIDE (a stdlib GET lands on a 610KB JS shell whose
# text is the two words "Google News" — fetch_content reads nothing, and a
# "latest" ask degrades to no answer). Bing News RSS answers with
# bing.com/news/apiclick.aspx links that 302 to the real article, which urllib
# follows — but the url the SEARCH ships still names bing.com, so the
# cross-reference's host dedupe sees every hit on one host and the fetch list
# collapses. Resolving the redirector HERE — at search time, once — fixes both:
# the hit's url names the real article's host, and fetch_content reads the
# article directly. Bounded: one hop, the polite timeout, the same identity
# headers as every other request; an unresolvable redirector leaves the hit's
# url as it came (the fetch will fail honestly downstream, never a fabricated
# one).

_SHELL_HOSTS = ("news.google.com", "bing.com")   # links that redirect:
# news.google.com resolves client-side (a JS shell); bing.com's
# news apiclick answers a 302 whose Location is the article — urllib
# follows it, and the url= QUERY param names the same article up front


def _resolve_redirector(url: str, cfg) -> str:
    """One link's REAL url. Two redirector shapes:
    bing.com/news/apiclick.aspx — the target rides the url= query
    param, and following the redirect lands on the article; both are
    read, the param first (no network round-trip for the same fact).
    news.google.com/rss/articles/<blob> — the target is computed
    client-side; one redirect-follow is tried (the rare case it
    answers a plain Location), and when it does not resolve, the
    original url stands — the fetch will fail honestly downstream,
    never a fabricated target here."""
    parts = urllib.parse.urlsplit(url)
    host = parts.netloc.lower()
    is_bing = host == "www.bing.com" or host.endswith(".bing.com")
    is_shell = any(host == h or host.endswith("." + h)
                   for h in _SHELL_HOSTS)
    if not (is_bing or is_shell):
        return url                       # a direct article url: as-is
    if is_bing and "apiclick" in url:
        # the article rides the url= param, urlencoded, verbatim
        for key, value in urllib.parse.parse_qsl(parts.query):
            if key == "url" and value.startswith(("http://", "https://")):
                return value
    try:
        req = urllib.request.Request(url, headers=_request_headers(cfg))
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
            landed = urllib.parse.urlsplit(resp.url).netloc.lower()
            if landed and landed != host and \
                    not landed.endswith("." + host):
                return resp.url        # the redirect left the shell: real
    except (OSError, urllib.error.URLError, ValueError):
        pass                           # unresolvable: keep the original url
    return url


def _news_rss_bing(cfg, query: str, days: int,
                   max_results: int) -> list[dict]:
    """The news chain's SECOND engine: Bing News RSS. Dated by
    construction like Google's, one endpoint, and its apiclick.aspx
    links resolve to the real article (the target rides the url=
    query param) — resolved at search time so the hit's url names
    the article's host, not bing.com's (the cross-reference's host
    dedupe treats bing-hosted links as one site and collapses the
    fetch list). The market set (setmkt/setlang) rides the config's
    edition triple — the same region discipline every other engine
    follows, as data.

    Bing News AND-matches keywords strictly: a natural-language
    phrasing ('what is the latest stable python version') returns
    NOTHING where its content terms ('python version') return
    current, dated articles. So this engine searches the query's
    CONTENT TERMS, and when a term set answers nothing it retries
    with the last term dropped — the ladder's floor is two terms,
    where a one-word 'python' query is broad enough to drown the
    answer in noise. The pubDate filter is the SAME window the
    Google fallback and the Tavily primary use — one clock, every
    engine."""
    from lava.utils import content_terms
    terms = sorted(content_terms(query)) or query.split()
    ladder: list[str] = []
    while len(terms) >= 2:               # the floor: never one term
        ladder.append(" ".join(terms))
        terms = terms[:-1]                # drop the last term, retry
    seen: set[str] = set()
    out: list[dict] = []
    for attempt in ladder:
        # Bing's market set is the interface language-REGION pair —
        # the config's hl already names both (en-US), so it IS the
        # market; setlang carries the same string. The edition triple's
        # gl/ceid stay Google's own parameters, not this engine's.
        url = (cfg.bing_news_url + "?" +
               urllib.parse.urlencode({"q": attempt, "format": "rss",
                                       "setmkt": cfg.search_news_hl
                                       or "en-US",
                                       "setlang":
                                           cfg.search_news_hl or "en-US"}))
        try:
            data, _ctype = _http_get(url, cfg)
        except (OSError, urllib.error.URLError):
            continue                      # ladder rung unreachable: next
        try:
            root = ElementTree.fromstring(data)
        except ElementTree.ParseError:
            continue
        now = time.time()
        for item in root.iter("item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if not title or not link:
                continue
            ts = _parse_date(pub)
            if days and ts and (now - ts) > days * 86400:
                continue
            link = _resolve_redirector(link, cfg)
            if link in seen:
                continue                  # a rerun of the same article
            seen.add(link)
            out.append({"title": title, "url": link, "published": pub})
            if len(out) >= max_results:
                return out
        if len(out) >= 3:
            return out                    # this rung answered well: stop
    return out


def _any_topical(results: list[dict], query: str) -> bool:
    """Does any hit's TITLE speak at least two of the question's own
    terms? One shared word is the SUBJECT (every python headline
    matches a python question); two is the ask's own vocabulary —
    'version', 'stable' — the topical vote that separates the answer's
    page from a same-subject noise story."""
    from lava.utils import content_terms
    q_terms = content_terms(query)
    if not q_terms:
        return True                     # no vocabulary to vote with: all on
    for hit in results:
        if len(content_terms(str(hit.get("title") or "")) & q_terms) >= 2:
            return True
    return False


def _is_ddg_anomaly(raw: str) -> bool:
    """DuckDuckGo's anomaly page says itself: the body that carries no
    result anchors but does carry an anomaly marker is a bot wall, not
    a 'no results' answer. Returning it as zero results would say
    'nothing found about this' — a lie the answer can build on; saying
    'engine unavailable' hands the query to the next engine in the
    chain, which is the truth."""
    if "result__a" in raw:
        return False                    # real results: not an anomaly
    return "anomaly" in raw.lower() or "challenge-form" in raw.lower()


def _looks_like_shell(raw: str) -> bool:
    """A client-side-redirector page: the bytes are there (often
    megabytes) but the BODY is script — the readable text lives behind
    javascript this fetch does not run. The signature: the script tags
    hold nearly everything, and the page's own markers name a shell
    (c-wiz, the splash ui, a bare boot meta). Used only beside a
    near-empty text extraction, never alone — a legitimately small page
    with no scripts is a small page, not a shell."""
    scripts = sum(len(m) for m in re.findall(r"<script\b.*?</script>",
                                             raw, re.S | re.I))
    if scripts and scripts * 2 > len(raw):
        return True                     # the body IS script
    return bool(re.search(r"<c-wiz\b", raw) or
                re.search(r'(?i)dotsplashui|client-side redirect', raw))


def _any_fetchable(results: list[dict]) -> bool:
    """Does the hit list carry at least one link a stdlib fetch can
    READ? A news.google.com redirector is not one: the target is
    computed client-side, and fetch_content lands on a JS shell whose
    text is two words. Bing's apiclick IS one: the article rides the
    url= param (resolved at search time, no fetch needed). A list of
    only shells is a list of leads that cannot be corroborated — the
    chain moves on."""
    for hit in results:
        url = str(hit.get("url", ""))
        host = urllib.parse.urlsplit(url).netloc.lower()
        if not host:
            continue
        if host == "www.bing.com" or host.endswith(".bing.com"):
            return True                 # apiclick: resolved by the caller
        if any(host == h or host.endswith("." + h) for h in
               ("news.google.com",)):
            continue                    # a JS shell: unfetchable
        return True
    return False


def _resolve_shells(results: list[dict], cfg, query: str) -> list[dict]:
    """The Google News hits that came back as redirector shells: try the
    one-hop redirect resolution first (the rare case the shell answers
    a plain Location), and when it does not resolve, DROP the hit —
    replacing it would need a fabricated url, and keeping it hands
    fetch_content a shell it cannot read. The list that leaves here
    carries only links the fetch can actually open; an emptied list
    says 'this engine gave nothing fetchable', which the caller and
    the composer both treat honestly."""
    out: list[dict] = []
    for hit in results:
        url = str(hit.get("url", ""))
        host = urllib.parse.urlsplit(url).netloc.lower()
        if any(host == h or host.endswith("." + h) for h in _SHELL_HOSTS):
            resolved = _resolve_redirector(url, cfg)
            if resolved != url:
                hit = {**hit, "url": resolved}
            else:
                continue                # unresolvable shell: dropped
        out.append(hit)
    return out


def _prioritize_recent(results: list[dict]) -> list[dict]:
    """Recent sources first: dated results sort newest-first, undated
    ones sink to the end (a source that won't say when it was published
    is the least verifiable thing in the list). Parseable dates are
    normalized to ISO dates so every consumer downstream (citations,
    the composer) reads one format — and each dated hit carries its
    computed ``age_days`` (rule 5: the age ships as data, computed
    against the clock where the date was parsed, never re-derived from
    the year string downstream). The raw ``published_ts`` epoch does
    NOT ship on a hit — an epoch float is render noise the model would
    have to arithmetic on (the one thing the discipline forbids);
    ``published`` + ``age_days`` say everything the window needs. A
    fetched PAGE keeps its ts — the deterministic composer reads it in
    Python, where the arithmetic belongs."""
    def key(hit: dict):
        ts = _attach_age(hit, hit.get("published"))
        if ts:
            hit["published"] = _fmt_date(ts)
        hit.pop("published_ts", None)   # the epoch stays out of the
        return (-(ts or 0.0),)           # window: noise, not evidence
    return sorted(results, key=key)


def _drop_weak(results: list[dict], cfg) -> tuple[list[dict], int]:
    """User-generated content is not a source for facts: a social post
    quoting a price is a rumor with a screenshot. When the same result
    set also carries editorial or official pages, the social hits are
    dropped (the hosts are settings.yaml's ``search.weak_hosts`` —
    data, edited there). When they are ALL there is, they stay —
    degraded, honest, never an empty result set pretending the engines
    had nothing."""
    weak = tuple(getattr(cfg, "search_weak_hosts", ()) or ())
    if not weak:
        return results, 0
    strong: list[dict] = []
    dropped = 0
    for hit in results:
        host = (urllib.parse.urlparse(str(hit.get("url") or ""))
                .hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        if any(host == w or host.endswith("." + w) for w in weak):
            dropped += 1
            continue
        strong.append(hit)
    return (strong, dropped) if strong else (results, 0)


def _now_stamp() -> str:
    """The host's local clock at the moment the search ran — shipped in
    the result as ``now``: the one "now" the turn can date its answer
    with, on the wire with the evidence rather than only in the system
    prompt (a search that took seconds still names the second it
    happened)."""
    return datetime.datetime.now().astimezone().strftime(
        "%Y-%m-%d %H:%M %Z").strip()


def _primary_url_re() -> re.Pattern:
    """The issuing-body url signals (settings.yaml's
    ``triage.primary_url_patterns`` — the same data agent.py's rule 3
    scores with), as one compiled alternation. Empty vocabulary
    matches nothing."""
    patterns = [str(p).strip()
                for p in (settings().get("triage", {})
                          .get("primary_url_patterns") or [])
                if str(p).strip()]
    return (re.compile("|".join(patterns), re.I) if patterns
            else re.compile(r"(?!)"))


def _subject_terms(query: str) -> set[str]:
    """The query's SUBJECT — its first two content words in the order
    spoken ("gcash mynt stock ipo pse" → {gcash, mynt}): the entity the
    ask is ABOUT. A page whose TITLE carries the subject is the ask's
    page; one that matches only the generic tail (ipo, pse, price) is
    as likely a competitor's story that mentions the words."""
    words = re.findall(r"[a-z0-9]+", (query or "").lower())
    from lava.utils import STOPWORDS
    return {w for w in [w for w in words
                        if w not in STOPWORDS and len(w) > 2][:2]}


def _verify_leads(results: list[dict], cfg, ctx, query: str,
                  max_fetch: int = 3) -> tuple[list[dict], str | None]:
    """NEVER content with a snippet: the top leads are FETCHED and their
    page text GREPPED against the query's own vocabulary, in-call,
    before the result ships. The first page whose text carries the
    topical vote (two of the query's content terms — its own words,
    not the subject alone — or the one term a one-word query has)
    WINS: ``verified: true`` plus the matched terms ride that hit, and
    its text is the evidence the model answers from. A lead whose page
    was read and did NOT carry the vote says so (``verified: false``)
    — the model sees the pass-over as data, not as silence. Fetches
    are bounded (``max_fetch`` pages, short timeouts) and errors stay
    data on the hit (a page that would not read is an observation,
    never an exception).

    The WALK is quality-ordered, not rank-ordered: the issuing body's
    own page (a primary_url_patterns match) gets first claim, then
    pages whose TITLE carries the query's subject, then everything
    else — weak hosts last. The engines rank a competitor's story that
    mentions the words above the issuer's own release, and a
    verification that followed raw rank would crown the wrong page as
    the answer's evidence."""
    q_terms = content_terms(query)
    if not q_terms or not results:
        return results, None
    needed = 2 if len(q_terms) >= 2 else 1
    subject = _subject_terms(query)
    primary = _primary_url_re()
    weak = tuple(getattr(cfg, "search_weak_hosts", ()) or ())

    def host_of(url: str) -> str:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        return host[4:] if host.startswith("www.") else host

    def walk_key(index: int) -> tuple:
        hit = results[index]
        url = str(hit.get("url") or "")
        host = host_of(url)
        title_terms = content_terms(str(hit.get("title") or ""))
        return (
            0 if primary.search(url) else 1,          # the issuer first
            0 if title_terms & subject else 1,        # the ask's own page
            1 if any(host == w or host.endswith("." + w)
                     for w in weak) else 0,           # weak hosts last
            index,                                    # the engines' rank
        )

    verified_url: str | None = None
    fetched = 0
    for index in sorted(range(len(results)), key=walk_key):
        if verified_url is not None or fetched >= max_fetch:
            break
        fetched += 1
        hit = results[index]
        page = _fetch_page(str(hit.get("url")), cfg, ctx,
                           timeout=min(_TIMEOUT_S, 8))
        if page.get("text"):
            page["text"] = page["text"][:_PREFETCH_TEXT]
        hit["page"] = page
        matched = q_terms & content_terms(page.get("text") or "")
        hit["verified"] = len(matched) >= needed
        hit["matched_terms"] = sorted(matched)[:8]
        if hit["verified"]:
            verified_url = str(hit.get("url"))
    return results, verified_url


def _drop_excluded(results: list[dict], cfg) -> tuple[list[dict], int]:
    """The BANNED list (``search.exclude_domains``): results from these
    hosts are dropped UNCONDITIONALLY — kept never, not even when they
    are all there is. weak_hosts is a preference (yielded when it is
    all there is); exclusion is a policy: the operator banned the
    domain, and an answer resting on a banned domain would break that
    word. Subdomains match; a leading www. is noise."""
    banned = tuple(getattr(cfg, "search_exclude_domains", ()) or ())
    if not banned:
        return results, 0
    kept: list[dict] = []
    dropped = 0
    for hit in results:
        host = (urllib.parse.urlparse(str(hit.get("url") or ""))
                .hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        if any(host == b or host.endswith("." + b) for b in banned):
            dropped += 1
            continue
        kept.append(hit)
    return kept, dropped


def _drop_older_than(results: list[dict],
                     days: int) -> tuple[list[dict], int, int]:
    """The news window as a HARD cutoff, not just a sort: a dated hit
    older than the window is dropped (the window was the ask — "this
    week" does not mean "plus three stale stragglers the engine threw
    in"). Undated hits stay (no metadata to filter on — the sort
    already sank them, and the answer labels them undated). One
    concession, the codebase's own: a cutoff that would empty the set
    keeps the stale hits instead — degraded and LABELED
    (``stale_kept``), never an empty result set pretending the engines
    had nothing. Returns (kept, dropped, kept_stale)."""
    kept: list[dict] = []
    dropped = 0
    for hit in results:
        age = hit.get("age_days")
        if age is not None and float(age) > float(days):
            dropped += 1
            continue
        kept.append(hit)
    if kept:
        stale_kept = sum(1 for h in kept
                         if h.get("age_days") is not None
                         and float(h["age_days"]) > float(days))
        return kept, dropped, stale_kept
    if not dropped:
        return results, 0, 0          # nothing was over the window
    return results, 0, len(results)   # all stale: kept and labeled


def _run_search(args: dict, ctx: ToolContext) -> ToolResult:
    query = str(args["query"]).strip()
    if not query:
        return ToolResult("search", False, {"error": "empty query"},
                          "empty query")
    engine = args["engine"]                  # web | news
    max_results = int(args["max_results"])
    cfg = _cfg(ctx)
    provider = "duckduckgo"
    results: list[dict] = []
    # --- primary: Tavily (both topics) -------------------------------- #
    if cfg.tavily_key:
        try:
            results = _tavily_search(
                cfg, query,
                topic="news" if engine == "news" else "general",
                depth=args["depth"], time_range=_time_range_for(args),
                max_results=max_results)
            provider = "tavily"
        except (OSError, urllib.error.URLError, ValueError) as exc:
            log.warning("Tavily failed (%s); falling back to DuckDuckGo",
                        exc)
    # --- fallback chain: DuckDuckGo / Google News RSS / Bing News RSS ---- #
    # A chain, not a single fallback: an engine that answers with NOTHING
    # USABLE (DuckDuckGo's anomaly wall, a Google News feed whose links are
    # all JS-shell redirectors no stdlib fetch can read) is not an answer —
    # the query moves to the next engine, whose links fetch. The chain is
    # engine-specific (news: Google then Bing; web: DuckDuckGo, alone —
    # the undated web engines have no second RSS-shaped fallback).
    window = _news_window_days(args)
    expanded = False
    try:
        if provider != "tavily":
            if engine == "news":
                results = _news_rss(cfg, query, window, max_results)
                provider = "google-news-rss"
                if results and not _any_fetchable(results):
                    # Google answered, but every link is a JS-shell
                    # redirector the fetch cannot read — a three-hit
                    # list of shells is NO usable answer, and Bing keeps
                    # one on the board. (An EMPTY Google feed stays
                    # Google's: it answered, there was nothing for the
                    # query — that is a result, not an engine failure.)
                    log.warning("Google News links unfetchable; trying Bing")
                    bing = _news_rss_bing(cfg, query, window, max_results)
                    if bing:
                        results, provider = bing, "bing-news-rss"
                # the topical floor: a result list whose NO hit carries
                # at least two of the question's own terms in its title
                # is the engines' indexes having nothing on-topic in
                # the window (a python-snake story is a 'python' match
                # — one term, the subject, shared with every python
                # headline; the ask's OWN words, 'version', 'stable',
                # are the topical vote) — one retry with the window
                # expanded to the month, the oldest evidence rule 5
                # labels rather than hides. Marked in the data; one
                # retry only — a second would be the same engines and
                # the same terms.
                if results and window < _RANGE_DAYS["month"] and \
                        not _any_topical(results, query):
                    wider = _news_rss(cfg, query, _RANGE_DAYS["month"],
                                      max_results)
                    if _any_topical(wider, query):
                        results, expanded = wider, True
                        provider = "google-news-rss"
                        log.warning(
                            "news window %dd carried nothing topical; "
                            "retried at %dd, stale evidence will be "
                            "labeled", window, _RANGE_DAYS["month"])
            else:
                results = _ddg_web(cfg, query, max_results)
                provider = "duckduckgo"
    except (OSError, urllib.error.URLError, WebUnavailable) as exc:
        return ToolResult("search", False,
                          {"error": f"search unavailable: {exc}",
                           "offline": True},
                          "search unavailable (offline?)")
    # Google News shells resolved: a hit whose url names news.google.com
    # carries the source hint instead (the article's OWN site — the hit
    # stays fetchable, the cross-reference keeps its second HOST, and the
    # 'source' names the publisher)
    if provider == "google-news-rss":
        results = _resolve_shells(results, cfg, query)
    results = _prioritize_recent(results)
    results, dropped_excluded = _drop_excluded(results, cfg)
    results, dropped_weak = _drop_weak(results, cfg)
    # the news window as a HARD metadata cutoff: dated hits older than
    # the window are dropped (the expanded-window retry's wider window
    # is the one enforced — its hits were accepted as labeled-stale
    # evidence, not cut). Undated hits cannot trip it.
    dropped_stale = stale_kept = 0
    if engine == "news" and results:
        effective_window = _RANGE_DAYS["month"] if expanded else window
        results, dropped_stale, stale_kept = _drop_older_than(
            results, effective_window)
    # VERIFY, never content: the leads are fetched and grepped against
    # the query's own terms in-call (the first page that carries the
    # vote wins; failures are data on the hit). Opt-out stays (a
    # leads-only search passes prefetch=0) — the tool's default is on.
    prefetched: str | None = None
    try:
        want_verify = int(args.get("prefetch") or 0) >= 1
    except (TypeError, ValueError):
        want_verify = False
    if want_verify and results:
        results, prefetched = _verify_leads(results, cfg, ctx, query)
    data: dict = {"engine": engine, "query": query, "provider": provider,
                  "results": results, "now": _now_stamp()}
    if expanded:
        # the data the composer needs to label the concession: these
        # hits came from the EXPANDED window (nothing was in the fresh
        # one) — rule 5's staleness labeling reads the ages, and the
        # 'window' field says why they are all older than the ask
        data["window"] = "month-expanded"
    summary = (f"{engine} via {provider}: {len(results)} result(s) "
               f"for '{query}'")
    if dropped_weak:
        data["dropped_weak"] = dropped_weak
        summary += f", {dropped_weak} social result(s) dropped"
    if dropped_excluded:
        data["dropped_excluded"] = dropped_excluded
        summary += f", {dropped_excluded} excluded-domain result(s) dropped"
    if dropped_stale:
        data["dropped_stale"] = dropped_stale
        summary += f", {dropped_stale} over-window result(s) dropped"
    if stale_kept:
        data["stale_kept"] = stale_kept
        summary += f", {stale_kept} stale kept (window empty) — labeled"
    if prefetched:
        data["prefetched"] = prefetched
        data["verified"] = prefetched
        host = (urllib.parse.urlparse(prefetched).hostname or "")
        summary += f", verified on-page at {host}"
    elif want_verify and results:
        data["verified"] = None
        summary += ", NO lead verified on-page — answer only from what " \
                   "the leads state, or fetch explicitly"
    return ToolResult("search", True, data, summary=summary)


# --------------------------------------------------------------------------- #
# fetch_content                                                                #
# --------------------------------------------------------------------------- #

def _fetch_page(url: str, cfg, ctx, *, extract_media: bool = False,
                timeout: int | None = None) -> dict:
    """One page fetched and parsed — the body of ``fetch_content`` AND
    the search tool's prefetch (the top lead read in the same call).
    Errors come back as DATA (``{"error": ...}``), never raised: a
    prefetch failure is an observation the turn works around, not an
    exception to survive."""
    try:
        data, ctype = (_http_get(url, cfg) if timeout is None
                       else _http_get(url, cfg, timeout=timeout))
    except urllib.error.HTTPError as exc:
        return {"url": url, "error": f"HTTP {exc.code} {exc.reason}"}
    except (OSError, urllib.error.URLError) as exc:
        return {"url": url, "error": f"fetch failed: {exc}",
                "offline": True}
    page: dict = {"url": url, "content_type": ctype.split(";")[0],
                  "bytes": len(data)}
    pdf = "pdf" in ctype.lower() or url.lower().endswith(".pdf") or \
        data[:4] == b"%PDF"
    if pdf and data[:4] == b"%PDF":
        try:
            read = pdfmod.read_pdf(_tmp_pdf(data))
            page["kind"] = "pdf"
            page["pages"] = len(read.pages)
            page["text"] = read.text[:_MAX_INLINE_TEXT]
            page["truncated"] = len(read.text) > _MAX_INLINE_TEXT
        except pdfmod.PDFError as exc:
            page["error"] = str(exc)
    elif "html" in ctype.lower() or data[:1] in (b"<", b""):
        raw = data.decode("utf-8", "replace")
        text, links, images, videos = html_text(raw)
        page["kind"] = "html"
        page["title"] = _title(raw)
        # the page's OWN publication date — evidence the snippet can't
        # give (a headline can be recent while the article is stale, or
        # vice versa; the page's date is the date that counts) — plus
        # the age that date has earned against the host clock, attached
        # HERE (rule 5: the age is computed where the date was read,
        # and the observation carries it as data)
        page["published"] = _page_date(raw)
        ts = _attach_age(page, page["published"])
        page["text"] = text[:_MAX_INLINE_TEXT]
        page["truncated"] = len(text) > _MAX_INLINE_TEXT
        page["links"] = links[:60]
        page["images"] = images[:60]
        page["videos"] = videos[:30]
        if extract_media:
            page["saved_images"] = _save_images(images, url, ctx, cfg)
        if ts:
            page["age"] = age_words(ts)   # the words, for the trace line
        # the JS shell: megabytes fetched, no readable text inside. A
        # page that carries its own body as SCRIPT (a client-side
        # redirector — news.google.com's article links) is not a
        # readable page, and reporting it as a fetched success buries
        # the failure one step late: the composer would quote an empty
        # page. Say it HERE — the observation is 'unreadable', and the
        # turn's answer falls back to what it can honestly do.
        if len(text) < _MIN_PAGE_TEXT and _looks_like_shell(raw):
            page["kind"] = "shell"
            page["note"] = ("client-side redirector: the page's content "
                            "is computed by javascript, which this fetch "
                            "does not run — no readable text")
    else:
        page["kind"] = "binary"
        page["note"] = ("binary content — not text; save it via bash if "
                        "the bytes matter")
    return page


def _run_fetch_content(args: dict, ctx: ToolContext) -> ToolResult:
    url = str(args["url"]).strip()
    if not url:
        return ToolResult("fetch_content", False, {"error": "url required"},
                          "url required")
    if not re.match(r"^https?://", url):
        return ToolResult("fetch_content", False,
                          {"error": "only http(s) urls are fetched"},
                          "only http(s) urls")
    cfg = _cfg(ctx)
    page = _fetch_page(url, cfg, ctx,
                       extract_media=bool(args["extract_media"]))
    if page.get("error") and page.get("kind") is None:
        return ToolResult("fetch_content", False, page,
                          page["error"][:80])
    url = page["url"]
    summary = f"{url.split('/')[2]}: {page.get('kind')}, " \
              f"{page.get('bytes', 0):,} bytes"
    if page.get("published_ts"):
        # the trace line says the date AND the age — staleness visible
        # in the UI the moment the fetch lands, not after the answer
        summary += (f", published {page['published']} "
                   f"({page['age']})")
    return ToolResult("fetch_content", True, page, summary=summary)


def _title(raw: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.S | re.I)
    return re.sub(r"\s+", " ", unescape(m.group(1))).strip() if m else ""


def _ld_dates(node, depth: int = 0):
    """datePublished values inside a JSON-LD node (any nesting shape:
    a bare object, a list of them, @graph) — bounded depth so a
    pathological page can't walk forever."""
    if depth > 4:
        return
    if isinstance(node, list):
        for item in node:
            yield from _ld_dates(item, depth + 1)
        return
    if isinstance(node, dict):
        value = node.get("datePublished")
        if value:
            yield str(value)
        for item in node.values():
            yield from _ld_dates(item, depth + 1)


def _page_date(raw: str) -> str:
    """The page's OWN publication date, ISO, or "" — the recency
    discipline's rule 2 (see lava.agent._web_answer): the date is read
    on the page itself, never assumed from a search snippet. Structured
    signals only, most explicit first — JSON-LD's datePublished, the
    published-time/date meta tags (any attribute order), then the
    first <time datetime>. A date that doesn't parse is no date (never
    a wrong one); a page that shows none is UNDATED, and the composer
    marks it so instead of dressing it up as current."""
    candidates: list[str] = []
    # 1. JSON-LD — the structured truth when the page states it
    for m in re.finditer(
            r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>'
            r"(.*?)</script>", raw, re.S | re.I):
        try:
            data = json.loads(m.group(1))
        except ValueError:
            continue
        candidates.extend(_ld_dates(data))
    # 2. the meta tags — article:published_time first in practice
    for m in re.finditer(r"<meta\b[^>]*>", raw, re.I):
        tag = m.group(0)
        key = re.search(
            r'(?:property|name|itemprop)=["\']([^"\']+)["\']', tag, re.I)
        value = re.search(r'content=["\']([^"\']+)["\']', tag, re.I)
        if not key or not value:
            continue
        if key.group(1).lower() in (
                "article:published_time", "og:article:published_time",
                "date", "dc.date", "dc.date.issued", "datepublished",
                "pubdate", "parsely-pub-date", "sailthru.date"):
            candidates.append(value.group(1))
    # 3. the first machine-readable <time> on the page
    candidates.extend(m.group(1) for m in re.finditer(
        r'<time\b[^>]*datetime=["\']([^"\']+)["\']', raw, re.I))
    for candidate in candidates:
        ts = _parse_date(candidate)
        if ts:
            return _fmt_date(ts)
    return ""


def _tmp_pdf(data: bytes) -> Path:
    """A fetched PDF lands on disk so the reader can stream it (and so
    bash/pandoc can touch the same file later if needed)."""
    import hashlib
    import tempfile
    digest = hashlib.sha256(data).hexdigest()[:12]
    dest = Path(tempfile.gettempdir()) / f"lava-fetch-{digest}.pdf"
    dest.write_bytes(data)
    return dest


def _save_images(images: list[str], page_url: str, ctx: ToolContext,
                 cfg) -> list[str]:
    """extract_media: pull images to disk (bounded, best effort),
    carrying the same request identity every fetch does."""
    saved: list[str] = []
    dest_dir = ctx.workspace / "media" / "fetched"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src in images[:10]:
        absolute = urllib.parse.urljoin(page_url, src)
        if not re.match(r"^https?://", absolute):
            continue
        try:
            data, ctype = _http_get(absolute, cfg, max_bytes=8 << 20)
        except (OSError, urllib.error.URLError):
            continue
        ext = "png" if "png" in ctype.lower() else "jpg"
        name = re.sub(r"[^A-Za-z0-9._-]+", "_",
                     urllib.parse.urlsplit(absolute).path.split("/")[-1]
                     or f"image{len(saved)}")[-60:]
        if "." not in name:
            name = f"{name}.{ext}"
        dest = dest_dir / name
        n = 2
        while dest.exists():
            dest = dest_dir / f"{dest.stem}-{n}{dest.suffix}"
            n += 1
        dest.write_bytes(data)
        saved.append(str(dest))
    return saved


# --------------------------------------------------------------------------- #
# registration                                                                 #
# --------------------------------------------------------------------------- #

def register(registry) -> None:
    registry.register(Tool(
        "search", "web (undated) or news (dated) search — Tavily primary, "
        "DuckDuckGo / Google News RSS fallback. The result carries `now` "
        "(the host's local date and time when the search ran) — date "
        "time-sensitive QUERIES with it too (a price, version or score "
        "ask reads the clock line and puts the current date in the "
        "query text). Leads are VERIFIED in-call by default: the top "
        "pages are fetched and grepped against your query's terms; "
        "answer from the hit marked `verified: true` — one that says "
        "`verified: false` was read and did NOT contain them", [
            Param("query", "string", True, None, "what to search for"),
            Param("engine", "string", False, "web", "web | news"),
            Param("depth", "string", False, "basic",
                  "search depth: basic (default) | advanced (complex "
                  "queries only — slower)"),
            Param("time_range", "string", False, None,
                  "news: day | week | month (default: week)"),
            Param("days", "integer", False, None,
                  "news: drop results older than N days (legacy; "
                  "time_range wins)"),
            Param("max_results", "integer", False, 8, None),
            Param("prefetch", "integer", False, 1,
                  "verify the leads on-page inside this same call (1 = "
                  "on, the default): the top pages are fetched and "
                  "grepped against the query's terms, the first page "
                  "that carries them ships its text as `page` with "
                  "`verified: true`. Pass 0 only when you want the "
                  "bare lead list without any page reads"),
        ], _run_search, group="web"))
    registry.register(Tool(
        "fetch_content", "grab a page's text, images, and video links "
        "(PDFs handled)", [
            Param("url", "string", True, None, "the page to fetch"),
            Param("extract_media", "boolean", False, False,
                  "also download the page's images to disk"),
        ], _run_fetch_content, group="web"))
