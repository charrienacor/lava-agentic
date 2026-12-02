"""Web tools: search and fetch_content.

``tools-plan.txt``: ``search`` is web (undated) or news (dated) search;
``fetch_content`` grabs "a page's text, images, and video links", with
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

Same rules as the rest of the appliance: stdlib only (urllib), a
browser-y User-Agent, a polite timeout, and HARD FAILURE when the
network is unreachable — offline the tool says "no network" instead of
hanging the turn or faking results.
"""

from __future__ import annotations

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
from lava.utils import get_logger

log = get_logger("lava.tools.web")

_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
_TIMEOUT_S = 15
_MAX_FETCH_BYTES = 5 << 20           # 5 MiB: text pages, not video files
_MAX_INLINE_TEXT = 20_000            # inline page-text cap


class WebUnavailable(ValueError):
    """Offline / blocked: the tool ran and could not reach the network."""


def _http_get(url: str, *, timeout: int = _TIMEOUT_S,
              max_bytes: int = _MAX_FETCH_BYTES) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers={
        "User-Agent": _UA,
        "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })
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
    """The fallback for general search: DuckDuckGo's HTML endpoint."""
    url = cfg.ddg_url + "?" + urllib.parse.urlencode(
        {"q": query, "kl": "us-en"})
    raw = _http_get(url)[0].decode("utf-8", "replace")
    return _ddg_links(raw)[:max_results]


def _news_rss(cfg, query: str, days: int, max_results: int) -> list[dict]:
    """The fallback for news: Google News RSS, dated by construction."""
    url = (cfg.news_url + "?" +
           urllib.parse.urlencode({"q": query, "hl": "en-US",
                                   "gl": "US", "ceid": "US:en"}))
    data, _ctype = _http_get(url)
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
        out.append({"title": title, "url": link, "published": pub,
                    "source": source, "age_days": None if not ts else
                    round((now - ts) / 86400, 1)})
        if len(out) >= max_results:
            break
    return out


def _prioritize_recent(results: list[dict]) -> list[dict]:
    """Recent sources first: dated results sort newest-first, undated
    ones sink to the end (a source that won't say when it was published
    is the least verifiable thing in the list). Parseable dates are
    normalized to ISO dates so every consumer downstream (citations,
    the composer) reads one format."""
    def key(hit: dict):
        ts = _parse_date(hit.get("published"))
        hit["published_ts"] = ts
        if ts:
            hit["published"] = _fmt_date(ts)
        return (-(ts or 0.0),)
    return sorted(results, key=key)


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
    # --- fallback: DuckDuckGo / Google News RSS ----------------------- #
    try:
        if provider != "tavily":
            if engine == "news":
                results = _news_rss(cfg, query, int(args["days"] or 0),
                                    max_results)
            else:
                results = _ddg_web(cfg, query, max_results)
                provider = "duckduckgo"
    except (OSError, urllib.error.URLError) as exc:
        return ToolResult("search", False,
                          {"error": f"search unavailable: {exc}",
                           "offline": True},
                          "search unavailable (offline?)")
    results = _prioritize_recent(results)
    return ToolResult(
        "search", True,
        {"engine": engine, "query": query, "provider": provider,
         "results": results},
        summary=f"{engine} via {provider}: {len(results)} result(s) "
                f"for '{query}'")


# --------------------------------------------------------------------------- #
# fetch_content                                                                #
# --------------------------------------------------------------------------- #

def _run_fetch_content(args: dict, ctx: ToolContext) -> ToolResult:
    url = str(args["url"]).strip()
    if not url:
        return ToolResult("fetch_content", False, {"error": "url required"},
                          "url required")
    if not re.match(r"^https?://", url):
        return ToolResult("fetch_content", False,
                          {"error": "only http(s) urls are fetched"},
                          "only http(s) urls")
    try:
        data, ctype = _http_get(url)
    except urllib.error.HTTPError as exc:
        return ToolResult("fetch_content", False,
                          {"error": f"HTTP {exc.code} {exc.reason}"},
                          f"HTTP {exc.code}")
    except (OSError, urllib.error.URLError) as exc:
        return ToolResult("fetch_content", False,
                          {"error": f"fetch failed: {exc}", "offline": True},
                          "fetch failed (offline?)")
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
        # vice versa; the page's date is the date that counts)
        page["published"] = _page_date(raw)
        page["text"] = text[:_MAX_INLINE_TEXT]
        page["truncated"] = len(text) > _MAX_INLINE_TEXT
        page["links"] = links[:60]
        page["images"] = images[:60]
        page["videos"] = videos[:30]
        if args["extract_media"]:
            page["saved_images"] = _save_images(images, url, ctx)
    else:
        page["kind"] = "binary"
        page["note"] = ("binary content — not text; save it via bash if "
                        "the bytes matter")
    return ToolResult("fetch_content", True, page,
                      summary=f"{url.split('/')[2]}: {page.get('kind')}, "
                              f"{len(data):,} bytes")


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


def _save_images(images: list[str], page_url: str, ctx: ToolContext) -> list[str]:
    """extract_media: pull images to disk (bounded, best effort)."""
    saved: list[str] = []
    dest_dir = ctx.workspace / "media" / "fetched"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src in images[:10]:
        absolute = urllib.parse.urljoin(page_url, src)
        if not re.match(r"^https?://", absolute):
            continue
        try:
            data, ctype = _http_get(absolute, max_bytes=8 << 20)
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
        "DuckDuckGo / Google News RSS fallback", [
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
        ], _run_search, group="web"))
    registry.register(Tool(
        "fetch_content", "grab a page's text, images, and video links "
        "(PDFs handled)", [
            Param("url", "string", True, None, "the page to fetch"),
            Param("extract_media", "boolean", False, False,
                  "also download the page's images to disk"),
        ], _run_fetch_content, group="web"))
