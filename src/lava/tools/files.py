"""File operations: read_file, write_file, edit_file, grep, search_document,
send_file, view_image.

Seven tools — three read shapes (whole text with tables for PDF/markdown
and embedded-image extraction, a regex sweep across a directory tree, a
pattern/context search inside ONE document), two writers (a full write,
a precise find-and-replace with dry-run preview), the delivery tool that
ships a file to the remote client (a browser download offer, a base64
inline payload, or an HTTP POST when a remote endpoint is configured),
and the agent's eyes (view_image — one image, one ask, the vision model
chain; the extract→analyze pair with read_file's images mode).

Path discipline: relative paths resolve inside the turn's workspace
(lava's data dir), absolute paths pass through — bash is the
documented escape hatch, the file tools stay predictable. Nothing here
deletes (that is bash's job, deliberately not duplicated).

The read tools (read_file, grep, search_document, send_file) resolve
ONE more root: the chat's corpus dir — an indexed source ("policy.pdf",
the names the Sources panel and the system prompt list) is addressable
by its bare name without knowing where uploads land. The workspace
wins a name collision; the writers (write_file, edit_file) never touch
the corpus — the index owns that tree, and an edit behind its back
would desync the chunks.
"""

from __future__ import annotations

import base64
import re
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from lava.config import load_prompts
from lava.defaults import IMAGE_EXTS
from lava.llm import LLMUnavailable
from lava.tools import pdf as pdfmod
from lava.tools import readers
from lava.tools import web
from lava.tools.registry import Param, Tool, ToolContext, ToolResult
from lava.utils import get_logger

log = get_logger("lava.tools.files")

_MAX_READ_CHARS = 60_000        # inline read cap; more -> result store
_GREP_MAX_FILES = 2_000         # a tree sweep stays bounded
_GREP_CTX_LINES = 2


def _resolve(ctx: ToolContext, path: str) -> Path:
    """A WRITER's path: workspace / absolute, nothing else (the corpus
    is the index's tree — writers stay out of it)."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (ctx.workspace / p)


def _corpus_dir(ctx: ToolContext) -> Path | None:
    """This chat's corpus dir — where ingested sources live — if it
    exists (ctx.corpus is the CorpusManager, see lava.corpus)."""
    corpus = getattr(ctx, "corpus", None)
    if corpus is None:
        return None
    try:
        d = corpus.corpus_dir_for(getattr(ctx, "chat_id", None))
    except Exception:                       # a stubbed corpus in tests
        return None
    return d if d.is_dir() else None


def _corpus_names(ctx: ToolContext, limit: int = 20) -> list[str]:
    """The addressable source names: readable files in the chat's
    corpus dir (disk is the truth for path resolution — the index's
    manifest can lag an in-flight ingest)."""
    d = _corpus_dir(ctx)
    if d is None:
        return []
    return sorted(p.name for p in d.iterdir()
                  if p.is_file() and not p.name.startswith(".")
                  and p.suffix.lower() in readers.INDEXABLE_EXTS)[:limit]


def _resolve_input(ctx: ToolContext, path: str) -> Path:
    """A READER's path: the writer's rules first (workspace, then
    absolute), then the chat's corpus dir — a bare source name the
    system prompt or Sources panel listed ("policy.pdf") finds the
    file wherever the upload landed. The workspace wins a collision."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    if (ctx.workspace / p).exists():
        return ctx.workspace / p
    d = _corpus_dir(ctx)
    if d is not None and (d / p).exists():
        return d / p
    return ctx.workspace / p


def _no_file_result(ctx: ToolContext, tool: str, p: Path,
                    raw: str) -> ToolResult:
    """The read tools' 'no such file' — but one the loop can act on:
    what path it got, the source names this chat CAN address, and the
    two right moves (a name as path, or local_search for retrieval).
    An empty or '.' path (the classic 'search the sources' guess, which
    rendered as a nameless 'no such file:') says so plainly."""
    raw = str(raw or "")
    names = _corpus_names(ctx)
    if not raw.strip() or raw.strip() in (".", "./"):
        msg = ("path was empty — name one document, or use local_search "
               "with a query for retrieval across all of them")
    else:
        msg = f"no such file: {raw}"
    data: dict[str, Any] = {"error": msg, "path": raw}
    summary = msg
    if names:
        listed = ", ".join(names)
        data["hint"] = (f"this chat's indexed sources (pass one as path): "
                        f"{listed}; local_search(query) retrieves across "
                        f"all of them")
        summary = f"{msg}. Indexed sources: {listed}"
    else:
        data["hint"] = "no sources indexed in this chat yet"
    return ToolResult(tool, False, data, summary[:400])


# --------------------------------------------------------------------------- #
# read_file                                                                    #
# --------------------------------------------------------------------------- #

def _read_text(p: Path, offset: int, limit: int) -> ToolResult:
    text = p.read_text("utf-8", "replace")
    total = len(text)
    out = text[offset:offset + limit] if limit else text[offset:]
    digest = out if len(out) <= _MAX_READ_CHARS else \
        out[:_MAX_READ_CHARS] + f"\n… [{len(out) - _MAX_READ_CHARS} more chars]"
    return ToolResult(
        "read_file", True,
        {"path": str(p), "chars": total, "offset": offset,
         "returned": len(out), "content": digest,
         "truncated": len(digest) < len(out)},
        summary=f"{p.name}: {len(out):,} of {total:,} chars",
    )


def _read_tables(p: Path, max_rows: int) -> ToolResult:
    """Tables mode: markdown pipe tables, or extracted PDF tables."""
    ext = p.suffix.lower()
    tables: list[dict] = []
    if ext == ".pdf":
        tables = pdfmod.pdf_tables(p)
    elif ext in (".md", ".markdown"):
        tables = _md_tables(p.read_text("utf-8", "replace"))
    else:
        # non-PDF/markdown: try the format router first (docx tables come
        # out as pipe rows), then fall back to sniffing pipe rows
        sections = readers.extract_sections(p)
        if sections.placeholder:
            return ToolResult("read_file", False,
                              {"error": sections.placeholder},
                              sections.placeholder)
        pipe = [ln for _a, t in sections.sections for ln in t.splitlines()
                if ln.lstrip().startswith("|")]
        tables = [{"page": 0, "rows": [ln.strip("|").split("|") for ln in pipe]}] \
            if pipe else []
    rows = [{"page": t.get("page", 0), "rows": t["rows"][:max_rows],
             "more_rows": max(0, len(t["rows"]) - max_rows)}
            for t in tables if t.get("rows")]
    return ToolResult(
        "read_file", True,
        {"path": str(p), "tables": rows,
         "note": "best-effort extraction (x-gap clustering) for PDFs" if ext == ".pdf" else ""},
        summary=f"{p.name}: {len(rows)} table(s)",
    )


def _md_tables(text: str) -> list[dict]:
    """Markdown pipe tables (the |---| separator marks one)."""
    tables: list[dict] = []
    rows: list[list[str]] = []
    for line in text.splitlines():
        s = line.strip()
        if re.fullmatch(r"\|?[\s:|-]+\|?", s) and "-" in s:
            continue                    # the separator row
        if s.startswith("|"):
            rows.append([c.strip() for c in s.strip("|").split("|")])
        elif rows:
            tables.append({"page": 0, "rows": rows})
            rows = []
    if rows:
        tables.append({"page": 0, "rows": rows})
    return tables


def _read_images(p: Path, ctx: ToolContext, out_dir: str | None) -> ToolResult:
    """Images mode: pull embedded images out to disk. A PDF carries
    its pictures as embedded objects; an office document is a zip
    archive with its media in a predictable folder (word/media/,
    ppt/media/, xl/media/), so the pictures come out with a plain
    zipfile walk — no office machinery. Extract → then analyze: what
    lands here is what view_image looks at."""
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        dest = Path(out_dir) if out_dir else ctx.workspace / "media" / p.stem
        saved = pdfmod.pdf_images(p, dest)
    elif suffix in (".docx", ".pptx", ".xlsx"):
        dest = Path(out_dir) if out_dir else ctx.workspace / "media" / p.stem
        try:
            saved = _zip_images(p, dest)
        except (zipfile.BadZipFile, OSError) as exc:
            return ToolResult("read_file", False,
                              {"error": f"{p.name}: {exc}"},
                              f"{p.name}: {exc}")
    else:
        return ToolResult("read_file", False,
                          {"error": "images mode supports PDFs and "
                                    "office documents (docx/pptx/xlsx); "
                                    "other files: images live on the web, "
                                    "use fetch_content"},
                          "images mode is PDF/office-only")
    return ToolResult(
        "read_file", True,
        {"path": str(p), "out_dir": str(dest),
         "images": [str(s) for s in saved],
         "count": len(saved)},
        summary=f"{p.name}: {len(saved)} image(s) extracted",
    )


# office containers keep their media in predictable folders — the
# guide's own map: docx -> word/media/, pptx -> ppt/media/,
# xlsx -> xl/media/
_ZIP_MEDIA_DIRS = ("word/media/", "ppt/media/", "xl/media/")
# The image vocabulary itself is the ONE shared list, lava.defaults
# IMAGE_EXTS — the same list the agent's image-ask triage and its
# filename regex are built on, so an image this extractor pulls and
# one the agent notices in an ask can never be different things.


def _zip_images(p: Path, dest: Path) -> list[Path]:
    """A docx/pptx/xlsx IS a zip archive — walk its media folder and
    write every image out, in archive order, names intact."""
    dest.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    with zipfile.ZipFile(p) as zf:
        for name in zf.namelist():
            if not name.startswith(_ZIP_MEDIA_DIRS):
                continue
            if Path(name).suffix.lower() not in IMAGE_EXTS:
                continue
            out = dest / Path(name).name
            out.write_bytes(zf.read(name))
            saved.append(out)
    return sorted(saved)


# -- view_image: the agent's eyes ------------------------------------------ #
#
# The vision path: one image (a file read_file pulled out of a
# document, a page bash rendered, or a URL), one ask, the VISION
# model chain (llm.vlm_models in settings.yaml — never a name in
# code). The default ask's WORDS live in prompts.yaml
# (view_image_prompt); the image rides the request as inline bytes.

_MAX_IMAGE_BYTES = 12_000_000        # inline vision cap; larger -> bash

_MAGIC_MIME = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"), (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"), (b"MM\x00*", "image/tiff"),
)


def _image_mime(data: bytes, hint: str | None) -> str:
    """The image's true type from its magic bytes — an extension can
    lie, and a fetched URL's content-type is a hint that wins only
    when the sniff can't (a format this table doesn't know)."""
    for magic, mime in _MAGIC_MIME:
        if data.startswith(magic):
            return mime
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if hint:
        hint = hint.split(";")[0].strip().lower()
        if hint.startswith("image/"):
            return hint
    return ""


def _run_view_image(args: dict, ctx: ToolContext) -> ToolResult:
    """Look at one image and answer one ask about it — describe it,
    read its text, name what it shows. Extract → then analyze: the
    images read_file's images mode writes to disk are this tool's
    bread and butter (a document's pictures come out with
    read_file mode=images; a page render comes out of bash)."""
    def bad(msg: str) -> ToolResult:
        return ToolResult("view_image", False, {"error": msg}, msg)

    path, url = args.get("path"), args.get("url")
    if bool(path) == bool(url):
        return bad("pass exactly one of path or url")
    gateway = getattr(ctx, "gateway", None)
    if gateway is None or not getattr(gateway, "available", False):
        return bad("the vision model is not configured — view_image "
                   "needs the LLM service (an API key)")
    try:
        if path:
            p = _resolve_input(ctx, path)
            if not p.exists():
                return _no_file_result(ctx, "view_image", p, path)
            data = p.read_bytes()
            mime = _image_mime(data, None)
            source = str(p)
        else:
            data, ctype = web._http_get(url, max_bytes=_MAX_IMAGE_BYTES + 1)
            mime = _image_mime(data, ctype)
            source = str(url)
    except OSError as exc:
        return bad(f"could not fetch {url}: {exc}")
    if not data:
        return bad(f"no image bytes: {source}")
    if len(data) > _MAX_IMAGE_BYTES:
        return bad(f"{source} is too large to view inline "
                   f"({len(data):,} bytes; the cap is "
                   f"{_MAX_IMAGE_BYTES:,}) — resize or crop it first "
                   "(bash can: convert, ffmpeg)")
    if not mime:
        return bad(f"{source} is not a recognizable image (magic "
                   "bytes are not a known image format)")
    ask = str(args.get("prompt") or "").strip() \
        or load_prompts()["view_image_prompt"].strip()
    try:
        text = gateway.vision(ask, [(mime, data)])
    except LLMUnavailable as exc:
        return bad(f"the vision chain failed: {exc}")
    return ToolResult(
        "view_image", True,
        {"source": source, "mime": mime, "bytes": len(data),
         "description": text},
        summary=" ".join((text or "").split())[:160],
    )


def _run_read_file(args: dict, ctx: ToolContext) -> ToolResult:
    p = _resolve_input(ctx, args["path"])
    if not p.exists():
        result = _no_file_result(ctx, "read_file", p, args["path"])
        if args["mode"] == "images":
            # the composer's vision branch recognizes an images-mode
            # turn by this list — a failed extraction is its branch
            # too (the container that wouldn't open is named, never a
            # fallthrough into a corpus gap answer about a question
            # no search could serve)
            result.data["images"] = []
        return result
    if p.is_dir():
        entries = sorted(x.name for x in p.iterdir())
        return ToolResult("read_file", True,
                          {"path": str(p), "directory": True,
                           "entries": entries[:200]},
                          f"directory: {len(entries)} entries")
    mode = args["mode"]
    if mode == "text":
        if p.suffix.lower() == ".pdf":
            return _read_pdf_text(p)
        sections = readers.extract_sections(p)
        if sections.placeholder:
            return ToolResult("read_file", False,
                              {"error": sections.placeholder,
                               "hint": "binary format — convert via bash, or "
                                       "index it for retrieval"},
                              sections.placeholder)
        return _read_sections(p, sections, args)
    if mode == "tables":
        return _read_tables(p, args["max_rows"])
    if mode == "images":
        return _read_images(p, ctx, args["out_dir"])
    return ToolResult("read_file", False, {"error": f"unknown mode: {mode}"},
                      f"unknown mode: {mode}")


def _read_pdf_text(p: Path) -> ToolResult:
    """A PDF reads as its text (the richest native treatment per the
    plan): per-page lines, page-anchored for citations."""
    try:
        read = pdfmod.read_pdf(p)
    except pdfmod.PDFError as exc:
        return ToolResult("read_file", False, {"error": str(exc)}, str(exc))
    pages = [f"[page {i}]\n" + "\n".join(lines) for i, lines in
             enumerate(read.pages, 1) if lines]
    text = "\n\n".join(pages)
    digest = text if len(text) <= _MAX_READ_CHARS else \
        text[:_MAX_READ_CHARS] + f"\n… [{len(text) - _MAX_READ_CHARS} more chars]"
    return ToolResult(
        "read_file", True,
        {"path": str(p), "pages": len(read.pages), "chars": len(text),
         "notes": read.notes, "content": digest,
         "truncated": len(digest) < len(text)},
        summary=f"{p.name}: {len(read.pages)} pages, {len(text):,} chars",
    )


def _read_sections(p: Path, sections: readers.Sections, args: dict) -> ToolResult:
    """Sectioned formats (docx/xlsx/epub/...) read with their anchors;
    a single-section file is just its text."""
    offset, limit = args["offset"], args["limit"]
    if len(sections.sections) == 1 and not sections.sections[0][0]:
        return _read_text(p, offset, limit)
    if offset or limit:
        return _read_text(Path(p), offset, limit)  # offset over merged text
    out = [f"[{anchor}]\n{text}" for anchor, text in sections.sections]
    joined = "\n\n".join(out)
    digest = joined if len(joined) <= _MAX_READ_CHARS else \
        joined[:_MAX_READ_CHARS] + f"\n… [{len(joined) - _MAX_READ_CHARS} more chars]"
    return ToolResult(
        "read_file", True,
        {"path": str(p), "kind": sections.kind,
         "sections": [{"anchor": a, "chars": len(t)} for a, t in sections.sections],
         "content": digest, "truncated": len(digest) < len(joined)},
        summary=f"{p.name}: {len(sections.sections)} section(s)",
    )


# --------------------------------------------------------------------------- #
# write_file / edit_file                                                       #
# --------------------------------------------------------------------------- #

def _run_write_file(args: dict, ctx: ToolContext) -> ToolResult:
    p = _resolve(ctx, args["path"])
    if not args["overwrite"] and p.exists():
        return ToolResult("write_file", False,
                          {"error": f"{p} exists (overwrite=true to replace)"},
                          f"refused: {p.name} exists")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(args["content"]), "utf-8")
    return ToolResult("write_file", True,
                      {"path": str(p), "chars": len(str(args["content"]))},
                      summary=f"wrote {p.name} ({len(str(args['content']))} chars)")


def _run_edit_file(args: dict, ctx: ToolContext) -> ToolResult:
    p = _resolve(ctx, args["path"])
    if not p.is_file():
        return ToolResult("edit_file", False, {"error": f"no such file: {p}"},
                          f"no such file: {p.name}")
    try:
        text = p.read_text("utf-8", "replace")
        pattern = re.compile(args["find"])
    except re.error as exc:
        return ToolResult("edit_file", False, {"error": f"bad regex: {exc}"},
                          f"bad regex: {exc}")
    matches = list(pattern.finditer(text))
    if not matches:
        return ToolResult("edit_file", False,
                          {"error": "pattern not found",
                           "hint": "run with dry_run=true to preview"},
                          "pattern not found")
    n = args.get("occurrence") or 0
    if n < 0 or n > len(matches):
        return ToolResult("edit_file", False,
                          {"error": f"occurrence {n} out of range "
                                    f"(1..{len(matches)})"},
                          f"occurrence {n} out of range")
    replace = args["replace"]
    if args["dry_run"]:
        preview = []
        for i, m in enumerate(matches[:5], 1):
            preview.append({"occurrence": i, "at": m.start(),
                            "context": text[max(0, m.start() - 40):
                                            m.end() + 40]})
        return ToolResult("edit_file", True,
                          {"path": str(p), "dry_run": True,
                           "matches": len(matches), "preview": preview},
                          summary=f"dry run: {len(matches)} match(es)")
    if n == 0:
        new_text, count = pattern.subn(replace, text)
    else:
        m = matches[n - 1]
        new_text = text[:m.start()] + replace + text[m.end():]
        count = 1
    p.write_text(new_text, "utf-8")
    return ToolResult("edit_file", True,
                      {"path": str(p), "replacements": count,
                       "chars": len(new_text)},
                      summary=f"replaced {count} occurrence(s) in {p.name}")


# --------------------------------------------------------------------------- #
# grep                                                                         #
# --------------------------------------------------------------------------- #

def _run_grep(args: dict, ctx: ToolContext) -> ToolResult:
    root = _resolve_input(ctx, args["path"])
    if not root.exists():
        return _no_file_result(ctx, "grep", root, args["path"])
    try:
        pattern = re.compile(args["pattern"], re.IGNORECASE
                             if args["ignore_case"] else 0)
    except re.error as exc:
        return ToolResult("grep", False, {"error": f"bad regex: {exc}"},
                          f"bad regex: {exc}")
    files = [root] if root.is_file() else _walk(root, args["glob"])
    hits: list[dict] = []
    scanned = 0
    for f in files:
        ctx.check_cancel()
        scanned += 1
        if scanned > _GREP_MAX_FILES:
            break
        try:
            text = f.read_text("utf-8", "replace")
        except OSError:
            continue
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if pattern.search(line):
                ctx_lines = {"n": i + 1, "text": line[:300]}
                if args["context"] > 0:
                    lo = max(0, i - args["context"])
                    hi = min(len(lines), i + args["context"] + 1)
                    ctx_lines["context"] = [
                        f"{j + 1}: {lines[j][:300]}" for j in range(lo, hi)]
                hits.append({"file": str(f), **ctx_lines})
                if len(hits) >= args["max_hits"]:
                    return _grep_result(root, scanned, hits, args, True)
    return _grep_result(root, scanned, hits, args, False)


def _walk(root: Path, glob: str | None) -> list[Path]:
    files: list[Path] = []
    for f in sorted(root.rglob(glob or "*")):
        if f.is_file() and not any(part.startswith(".") for part in f.parts):
            files.append(f)
        if len(files) >= _GREP_MAX_FILES:
            break
    return files


def _grep_result(root, scanned, hits, args, capped) -> ToolResult:
    data = {"path": str(root), "pattern": args["pattern"], "files_scanned": scanned,
            "hits": len(hits), "matches": hits}
    summary = f"{len(hits)} hit(s) in {scanned} file(s)"
    if capped:
        data["capped"] = True
        summary += f" (capped at {args['max_hits']})"
    return ToolResult("grep", True, data, summary)


# --------------------------------------------------------------------------- #
# search_document                                                              #
# --------------------------------------------------------------------------- #

def _run_search_document(args: dict, ctx: ToolContext) -> ToolResult:
    """Pattern / context-aware search WITHIN one document: the whole doc
    (pdf, docx, xlsx, md, ...) is text-extracted, then matched with the
    same context-window semantics as grep — one file, richer formats."""
    p = _resolve_input(ctx, args["path"])
    if not p.is_file():
        return _no_file_result(ctx, "search_document", p, args["path"])
    if p.suffix.lower() == ".pdf":
        try:
            read = pdfmod.read_pdf(p)
            text = read.text
            pages = read.pages
        except pdfmod.PDFError as exc:
            return ToolResult("search_document", False, {"error": str(exc)},
                              str(exc))
    else:
        sections = readers.extract_sections(p)
        if sections.placeholder:
            return ToolResult("search_document", False,
                              {"error": sections.placeholder},
                              sections.placeholder)
        text = sections.text
        pages = None
    try:
        flags = re.IGNORECASE if args["ignore_case"] else 0
        pattern = re.compile(args["pattern"], flags)
    except re.error as exc:
        return ToolResult("search_document", False, {"error": f"bad regex: {exc}"},
                          f"bad regex: {exc}")
    matches: list[dict] = []
    for m in pattern.finditer(text):
        ctx.check_cancel()
        start = max(0, m.start() - args["context"])
        end = min(len(text), m.end() + args["context"])
        entry: dict[str, Any] = {"at": m.start(),
                                 "match": m.group(0)[:200],
                                 "context": text[start:end].replace("\n", " ⏎ ")}
        if pages is not None:                    # carry the pdf page anchor
            entry["page"] = _page_of(pages, m.start(), text)
        matches.append(entry)
        if len(matches) >= args["max_hits"]:
            break
    return ToolResult("search_document", True,
                      {"path": str(p), "pattern": args["pattern"],
                       "matches": len(matches), "hits": matches},
                      summary=f"{p.name}: {len(matches)} match(es)")


def _page_of(pages: list[list[str]], at: int, text: str) -> int:
    """The page a text offset falls in (page boundaries from the
    concatenated text — page anchors are what citations render)."""
    consumed = 0
    for i, lines in enumerate(pages, 1):
        consumed += len("\n".join(lines)) + 2      # the joining "\n\n"
        if at < consumed:
            return i
    return len(pages)


# --------------------------------------------------------------------------- #
# send_file                                                                    #
# --------------------------------------------------------------------------- #

def _run_send_file(args: dict, ctx: ToolContext) -> ToolResult:
    """Ship a file to the remote client: ``offer`` (default) publishes a
    download card in the web UI (GET /files/<token>), ``base64`` returns
    the payload inline, ``upload`` POSTs it to a configured endpoint."""
    p = _resolve_input(ctx, args["path"])
    if not p.is_file():
        return _no_file_result(ctx, "send_file", p, args["path"])
    size = p.stat().st_size
    mode = args["mode"]
    if mode == "offer":
        offers = ctx.offers
        if offers is None:
            return ToolResult("send_file", False,
                              {"error": "no client connected to offer to "
                                        "(use base64 or upload)"},
                              "no offer sink configured")
        url, note = offers.add(p)
        if ctx.emit:
            ctx.emit({"type": "file_offer", "name": p.name, "size": size,
                       "url": url})
        return ToolResult("send_file", True,
                          {"path": str(p), "url": url, "size": size,
                           "note": note},
                          summary=f"offered {p.name} to the client")
    if mode == "base64":
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return ToolResult("send_file", True,
                          {"path": str(p), "size": size, "base64": b64},
                          summary=f"base64: {p.name} ({size:,} bytes)")
    if mode == "upload":
        url = args["url"]
        if not url:
            return ToolResult("send_file", False,
                              {"error": "upload mode needs url"},
                              "upload mode needs a url")
        data = p.read_bytes()
        req = urllib.request.Request(
            url, data=data, method="POST",
            headers={"Content-Type": "application/octet-stream",
                     "Content-Length": str(len(data))})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = resp.status
        except OSError as exc:
            return ToolResult("send_file", False,
                              {"error": f"upload failed: {exc}"},
                              f"upload failed: {exc}")
        return ToolResult("send_file", True,
                          {"path": str(p), "url": url, "status": status},
                          summary=f"uploaded {p.name} -> {status}")
    return ToolResult("send_file", False, {"error": f"unknown mode: {mode}"},
                      f"unknown mode: {mode}")


# --------------------------------------------------------------------------- #
# registration                                                                 #
# --------------------------------------------------------------------------- #

def register(registry) -> None:
    registry.register(Tool(
        "read_file", "read text, extract tables from PDFs/markdown, or pull "
        "embedded images out to disk (PDFs and docx/pptx/xlsx — extract "
        "first, then view_image can analyze them)", [
            Param("path", "string", True, None, "file or directory to read"),
            Param("mode", "string", False, "text",
                  "text | tables | images"),
            Param("offset", "integer", False, 0,
                  "character offset for text mode"),
            Param("limit", "integer", False, 0,
                  "max chars to return (0 = all)"),
            Param("max_rows", "integer", False, 20,
                  "rows per table in tables mode"),
            Param("out_dir", "string", False, None,
                  "where images mode writes (default workspace/media/)"),
        ], _run_read_file, group="file"))
    registry.register(Tool(
        "view_image", "look at an image and answer questions about it — "
        "an image file in the workspace (one read_file mode=images pulled "
        "out of a document, a page bash rendered) or a URL — answered by "
        "the vision model chain", [
            Param("path", "string", False, None,
                  "the image file to view (workspace or an indexed name)"),
            Param("url", "string", False, None,
                  "an image URL to view instead of a path"),
            Param("prompt", "string", False, None,
                  "what to ask about it (default: describe it fully, "
                  "text verbatim)"),
        ], _run_view_image, group="file"))
    registry.register(Tool(
        "write_file", "create or overwrite a file", [
            Param("path", "string", True, None, "destination path"),
            Param("content", "string", True, None, "full file content"),
            Param("overwrite", "boolean", False, False,
                  "allow replacing an existing file"),
        ], _run_write_file, group="file"))
    registry.register(Tool(
        "edit_file", "precise find-and-replace edits (regex, occurrence-"
        "scoped, dry-run preview)", [
            Param("path", "string", True, None, "file to edit"),
            Param("find", "string", True, None, "regex to find"),
            Param("replace", "string", False, "", "replacement text"),
            Param("occurrence", "integer", False, 0,
                  "1-based; 0 = all occurrences"),
            Param("dry_run", "boolean", False, False,
                  "preview matches without writing"),
        ], _run_edit_file, group="file"))
    registry.register(Tool(
        "grep", "regex search across a directory tree", [
            Param("pattern", "string", True, None, "regex to search for"),
            Param("path", "string", False, ".", "file or tree to sweep"),
            Param("glob", "string", False, None,
                  "filename filter, e.g. *.md"),
            Param("context", "integer", False, 0, "context lines around hits"),
            Param("ignore_case", "boolean", False, True, None),
            Param("max_hits", "integer", False, 100, "stop after N hits"),
        ], _run_grep, group="file"))
    registry.register(Tool(
        "search_document", "pattern or context-aware search within one "
        "document (any readable format)", [
            Param("path", "string", True, None, "the document to search"),
            Param("pattern", "string", True, None, "regex to find"),
            Param("context", "integer", False, 120,
                  "chars of context around each match"),
            Param("ignore_case", "boolean", False, True, None),
            Param("max_hits", "integer", False, 20, None),
        ], _run_search_document, group="file"))
    registry.register(Tool(
        "send_file", "ship a file to a remote client (HTTP upload or "
        "base64, or a download offer in the web UI)", [
            Param("path", "string", True, None, "file to send"),
            Param("mode", "string", False, "offer",
                  "offer | base64 | upload"),
            Param("url", "string", False, None,
                  "target for upload mode"),
        ], _run_send_file, group="file"))
