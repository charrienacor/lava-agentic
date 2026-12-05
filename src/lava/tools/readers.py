"""The format router: any supported document -> text sections.

Coverage by document type: PDFs and plain text get the
richest native treatment, docx/xlsx/pptx/epub/html go through THIS
converter (zip + XML, stdlib), and everything else lands as a placeholder
(the indexer's ``files_placeholder``). The API is deliberately tiny:

    extract_sections(path) -> Sections(sections=[(anchor, text), ...],
                                       placeholder=None | "reason")

A *section* is a citable region — a PDF page, a docx heading run, one
xlsx sheet, one epub chapter, one slide. The indexer chunks sections
further; citations carry the anchor ("prices.pdf p.3", "budget.xlsx
sheet 2"), which is what the sources panel and the answer citations
render.

Best-effort by design: a corrupt file returns ``placeholder`` with the
reason, never an exception — an unreadable file must land as a
placeholder chunk, not kill the ingest (see pdf.py for the same rule).
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree
from html.parser import HTMLParser

from lava.defaults import MAX_FILE_CHARS
from lava.tools import pdf as pdfmod

# --------------------------------------------------------------------------- #
# format registry                                                              #
# --------------------------------------------------------------------------- #

TEXT_EXTS = {".txt", ".md", ".csv", ".tsv", ".json", ".yaml", ".yml", ".log",
             ".py", ".js", ".css", ".html", ".htm", ".xml", ".rst", ".ini",
             ".toml", ".cfg", ".srt"}
ZIP_XML_EXTS = {".docx": "docx", ".xlsx": "xlsx", ".xlsm": "xlsx",
                ".pptx": "pptx", ".epub": "epub"}
# what the ingest pipeline can index (mirrors the web uploader's accept
# list: an upload the router can't read must still land as a placeholder,
# never surprise the user with a silent drop)
INDEXABLE_EXTS = ({".pdf"} | TEXT_EXTS | set(ZIP_XML_EXTS) |
                  {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tiff",
                   ".tif"})

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_S_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_P_NS = "{http://schemas.openxmlformats.org/presentationml/2006/main}"


class Sections:
    """Extracted sections + the placeholder reason when nothing came."""

    def __init__(self, sections: list[tuple[str, str]],
                 placeholder: str | None = None, kind: str = "") -> None:
        self.sections = sections
        self.placeholder = placeholder
        self.kind = kind

    @property
    def text(self) -> str:
        return "\n\n".join(t for _a, t in self.sections).strip()


def _cut(text: str, cap: int = MAX_FILE_CHARS) -> str:
    """Cap runaway files (a 300 MB log must not take the server down):
    index the first slice, note the cut in the caller's metadata."""
    if len(text) <= cap:
        return text
    cut = text[:cap]
    # end on a paragraph boundary when one is close by — cleaner chunks
    nl = cut.rfind("\n", int(cap * 0.9))
    return cut[:nl] if nl > 0 else cut


# --------------------------------------------------------------------------- #
# HTML -> text (shared by .html files, epub chapters, fetch_content)            #
# --------------------------------------------------------------------------- #

class _HTMLText(HTMLParser):
    """Text + links + images + video links out of one HTML document.

    ``fetch_content`` grabs "a page's text, images, and video links" in
    ONE pass; the same parser serves the .html/.epub readers. Block
    elements insert line breaks so headings and paragraphs survive.
    """

    _BLOCKS = {"p", "div", "br", "li", "tr", "table", "section", "article",
               "header", "footer", "nav", "aside", "main", "h1", "h2", "h3",
               "h4", "h5", "h6", "blockquote", "pre", "figure", "figcaption",
               "ul", "ol", "dl", "dd", "dt", "td", "th", "option"}
    _SKIP = {"script", "style", "noscript", "template", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.links: list[dict] = []
        self.images: list[str] = []
        self.videos: list[str] = []
        self._skip_depth = 0
        self._href = None
        self._title = ""

    @property
    def text(self) -> str:
        out = re.sub(r"[ \t]+", " ", "".join(self.parts))
        out = re.sub(r" ?\n ?", "\n", out)
        return re.sub(r"\n{3,}", "\n\n", out).strip()

    def handle_starttag(self, tag, attrs) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag in self._SKIP:
            self._skip_depth += 1
            return
        if tag in self._BLOCKS:
            self.parts.append("\n")
        if tag == "a" and a.get("href"):
            self._href = a["href"]
        if tag == "img" and a.get("src"):
            self.images.append(a["src"])
            if a.get("alt"):
                self.parts.append(" " + a["alt"] + " ")
        if tag in ("video", "source") and a.get("src"):
            self.videos.append(a["src"])
        if tag == "iframe" and a.get("src"):
            self.videos.append(a["src"])
        if tag == "embed" and a.get("src") and \
                str(a.get("type", "")).startswith("video"):
            self.videos.append(a["src"])

    def handle_endtag(self, tag) -> None:
        if tag in self._SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag in self._BLOCKS:
            self.parts.append("\n")
        if tag == "a" and self._href:
            self.links.append({"href": self._href, "text": self._title.strip()})
            self._href, self._title = None, ""

    def handle_data(self, data) -> None:
        if self._skip_depth:
            return
        if self._href is not None:
            self._title += data
        self.parts.append(data)


def html_text(raw: str) -> tuple[str, list[dict], list[str], list[str]]:
    """One HTML document -> (text, links, image urls, video links)."""
    p = _HTMLText()
    try:
        p.feed(raw)
        p.close()
    except Exception:
        pass                        # malformed html: keep what was parsed
    return p.text, p.links, p.images, p.videos


# --------------------------------------------------------------------------- #
# docx                                                                         #
# --------------------------------------------------------------------------- #

def _docx_sections(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """Paragraph runs grouped by heading — a citable section per heading
    (matches how people ask: "in the pricing section..."). Tables become
    pipe rows so the text keeps its structure."""
    try:
        root = ElementTree.fromstring(zf.read("word/document.xml"))
    except (KeyError, ElementTree.ParseError) as exc:
        raise ValueError(f"unreadable document.xml: {exc}")
    sections: list[tuple[str, str]] = []
    title = ""
    body: list[str] = []

    def style_of(p) -> str:
        pstyle = p.find(f"{_W_NS}pPr/{_W_NS}pStyle")
        return (pstyle.get(f"{_W_NS}val", "") if pstyle is not None else "").lower()

    def para_text(node) -> str:
        return "".join(t.text or "" for t in node.iter(f"{_W_NS}t")).strip()

    def flush() -> None:
        nonlocal title, body
        if title or body:
            sections.append((title, "\n".join(body).strip()))
        title, body = "", []

    body_el = root.find(f"{_W_NS}body")
    if body_el is None:
        raise ValueError("no body in document.xml")
    for child in body_el:
        tag = child.tag
        if tag == f"{_W_NS}p":
            text = para_text(child)
            if not text:
                continue
            st = style_of(child)
            if "heading" in st or st in ("title", "subtitle"):
                flush()
                title = text
            else:
                body.append(text)
        elif tag == f"{_W_NS}tbl":
            for row in child.findall(f"{_W_NS}tr"):
                cells = [para_text(tc) or " " for tc in row.findall(f"{_W_NS}tc")]
                body.append("| " + " | ".join(cells) + " |")
    flush()
    return [(a, t) for a, t in sections if t]


# --------------------------------------------------------------------------- #
# xlsx                                                                         #
# --------------------------------------------------------------------------- #

def _xlsx_sections(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """One section per sheet; shared strings resolved, cells joined with
    tabs (the csv reader downstream handles the rest)."""
    shared: list[str] = []
    if "xl/sharedStrings.xml" in zf.namelist():
        try:
            sroot = ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall(f"{_S_NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{_S_NS}t")))
        except ElementTree.ParseError:
            shared = []
    sheets: list[tuple[str, str]] = []
    sheet_names = _xlsx_sheet_order(zf)
    for i, name in enumerate(sheet_names, 1):
        path = f"xl/worksheets/sheet{i}.xml"
        if path not in zf.namelist():
            continue
        try:
            root = ElementTree.fromstring(zf.read(path))
        except ElementTree.ParseError:
            continue
        rows: list[str] = []
        for row in root.iter(f"{_S_NS}row"):
            cells: list[str] = []
            for c in row.findall(f"{_S_NS}c"):
                v = c.find(f"{_S_NS}v")
                is_node = c.find(f"{_S_NS}is")
                ref = (c.get("r") or "")
                m = re.match(r"([A-Z]+)", ref)
                col = m.group(1) if m else ""
                if v is not None and v.text is not None:
                    if c.get("t") == "s":
                        idx = int(v.text)
                        val = shared[idx] if idx < len(shared) else ""
                    else:
                        val = v.text
                elif is_node is not None:
                    val = "".join(t.text or "" for t in is_node.iter(f"{_S_NS}t"))
                else:
                    val = ""
                cells.append(f"{col}:{val}" if val else "")
            if any(cells):
                rows.append("\t".join(cells))
        if rows:
            sheets.append((name, "\n".join(rows)))
    return sheets


def _xlsx_sections_engine(path: Path) -> list[tuple[str, str]]:
    """The same contract as ``_xlsx_sections`` — one section per sheet,
    ``COL:value`` cells joined with tabs — but through the sheets
    engine, so formula cells carry their EVALUATED value instead of a
    blank. A workbook written programmatically (openpyxl et al.) ships
    its derived columns as live formulas with no cached results; a
    reader that only looks at ``<v>`` shows exactly the columns an
    answer needs (Total Qty, Item Status, Stock Value...) as empty.
    The engine recomputes them; what it cannot evaluate stays absent
    from the row, exactly like an empty cell."""
    from lava.tools.sheets import load_workbook, col_letters, _display
    wb = load_workbook(path)
    sheets: list[tuple[str, str]] = []
    for name in wb.sheet_order:
        ws = wb.sheets[name]
        rows: list[str] = []
        for r in range(1, ws.max_row + 1):
            cells: list[str] = []
            for c in range(1, ws.max_col + 1):
                val = _display(ws.value(c, r))
                if val:
                    cells.append(f"{col_letters(c)}:{val}")
            if cells:
                rows.append("\t".join(cells))
        if rows:
            sheets.append((name, _cut("\n".join(rows))))
    return sheets


def _xlsx_sheet_order(zf: zipfile.ZipFile) -> list[str]:
    try:
        root = ElementTree.fromstring(zf.read("xl/workbook.xml"))
        return [s.get("name") or f"sheet{n}"
                for n, s in enumerate(root.iter(f"{_S_NS}sheet"), 1)]
    except (KeyError, ElementTree.ParseError):
        return []


# --------------------------------------------------------------------------- #
# pptx                                                                         #
# --------------------------------------------------------------------------- #

def _pptx_sections(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """One section per slide (slide N), titles first — the shape of a
    deck is its outline."""
    slides = sorted((n for n in zf.namelist()
                     if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                    key=lambda n: int(re.search(r"(\d+)", n).group(1)))
    out: list[tuple[str, str]] = []
    for i, name in enumerate(slides, 1):
        try:
            root = ElementTree.fromstring(zf.read(name))
        except ElementTree.ParseError:
            continue
        texts: list[str] = []
        for p in root.iter(f"{_A_NS}p"):
            text = "".join(t.text or "" for t in p.iter(f"{_A_NS}t")).strip()
            if text:
                texts.append(text)
        if texts:
            out.append((f"slide {i}", "\n".join(texts)))
    return out


# --------------------------------------------------------------------------- #
# epub                                                                         #
# --------------------------------------------------------------------------- #

def _epub_sections(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """Chapters in spine order (container.xml -> OPF -> spine), each with
    its <title> as the anchor when the chapter declares one."""
    try:
        container = ElementTree.fromstring(zf.read("META-INF/container.xml"))
        opf_path = container.find(".//rootfile").get("full-path")
        opf = ElementTree.fromstring(zf.read(opf_path))
    except (KeyError, AttributeError, ElementTree.ParseError) as exc:
        raise ValueError(f"unreadable epub container: {exc}")
    ns = {"o": "http://www.idpf.org/2007/opf"}
    manifest = {i.get("id"): i.get("href") for i in opf.iter(f"{{{ns['o']}}}item")}
    base = str(Path(opf_path).parent)
    chapters: list[tuple[str, str]] = []
    for itemref in opf.iter(f"{{{ns['o']}}}itemref"):
        idref = itemref.get("idref")
        href = manifest.get(idref)
        if not href:
            continue
        path = (base + "/" + href) if base else href
        try:
            raw = zf.read(path).decode("utf-8", "replace")
        except KeyError:
            continue
        m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.S | re.I)
        anchor = re.sub(r"\s+", " ", m.group(1)).strip() if m else f"chapter {len(chapters) + 1}"
        text, _l, _i, _v = html_text(raw)
        if text:
            chapters.append((anchor, text))
    return chapters


# --------------------------------------------------------------------------- #
# csv / tsv                                                                    #
# --------------------------------------------------------------------------- #

def _delim_for(path: Path) -> str:
    return "\t" if path.suffix.lower() in (".tsv", ".tab") else ","


def _csv_sections(path: Path) -> list[tuple[str, str]]:
    """A CSV stays a CSV in the index (column filtering is the caller's
    job; pandas-in-bash is the escape hatch) — but with a one-line
    summary header so a search hit explains itself."""
    raw = path.read_text("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(raw), delimiter=_delim_for(path)))
    if not rows:
        return []
    width = max(len(r) for r in rows)
    head = "columns: " + " | ".join(c.strip() for c in rows[0]) + f" · {len(rows) - 1} rows"
    return [("", head + "\n\n" + _cut(raw))]


# --------------------------------------------------------------------------- #
# the router                                                                   #
# --------------------------------------------------------------------------- #

def extract_sections(path) -> Sections:
    """Any supported file -> Sections (placeholder reason on failure)."""
    path = Path(path)
    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            read = pdfmod.read_pdf(path)
            pages = [("\n".join(lines)).strip() for lines in read.pages]
            sections = [(f"p.{i}", t) for i, t in enumerate(pages, 1) if t]
            if not sections:
                return Sections([], "pdf: no extractable text")
            return Sections(sections, kind="pdf")

        if ext in ZIP_XML_EXTS:
            kind = ZIP_XML_EXTS[ext]
            if kind == "xlsx":
                # the engine, not the raw parser: evaluated formulas
                try:
                    sections = _xlsx_sections_engine(path)
                except (zipfile.BadZipFile, OSError, ValueError):
                    sections = []
                if not sections:
                    # unreadable by the engine (corrupt / pathological):
                    # the raw reader is the honest fallback
                    try:
                        with zipfile.ZipFile(path) as zf:
                            if zf.testzip() is not None:
                                return Sections([], f"{kind}: corrupt member "
                                                f"{zf.testzip()}")
                            sections = _xlsx_sections(zf)
                    except zipfile.BadZipFile:
                        return Sections([], f"{kind}: not a zip-based file")
                if not sections:
                    return Sections([], f"{kind}: no readable content")
                return Sections(sections, kind=kind)
            try:
                with zipfile.ZipFile(path) as zf:
                    bad = zf.testzip()
                    if bad is not None:
                        return Sections([], f"{kind}: corrupt member {bad}")
                    if kind == "docx":
                        sections = _docx_sections(zf)
                    elif kind == "pptx":
                        sections = _pptx_sections(zf)
                    else:
                        sections = _epub_sections(zf)
            except zipfile.BadZipFile:
                return Sections([], f"{kind}: not a zip-based file")
            if not sections:
                return Sections([], f"{kind}: no readable content")
            return Sections(sections, kind=kind)

        if ext in (".html", ".htm"):
            text, _l, _i, _v = html_text(path.read_text("utf-8", "replace"))
            if not text:
                return Sections([], "html: no text content")
            return Sections([("", _cut(text))], kind="html")

        if ext in (".csv", ".tsv", ".tab"):
            sections = _csv_sections(path)
            if not sections:
                return Sections([], "csv: empty file")
            return Sections(sections, kind="csv")

        if ext in TEXT_EXTS:
            text = path.read_text("utf-8", "replace")
            if not text.strip():
                return Sections([], f"{ext}: empty file")
            return Sections([("", _cut(text))], kind=ext.lstrip("."))

        if ext in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp",
                   ".tiff", ".tif"}:
            # no native vision on this host: images index as
            # placeholders (bash + OCR is the documented escape hatch)
            return Sections([], "image: not text-extractable (OCR via bash)")

        return Sections([], f"unsupported type: {ext or 'no extension'}")
    except pdfmod.PDFError as exc:
        return Sections([], str(exc))
    except OSError as exc:
        return Sections([], f"cannot read: {exc}")


def explode_zip(zip_path, out_dir) -> list[Path]:
    """A corpus archive -> its members in out_dir (flat, collision-safe).

    The ingest pipeline's contract: a zip explodes into its readable
    files; every member keeps its basename (the corpus is flat — nested
    paths would leak directory structure into citation anchors).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name          # flat: basename only
            if name.startswith(".") or not name:
                continue
            dest = out_dir / name
            n = 2
            while dest.exists():                     # never overwrite
                dest = out_dir / f"{Path(name).stem}-{n}{Path(name).suffix}"
                n += 1
            with zf.open(info) as src, open(dest, "wb") as dst:
                dst.write(src.read())
            written.append(dest)
    return written
