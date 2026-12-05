"""Deliverables as FILES: docx, xlsx and pptx, hand-rolled.

Why stdlib: the toolkit's story is $0/offline — a checkout runs from
source with nothing installed. When the ask is "produce a supplier
scorecard spreadsheet" or "a deck for prospective students", the
answer has to be a REAL file a human opens in Excel, Word or
PowerPoint — not a text dump with the right extension. OOXML is zip +
XML; a workbook, document or deck an evaluator can open is a few
hundred lines of careful XML, so that is what this module is.

Three tools (group ``office``):

    write_xlsx(path, sheets)    sheets: [{name, rows, header, widths}]
    write_docx(path, blocks)    headings, paragraphs, bullets, tables
    write_pptx(path, slides)    title + content slides with bullets

Inputs are validated LOUDLY (a row that is not a list is a clean
error, never a corrupt file) and every writer reports what it wrote.
A cell can be a scalar or an object for the styling a scorecard
needs::

    {"v": 0.92, "format": "percent", "bold": true, "fill": "FFF2CC"}

Formats: currency (Philippine peso), percent, int, date. ``**bold**``
spans inside docx paragraphs/bullets become bold runs.
"""

from __future__ import annotations

import datetime as dt
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from lava.tools.registry import Param, Tool, ToolContext, ToolResult
from lava.utils import get_logger

log = get_logger("lava.tools.office")

_NS_CT = "http://schemas.openxmlformats.org/package/2006/content-types"
_NS_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
_NS_SS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS_ODR = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
_NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
_NS_CP = ("http://schemas.openxmlformats.org/package/2006/"
          "metadata/core-properties")
_NS_DC = "http://purl.org/dc/elements/1.1/"
_NS_DCT = "http://purl.org/dc/terms/"

_REL_TYPES = {                      # kind -> relationship Type URL
    "officeDocument": f"{_NS_ODR}/officeDocument",
    "worksheet": f"{_NS_ODR}/worksheet",
    "styles": f"{_NS_ODR}/styles",
    "slideMaster": f"{_NS_ODR}/slideMaster",
    "slideLayout": f"{_NS_ODR}/slideLayout",
    "slide": f"{_NS_ODR}/slide",
    "theme": f"{_NS_ODR}/theme",
    "core": f"{_NS_REL}/metadata/core-properties",
    "app": f"{_NS_ODR}/extended-properties",
}

_ZIP_OPTS = dict(compression=zipfile.ZIP_DEFLATED, compresslevel=6)
_MAX_CELLS = 400_000              # refuse pathological writes, loudly


# --------------------------------------------------------------------------- #
# shared plumbing                                                              #
# --------------------------------------------------------------------------- #

def _xml(text) -> str:
    return escape(str(text if text is not None else ""))


def _attr(text) -> str:
    """Text for a double-quoted XML ATTRIBUTE: quotes escaped too
    (a formatCode like \"₱\"#,##0.00 or a sheet name with a quote
    must not break the attribute)."""
    return escape(str(text if text is not None else ""),
                  {'"': "&quot;"})


def _col_letters(n: int) -> str:
    out = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def _display_len(value) -> int:
    """Rendered width: CJK/fullwidth glyphs count double."""
    text = "" if value is None else str(value)
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)


def _writer_path(path: str, ctx: ToolContext, ext: str) -> Path:
    """A WRITER's path: workspace / absolute (the file tools'
    discipline), forced to the right extension so the deliverable is
    what the receiver expects."""
    from lava.tools.files import _resolve
    p = _resolve(ctx, path)
    if p.suffix.lower() != ext:
        p = p.with_suffix(ext)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _zip_write(path: Path, members: list[tuple[str, str]]) -> None:
    with zipfile.ZipFile(path, "w", **_ZIP_OPTS) as zf:
        for name, text in members:
            zf.writestr(name, text)


def _rels(entries: list[tuple[str, str, str]]) -> str:
    """(id, kind, target) -> a .rels document (kinds in _REL_TYPES)."""
    body = "".join(
        f'<Relationship Id="{rid}" Type="{_REL_TYPES[kind]}" '
        f'Target="{tgt}"/>' for rid, kind, tgt in entries)
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Relationships xmlns="{_NS_REL}">{body}</Relationships>')


def _content_types(overrides: list[tuple[str, str]]) -> str:
    """(partName, contentType) -> [Content_Types].xml with the two
    defaults every OOXML package needs."""
    body = "".join(f'<Override PartName="{part}" ContentType="{ctype}"/>'
                   for part, ctype in overrides)
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Types xmlns="{_NS_CT}">'
            f'<Default Extension="rels" ContentType="application/vnd.'
            f'openxmlformats-package.relationships+xml"/>'
            f'<Default Extension="xml" ContentType="application/xml"/>'
            f'{body}</Types>')


_SS_CT = "application/vnd.openxmlformats-officedocument.spreadsheetml"
_WP_CT = "application/vnd.openxmlformats-officedocument.wordprocessingml"
_PP_CT = "application/vnd.openxmlformats-officedocument.presentationml"


def _core_props(title: str) -> str:
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    xsi = "http://www.w3.org/2001/XMLSchema-instance"
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<cp:coreProperties xmlns:cp="{_NS_CP}" xmlns:dc="{_NS_DC}" '
            f'xmlns:dcterms="{_NS_DCT}">'
            f'<dc:title>{_xml(title)}</dc:title>'
            f'<dc:creator>lava</dc:creator>'
            f'<cp:lastModifiedBy>lava</cp:lastModifiedBy>'
            f'<dcterms:created xsi:type="dcterms:W3CDTF" '
            f'xmlns:xsi="{xsi}">{now}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF" '
            f'xmlns:xsi="{xsi}">{now}</dcterms:modified>'
            f'</cp:coreProperties>')


_APP_PROPS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<Properties xmlns="http://schemas.openxmlformats.org/'
              'officeDocument/2006/extended-properties">'
              '<Application>lava</Application></Properties>')


# --------------------------------------------------------------------------- #
# xlsx                                                                         #
# --------------------------------------------------------------------------- #

_NUMFMTS = {"int": 1, "float": 2, "percent": 10, "date": 14}
_CUSTOM_NUMFMTS = {164: '"\u20b1"#,##0.00', 165: '"\u20b1"#,##0'}


class _XlsxStyles:
    """The style table a workbook needs, grown on demand: fonts
    (normal/bold), fills (none/gray125/solid RGB), one header border,
    the number formats above. Combinations register as cellXfs with a
    cache, so a 1,116-row table with two highlighted rows costs a
    handful of xf entries — the table is SHARED workbook-wide, so the
    indices the cells reference are the indices styles.xml carries."""

    def __init__(self) -> None:
        self.fonts = [False, True]                     # bold flag
        self.fills: list[str | None] = [None, "gray125"]
        self.borders = [False, True]                   # header bottom?
        self._xf: dict[tuple, int] = {}
        self.xf_list: list[tuple] = [(0, 0, 0, 0)]     # the default xf

    def fill(self, rgb) -> int:
        rgb = re.sub(r"[^0-9A-Fa-f]", "", str(rgb or "")).upper()
        if len(rgb) == 8:
            rgb = rgb[2:]
        if len(rgb) != 6:
            return 0
        key = "FF" + rgb
        if key not in self.fills:
            self.fills.append(key)
        return self.fills.index(key)

    def xf(self, bold=False, fill=0, border=0, numfmt=0) -> int:
        key = (1 if bold else 0, fill, border, numfmt)
        if key in self._xf:
            return self._xf[key]
        self.xf_list.append(key)
        idx = len(self.xf_list) - 1
        self._xf[key] = idx
        return idx

    def xml(self) -> str:
        fonts = "".join(
            "<font><sz val=\"11\"/><name val=\"Calibri\"/>"
            + ("<b/>" if b else "") + "</font>" for b in self.fonts)
        fills = "".join(
            '<fill><patternFill patternType="none"/></fill>'
            if f is None else
            ('<fill><patternFill patternType="gray125"/></fill>'
             if f == "gray125" else
             f'<fill><patternFill patternType="solid">'
             f'<fgColor rgb="{f}"/><bgColor indexed="64"/>'
             f'</patternFill></fill>')
            for f in self.fills)
        borders = "".join(
            '<border><left/><right/><top/><bottom/></border>' if not b else
            '<border><left/><right/><top/><bottom style="thin">'
            '<color rgb="FF808080"/></bottom></border>'
            for b in self.borders)
        numfmts = "".join(
            f'<numFmt numFmtId="{i}" formatCode="{_attr(c)}"/>'
            for i, c in sorted(_CUSTOM_NUMFMTS.items()))
        xfs = "".join(
            '<xf numFmtId="{n}" fontId="{f}" fillId="{fl}" borderId="{b}"'
            ' xfId="0"{flags}>{align}</xf>'.format(
                n=n, f=f, fl=fl, b=b,
                flags=(" applyNumberFormat=\"1\"" if n else "")
                + (" applyFont=\"1\"" if f else "")
                + (" applyFill=\"1\"" if fl else "")
                + (" applyBorder=\"1\"" if b else ""),
                align='<alignment vertical="center"/>' if b else "")
            for (f, fl, b, n) in self.xf_list)
        return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<styleSheet xmlns="{_NS_SS}">'
                f'<numFmts count="{len(_CUSTOM_NUMFMTS)}">{numfmts}'
                f'</numFmts>'
                f'<fonts count="{len(self.fonts)}">{fonts}</fonts>'
                f'<fills count="{len(self.fills)}">{fills}</fills>'
                f'<borders count="{len(self.borders)}">{borders}</borders>'
                f'<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" '
                f'fillId="0" borderId="0"/></cellStyleXfs>'
                f'<cellXfs count="{len(self.xf_list)}">{xfs}</cellXfs>'
                f'<cellStyles count="1"><cellStyle name="Normal" xfId="0" '
                f'builtinId="0"/></cellStyles></styleSheet>')


def _xlsx_cell(col: int, row: int, value, styles: _XlsxStyles,
               header: bool) -> str:
    """One <c> element. Dict cells carry styling around the value."""
    ref = f"{_col_letters(col)}{row}"
    deco = value if isinstance(value, dict) else {}
    if deco:
        value = deco.get("v", deco.get("value"))
    fmt = str(deco.get("format") or "").lower() if deco else ""
    bold = bool(header or deco.get("bold"))
    fill = styles.fill(deco.get("fill")) if deco.get("fill") else 0
    border = 1 if header else 0
    numfmt = _NUMFMTS.get(fmt, 0)
    if fmt == "currency":
        numfmt = 165 if isinstance(value, int) \
            and not isinstance(value, bool) else 164
    if isinstance(value, (dt.date, dt.datetime)):
        from lava.tools.sheets import date_serial
        numfmt = numfmt or _NUMFMTS["date"]
        s = styles.xf(bold=bold, fill=fill, border=border, numfmt=numfmt)
        return f'<c r="{ref}" s="{s}"><v>{repr(date_serial(value))}</v></c>'
    s = styles.xf(bold=bold, fill=fill, border=border, numfmt=numfmt)
    sattr = f' s="{s}"' if s else ""
    if value is None or value == "":
        return f'<c r="{ref}"{sattr}/>'
    if isinstance(value, bool):
        return f'<c r="{ref}" t="b"{sattr}><v>{1 if value else 0}</v></c>'
    if isinstance(value, (int, float)):
        num = repr(value) if isinstance(value, float) else str(value)
        return f'<c r="{ref}"{sattr}><v>{num}</v></c>'
    text = _xml(value).replace("\n", " ")
    return (f'<c r="{ref}" t="inlineStr"{sattr}><is>'
            f'<t xml:space="preserve">{text}</t></is></c>')


def _sheet_xml(rows: list, header: bool, widths,
               styles: _XlsxStyles) -> tuple[str, int]:
    body: list[str] = []
    ncols = 0
    for r, row in enumerate(rows, 1):
        cells = "".join(
            _xlsx_cell(c, r, v, styles, header and r == 1)
            for c, v in enumerate(row, 1))
        ncols = max(ncols, len(row))
        body.append(f'<row r="{r}">{cells}</row>')
    if not widths and ncols:
        widths = []
        for c in range(1, ncols + 1):
            longest = 0
            for row in rows:
                v = row[c - 1] if c <= len(row) else None
                if isinstance(v, dict):
                    v = v.get("v", v.get("value"))
                longest = max(longest, _display_len(v))
            widths.append(max(9, min(55, longest + 3)))
    cols = ""
    if widths:
        span = "".join(
            f'<col min="{i}" max="{i}" width="{float(w):.1f}" '
            f'customWidth="1"/>'
            for i, w in enumerate(list(widths)[:max(ncols, 1)], 1))
        cols = f'<cols>{span}</cols>'
    pane = ('<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" '
            'state="frozen"/>') if header and len(rows) > 1 else ""
    dim = f"A1:{_col_letters(max(ncols, 1))}{max(len(rows), 1)}"
    xml = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           f'<worksheet xmlns="{_NS_SS}" xmlns:r="{_NS_ODR}">'
           f'<dimension ref="{dim}"/>'
           f'<sheetViews><sheetView workbookViewId="0">{pane}'
           f'</sheetView></sheetViews>'
           f'<sheetFormatPr defaultRowHeight="15"/>'
           f'{cols}<sheetData>{"".join(body)}</sheetData></worksheet>')
    return xml, ncols


def _normalize_sheets(sheets) -> list[dict]:
    if not isinstance(sheets, list) or not sheets:
        raise ValueError("sheets must be a non-empty list of "
                         "{name, rows} objects")
    out, total = [], 0
    for i, sheet in enumerate(sheets, 1):
        if not isinstance(sheet, dict):
            raise ValueError(f"sheet {i} must be an object, "
                             f"got {type(sheet).__name__}")
        rows = sheet.get("rows")
        if not isinstance(rows, list):
            raise ValueError(f"sheet {i}: 'rows' must be a list of lists")
        for r, row in enumerate(rows, 1):
            if not isinstance(row, list):
                raise ValueError(f"sheet {i} row {r}: a list of cells, "
                                 f"got {type(row).__name__}")
            total += len(row)
        if total > _MAX_CELLS:
            raise ValueError(f"too many cells ({total} > {_MAX_CELLS})")
        name = str(sheet.get("name") or f"Sheet{i}")[:31] or f"Sheet{i}"
        out.append({"name": name, "rows": rows,
                    "header": bool(sheet.get("header", True)),
                    "widths": sheet.get("widths")})
    return out


def _run_write_xlsx(args: dict, ctx: ToolContext) -> ToolResult:
    try:
        sheets = _normalize_sheets(args["sheets"])
    except ValueError as exc:
        return ToolResult("write_xlsx", False, {"error": str(exc)},
                          str(exc))
    p = _writer_path(str(args["path"]), ctx, ".xlsx")
    styles = _XlsxStyles()                       # ONE table, workbook-wide
    members: list[tuple[str, str]] = []
    sheet_tags = []
    for i, sheet in enumerate(sheets, 1):
        xml, _cols = _sheet_xml(sheet["rows"], sheet["header"],
                                sheet["widths"], styles)
        members.append((f"xl/worksheets/sheet{i}.xml", xml))
        sheet_tags.append(f'<sheet name="{_attr(sheet["name"])}" '
                          f'sheetId="{i}" r:id="rId{i}"/>')
    members.append(("xl/styles.xml", styles.xml()))
    members.append((
        "xl/workbook.xml",
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<workbook xmlns="{_NS_SS}" xmlns:r="{_NS_ODR}">'
        f'<sheets>{"".join(sheet_tags)}</sheets></workbook>'))
    members.append(("xl/_rels/workbook.xml.rels", _rels(
        [(f"rId{i}", "worksheet", f"worksheets/sheet{i}.xml")
         for i in range(1, len(sheets) + 1)]
        + [(f"rId{len(sheets) + 1}", "styles", "styles.xml")])))
    members.append(("[Content_Types].xml", _content_types(
        [("/xl/workbook.xml", f"{_SS_CT}.sheet.main+xml")]
        + [(f"/xl/worksheets/sheet{i}.xml", f"{_SS_CT}.worksheet+xml")
           for i in range(1, len(sheets) + 1)]
        + [("/xl/styles.xml", f"{_SS_CT}.styles+xml"),
           ("/docProps/core.xml",
            "application/vnd.openxmlformats-package.core-properties+xml"),
           ("/docProps/app.xml", f"{_NS_ODR}/extended-properties")])))
    members.append(("_rels/.rels", _rels([
        ("rId1", "officeDocument", "xl/workbook.xml"),
        ("rId2", "core", "docProps/core.xml"),
        ("rId3", "app", "docProps/app.xml")])))
    members.append(("docProps/core.xml", _core_props(p.stem)))
    members.append(("docProps/app.xml", _APP_PROPS))
    _zip_write(p, members)
    wrote = [{"sheet": s["name"], "rows": len(s["rows"])} for s in sheets]
    return ToolResult("write_xlsx", True, {
        "path": str(p), "sheets": wrote,
        "rows_total": sum(w["rows"] for w in wrote),
    }, summary=f"wrote {p.name}: " + ", ".join(
        f"{w['sheet']} ({w['rows']} rows)" for w in wrote))


# --------------------------------------------------------------------------- #
# docx                                                                         #
# --------------------------------------------------------------------------- #

_BOLD_SPAN = re.compile(r"\*\*(.+?)\*\*", re.S)


def _runs(text: str) -> str:
    """text with **bold** spans -> w:r runs."""
    out, pos = [], 0
    for m in _BOLD_SPAN.finditer(text):
        if m.start() > pos:
            out.append('<w:r><w:t xml:space="preserve">'
                       f'{_xml(text[pos:m.start()])}</w:t></w:r>')
        out.append('<w:r><w:rPr><w:b/></w:rPr>'
                   f'<w:t xml:space="preserve">{_xml(m.group(1))}'
                   '</w:t></w:r>')
        pos = m.end()
    if pos < len(text) or not out:
        out.append('<w:r><w:t xml:space="preserve">'
                   f'{_xml(text[pos:])}</w:t></w:r>')
    return "".join(out)


def _docx_block(block) -> str:
    if isinstance(block, str):
        block = {"type": "paragraph", "text": block}
    if not isinstance(block, dict):
        raise ValueError(f"block must be an object, "
                         f"got {type(block).__name__}")
    kind = str(block.get("type") or "paragraph").lower()
    if kind == "heading":
        level = max(1, min(3, int(block.get("level") or 1)))
        return (f'<w:p><w:pPr><w:pStyle w:val="Heading{level}"/>'
                f'<w:outlineLvl w:val="{level - 1}"/></w:pPr>'
                f'{_runs(str(block.get("text") or ""))}</w:p>')
    if kind == "paragraph":
        return ('<w:p><w:pPr><w:spacing w:after="120"/></w:pPr>'
                f'{_runs(str(block.get("text") or ""))}</w:p>')
    if kind in ("bullets", "bullet", "list"):
        items = block.get("items") or []
        if not isinstance(items, list):
            raise ValueError("bullets.items must be a list")
        out = []
        for item in items:
            if isinstance(item, dict):
                text, level = str(item.get("text") or ""), \
                    int(item.get("level") or 0)
            else:
                text, level = str(item), 0
            indent = 360 + 360 * max(0, min(3, level))
            out.append(f'<w:p><w:pPr><w:spacing w:after="60"/>'
                       f'<w:ind w:left="{indent}" w:hanging="225"/></w:pPr>'
                       f'{_runs("\u2022  " + text)}</w:p>')
        return "".join(out)
    if kind == "table":
        header = block.get("header") or []
        rows = block.get("rows") or []
        if not isinstance(header, list) or not isinstance(rows, list):
            raise ValueError("table.header and table.rows must be lists")
        ncols = max([len(header)] + [len(r) for r in rows] + [1])
        grid = "".join(f'<w:gridCol w:w="{int(9360 / ncols)}"/>'
                       for _ in range(ncols))
        borders = ('<w:tblBorders>' + "".join(
            f'<w:{side} w:val="single" w:sz="4" w:space="0" '
            f'w:color="A6A6A6"/>'
            for side in ("top", "left", "bottom", "right", "insideH",
                         "insideV")) + '</w:tblBorders>')

        def _cell(text, header_cell: bool) -> str:
            fill = "EDEDED" if header_cell else "FFFFFF"
            runs = _runs(f"**{text}**") if header_cell else _runs(str(text))
            return ('<w:tc><w:tcPr><w:tcW w:w="0" w:type="auto"/>'
                    f'<w:shd w:val="clear" w:fill="{fill}"/></w:tcPr>'
                    f'<w:p><w:pPr><w:spacing w:after="40"/></w:pPr>'
                    f'{runs}</w:p></w:tc>')

        trs = []
        if header:
            trs.append("<w:tr>" + "".join(
                _cell(h, True) for h in header) + "</w:tr>")
        for row in rows:
            cells = list(row)[:ncols] + [""] * (ncols - len(list(row)))
            trs.append("<w:tr>" + "".join(
                _cell(v, False) for v in cells) + "</w:tr>")
        return (f'<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/>'
                f'{borders}</w:tblPr><w:tblGrid>{grid}</w:tblGrid>'
                f'{"".join(trs)}</w:tbl>'
                f'<w:p><w:pPr><w:spacing w:after="0"/></w:pPr></w:p>')
    raise ValueError(f"unknown block type: {kind!r} "
                     f"(heading, paragraph, bullets, table)")


_DOCX_STYLES = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{_NS_W}">
<w:docDefaults><w:rPrDefault><w:rPr>
<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri"/>
<w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-US"/>
</w:rPr></w:rPrDefault><w:pPrDefault><w:pPr>
<w:spacing w:after="120" w:line="264" w:lineRule="auto"/>
</w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal">
<w:name w:val="Normal"/><w:qFormat/></w:style>
<w:style w:type="paragraph" w:styleId="Heading1">
<w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:before="280" w:after="140"/>
<w:outlineLvl w:val="0"/></w:pPr>
<w:rPr><w:b/><w:sz w:val="34"/><w:szCs w:val="34"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2">
<w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:before="220" w:after="110"/>
<w:outlineLvl w:val="1"/></w:pPr>
<w:rPr><w:b/><w:sz w:val="27"/><w:szCs w:val="27"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading3">
<w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:before="180" w:after="90"/>
<w:outlineLvl w:val="2"/></w:pPr>
<w:rPr><w:b/><w:sz w:val="23"/><w:szCs w:val="23"/></w:rPr></w:style>
</w:styles>'''


def _run_write_docx(args: dict, ctx: ToolContext) -> ToolResult:
    blocks = args["blocks"]
    if not isinstance(blocks, list) or not blocks:
        return ToolResult("write_docx", False,
                          {"error": "blocks must be a non-empty list"},
                          "blocks must be a non-empty list")
    try:
        body = "".join(_docx_block(b) for b in blocks)
    except ValueError as exc:
        return ToolResult("write_docx", False, {"error": str(exc)},
                          str(exc))
    p = _writer_path(str(args["path"]), ctx, ".docx")
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<w:document xmlns:w="{_NS_W}"><w:body>{body}'
                f'<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
                f'<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" '
                f'w:left="1134"/></w:sectPr></w:body></w:document>')
    _zip_write(p, [
        ("[Content_Types].xml", _content_types([
            ("/word/document.xml", f"{_WP_CT}.document.main+xml"),
            ("/word/styles.xml", f"{_WP_CT}.styles+xml"),
            ("/docProps/core.xml",
             "application/vnd.openxmlformats-package.core-properties+xml"),
            ("/docProps/app.xml", f"{_NS_ODR}/extended-properties")])),
        ("_rels/.rels", _rels([
            ("rId1", "officeDocument", "word/document.xml"),
            ("rId2", "core", "docProps/core.xml"),
            ("rId3", "app", "docProps/app.xml")])),
        ("docProps/core.xml", _core_props(p.stem)),
        ("docProps/app.xml", _APP_PROPS),
        ("word/_rels/document.xml.rels",
         _rels([("rId1", "styles", "styles.xml")])),
        ("word/styles.xml", _DOCX_STYLES),
        ("word/document.xml", document),
    ])
    kinds: dict[str, int] = {}
    for b in blocks:
        k = (b.get("type") if isinstance(b, dict) else "paragraph") \
            or "paragraph"
        kinds[k] = kinds.get(k, 0) + 1
    return ToolResult("write_docx", True, {
        "path": str(p), "blocks": len(blocks), "block_types": kinds,
    }, summary=f"wrote {p.name} ({len(blocks)} blocks: " + ", ".join(
        f"{v} {k}" for k, v in sorted(kinds.items())) + ")")


# --------------------------------------------------------------------------- #
# pptx                                                                         #
# --------------------------------------------------------------------------- #

_EMU_W, _EMU_H = 12192000, 6858000          # 16:9

_THEME = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="{_NS_A}" name="Office"><a:themeElements>
<a:clrScheme name="Office">
<a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1>
<a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1>
<a:dk2><a:srgbClr val="44546A"/></a:dk2>
<a:lt2><a:srgbClr val="E7E6E6"/></a:lt2>
<a:accent1><a:srgbClr val="4472C4"/></a:accent1>
<a:accent2><a:srgbClr val="ED7D31"/></a:accent2>
<a:accent3><a:srgbClr val="A5A5A5"/></a:accent3>
<a:accent4><a:srgbClr val="FFC000"/></a:accent4>
<a:accent5><a:srgbClr val="5B9BD5"/></a:accent5>
<a:accent6><a:srgbClr val="70AD47"/></a:accent6>
<a:hlink><a:srgbClr val="0563C1"/></a:hlink>
<a:folHlink><a:srgbClr val="954F72"/></a:folHlink></a:clrScheme>
<a:fontScheme name="Office">
<a:majorFont><a:latin typeface="Calibri Light"/><a:ea typeface=""/>
<a:cs typeface=""/></a:majorFont>
<a:minorFont><a:latin typeface="Calibri"/><a:ea typeface=""/>
<a:cs typeface=""/></a:minorFont></a:fontScheme>
<a:fmtScheme name="Office"><a:fillStyleLst>
<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
<a:gradFill rotWithShape="1"><a:gsLst>
<a:gs pos="0"><a:schemeClr val="phClr"><a:tint val="100000"/>
</a:schemeClr></a:gs><a:gs pos="100000"><a:schemeClr val="phClr">
<a:shade val="100000"/></a:schemeClr></a:gs></a:gsLst>
<a:lin ang="5400000" scaled="0"/></a:gradFill>
<a:gradFill rotWithShape="1"><a:gsLst>
<a:gs pos="0"><a:schemeClr val="phClr"><a:tint val="100000"/>
</a:schemeClr></a:gs><a:gs pos="100000"><a:schemeClr val="phClr">
<a:shade val="100000"/></a:schemeClr></a:gs></a:gsLst>
<a:lin ang="5400000" scaled="0"/></a:gradFill></a:fillStyleLst>
<a:lnStyleLst><a:ln><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
<a:prstDash val="solid"/></a:ln>
<a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
<a:prstDash val="solid"/></a:ln>
<a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
<a:prstDash val="solid"/></a:ln></a:lnStyleLst>
<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle>
<a:effectStyle><a:effectLst/></a:effectStyle>
<a:effectStyle><a:effectLst/><a:scene3d>
<a:camera prst="orthographicFront"/><a:lightRig rig="threePt" dir="t"/>
</a:scene3d><a:sp3d/></a:effectStyle></a:effectStyleLst>
<a:bgFillStyleLst>
<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
<a:solidFill><a:schemeClr val="phClr"><a:tint val="95000"/>
</a:schemeClr></a:solidFill>
<a:gradFill rotWithShape="1"><a:gsLst><a:gs pos="0"><a:schemeClr val="phClr">
<a:tint val="100000"/></a:schemeClr></a:gs><a:gs pos="100000">
<a:schemeClr val="phClr"><a:shade val="100000"/></a:schemeClr></a:gs>
</a:gsLst><a:lin ang="5400000" scaled="0"/></a:gradFill>
</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>'''

_SP_TREE_HEAD = ('<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/>'
                 '<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr>'
                 '<a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
                 '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/>'
                 '</a:xfrm></p:grpSpPr>')


def _ph_sp(sp_id: int, name: str, ph_type: str, idx: str, x: int, y: int,
           cx: int, cy: int, paragraphs: str) -> str:
    idx_attr = f' idx="{idx}"' if idx else ""
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{sp_id}" name="{name}"/>'
            f'<p:cNvSpPr txBox="1"/><p:nvPr><p:ph type="{ph_type}"'
            f'{idx_attr}/></p:nvPr></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/>'
            f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square"><a:normAutofit/>'
            f'</a:bodyPr><a:lstStyle/>{paragraphs}</p:txBody></p:sp>')


def _para(text: str, size: int, bold: bool = False, level: int = 0,
          bullet: bool = True, align: str = "") -> str:
    """One a:p; bullets indent by level, plain paragraphs center when
    asked (the title slide)."""
    ppr = ""
    if bullet:
        mar_l = 228600 * (level + 1)
        ppr = (f'<a:pPr marL="{mar_l}" indent="-228600">'
               f'<a:buFont typeface="Arial" pitchFamily="34" charset="0"/>'
               f'<a:buChar char="\u2022"/></a:pPr>')
    else:
        ppr = f'<a:pPr{" algn=\u0022ctr\u0022" if align == "ctr" else ""}/>'
    bold_attr = ' b="1"' if bold else ""
    color = ('<a:solidFill><a:srgbClr val="1F3864"/></a:solidFill>'
             if bold else "")
    rpr = (f'<a:rPr lang="en-US" sz="{size}"{bold_attr} dirty="0">'
           f'{color}</a:rPr>')
    return f'<a:p>{ppr}<a:r>{rpr}<a:t>{_xml(text)}</a:t></a:r></a:p>'


def _slide_xml(slide: dict) -> str:
    layout = str(slide.get("layout") or "").lower()
    title = str(slide.get("title") or "")
    if not title:
        raise ValueError("every slide needs a title")
    if layout == "title":
        subtitle = str(slide.get("subtitle") or "")
        paras = (_para(title, 4400, bold=True, bullet=False, align="ctr")
                 + (_para(subtitle, 2000, bullet=False, align="ctr")
                    if subtitle else _para("", 1400, bullet=False)))
        sp = _ph_sp(2, "Title", "title", "", 914400, 2400000, 10156400,
                    1600000, paras)
        body = _ph_sp(3, "Subtitle", "body", "1", 914400, 4100000,
                      10156400, 1600000, _para("", 1400, bullet=False))
    else:
        bullets = slide.get("bullets") or []
        if not isinstance(bullets, list):
            raise ValueError("slide.bullets must be a list")
        paras = ""
        for b in bullets:
            if isinstance(b, dict):
                text = str(b.get("text") or "")
                level = max(0, min(3, int(b.get("level") or 0)))
            else:
                text, level = str(b), 0
            paras += _para(text, 2000 if level == 0 else 1700,
                           level=level)
        if not paras:
            paras = _para("", 1800, bullet=False)
        sp = _ph_sp(2, "Title", "title", "", 838200, 365125, 10515600,
                    1325563, _para(title, 3600, bold=True, bullet=False))
        body = _ph_sp(3, "Content", "body", "1", 838200, 1905000, 10515600,
                      4400000, paras)
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:sld xmlns:a="{_NS_A}" xmlns:r="{_NS_ODR}" xmlns:p="{_NS_P}">'
            f'<p:cSld>{_SP_TREE_HEAD}{sp}{body}</p:spTree></p:cSld>'
            f'<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')


def _run_write_pptx(args: dict, ctx: ToolContext) -> ToolResult:
    slides = args["slides"]
    if not isinstance(slides, list) or not slides:
        return ToolResult("write_pptx", False,
                          {"error": "slides must be a non-empty list"},
                          "slides must be a non-empty list")
    try:
        slide_xmls = [_slide_xml(s) for s in slides]
    except ValueError as exc:
        return ToolResult("write_pptx", False, {"error": str(exc)},
                          str(exc))
    n = len(slides)
    p = _writer_path(str(args["path"]), ctx, ".pptx")
    ph_sp = _ph_sp
    master = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              f'<p:sldMaster xmlns:a="{_NS_A}" xmlns:r="{_NS_ODR}" '
              f'xmlns:p="{_NS_P}"><p:cSld><p:bg><p:bgRef idx="1001">'
              f'<a:schemeClr val="bg1"/></p:bgRef></p:bg>'
              f'{_SP_TREE_HEAD}'
              + ph_sp(2, "Title", "title", "", 838200, 365125, 10515600,
                      1325563, _para("", 3600, bullet=False))
              + ph_sp(3, "Body", "body", "1", 838200, 1905000, 10515600,
                      4400000, _para("", 1800, bullet=False))
              + '</p:spTree></p:cSld>'
              '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" '
              'accent1="accent1" accent2="accent2" accent3="accent3" '
              'accent4="accent4" accent5="accent5" accent6="accent6" '
              'hlink="hlink" folHlink="folHlink"/>'
              '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" '
              'r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>')
    layout = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              f'<p:sldLayout xmlns:a="{_NS_A}" xmlns:r="{_NS_ODR}" '
              f'xmlns:p="{_NS_P}" type="obj"><p:cSld>'
              f'{_SP_TREE_HEAD}'
              + ph_sp(2, "Title", "title", "", 838200, 365125, 10515600,
                      1325563, _para("", 3600, bullet=False))
              + ph_sp(3, "Body", "body", "1", 838200, 1905000, 10515600,
                      4400000, _para("", 1800, bullet=False))
              + '</p:spTree></p:cSld><p:clrMapOvr>'
              '<a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
    sld_ids = "".join(f'<p:sldId id="{256 + i}" r:id="rId{i + 2}"/>'
                      for i in range(n))
    presentation = (f'<?xml version="1.0" encoding="UTF-8" '
                    f'standalone="yes"?>'
                    f'<p:presentation xmlns:a="{_NS_A}" '
                    f'xmlns:r="{_NS_ODR}" xmlns:p="{_NS_P}">'
                    f'<p:sldMasterIdLst><p:sldMasterId id="2147483648" '
                    f'r:id="rId1"/></p:sldMasterIdLst>'
                    f'<p:sldIdLst>{sld_ids}</p:sldIdLst>'
                    f'<p:sldSz cx="{_EMU_W}" cy="{_EMU_H}"/>'
                    f'<p:notesSz cx="{_EMU_H}" cy="914400"/>'
                    f'</p:presentation>')
    members = [
        ("[Content_Types].xml", _content_types(
            [("/ppt/presentation.xml", f"{_PP_CT}.presentation.main+xml"),
             ("/ppt/slideMasters/slideMaster1.xml",
              f"{_PP_CT}.slideMaster+xml"),
             ("/ppt/slideLayouts/slideLayout1.xml",
              f"{_PP_CT}.slideLayout+xml")]
            + [(f"/ppt/slides/slide{i}.xml", f"{_PP_CT}.slide+xml")
               for i in range(1, n + 1)]
            + [("/ppt/theme/theme1.xml",
                "application/vnd.openxmlformats-officedocument.theme+xml"),
               ("/docProps/core.xml",
                "application/vnd.openxmlformats-package.core-properties+xml"),
               ("/docProps/app.xml", f"{_NS_ODR}/extended-properties")])),
        ("_rels/.rels", _rels([
            ("rId1", "officeDocument", "ppt/presentation.xml"),
            ("rId2", "core", "docProps/core.xml"),
            ("rId3", "app", "docProps/app.xml")])),
        ("docProps/core.xml", _core_props(p.stem)),
        ("docProps/app.xml", _APP_PROPS),
        ("ppt/presentation.xml", presentation),
        ("ppt/_rels/presentation.xml.rels", _rels(
            [("rId1", "slideMaster", "slideMasters/slideMaster1.xml")]
            + [(f"rId{i + 2}", "slide", f"slides/slide{i + 1}.xml")
               for i in range(n)]
            + [(f"rId{n + 2}", "theme", "theme/theme1.xml")])),
        ("ppt/slideMasters/slideMaster1.xml", master),
        ("ppt/slideMasters/_rels/slideMaster1.xml.rels", _rels([
            ("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml"),
            ("rId2", "theme", "../theme/theme1.xml")])),
        ("ppt/slideLayouts/slideLayout1.xml", layout),
        ("ppt/slideLayouts/_rels/slideLayout1.xml.rels", _rels([
            ("rId1", "slideMaster",
             "../slideMasters/slideMaster1.xml")])),
        ("ppt/theme/theme1.xml", _THEME),
    ]
    for i, xml in enumerate(slide_xmls, 1):
        members.append((f"ppt/slides/slide{i}.xml", xml))
        members.append((f"ppt/slides/_rels/slide{i}.xml.rels", _rels([
            ("rId1", "slideLayout",
             "../slideLayouts/slideLayout1.xml")])))
    _zip_write(p, members)
    return ToolResult("write_pptx", True, {
        "path": str(p), "slides": n,
        "titles": [str(s.get("title") or "")[:60] for s in slides],
    }, summary=f"wrote {p.name} ({n} slides)")


# --------------------------------------------------------------------------- #
# registration                                                                 #
# --------------------------------------------------------------------------- #

def register(registry) -> None:
    registry.register(Tool(
        "write_xlsx", "write a REAL Excel workbook (.xlsx): one or more "
        "sheets of rows. Cells are values (string/number/bool/date) or "
        "{v, format: currency|percent|int|date, bold, fill: RRGGBB} for "
        "highlighting. First row can be a bold frozen header. Use this "
        "for scorecards, comparisons, manifests — any tabular "
        "deliverable", [
            Param("path", "string", True, None,
                  "output filename (e.g. supplier_scorecard.xlsx); "
                  "written to the workspace"),
            Param("sheets", "array", True, None,
                  "list of {name, rows: [[cell,...],...], header: bool "
                  "(default true), widths: [n,...]}"),
        ], _run_write_xlsx, group="office"))
    registry.register(Tool(
        "write_docx", "write a REAL Word document (.docx): headings, "
        "paragraphs, bullet lists and tables — briefings, reviews, "
        "reports. **bold** spans inside text become bold runs", [
            Param("path", "string", True, None,
                  "output filename (e.g. executive_briefing.docx); "
                  "written to the workspace"),
            Param("blocks", "array", True, None,
                  "list of blocks: {type: heading, text, level 1-3} | "
                  "{type: paragraph, text} | {type: bullets, items: [str]} "
                  "| {type: table, header: [...], rows: [[...]]}"),
        ], _run_write_docx, group="office"))
    registry.register(Tool(
        "write_pptx", "write a REAL PowerPoint deck (.pptx): a title "
        "slide plus title-and-bullet slides (bullets may be strings or "
        "{text, level}) — presentations, program overviews, pitches", [
            Param("path", "string", True, None,
                  "output filename (e.g. program_deck.pptx); written "
                  "to the workspace"),
            Param("slides", "array", True, None,
                  "list of slides: {title, layout: title|content, "
                  "subtitle (title layout), bullets: [str | {text, "
                  "level}]}"),
        ], _run_write_pptx, group="office"))
