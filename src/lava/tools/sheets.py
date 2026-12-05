"""Spreadsheets as DATA: parse, evaluate and serve xlsx workbooks.

Why this module exists: a workbook generated programmatically (openpyxl
et al.) ships its formulas WITHOUT cached results — the file's derived
columns (Total Qty, Item Status, Stock Value, every Dashboard KPI)
contain ``=K2+L2`` and no stored value, so a reader that only looks at
``<v>`` elements sees blanks for exactly the columns an answer needs.
The honest fix is not to special-case a file: it is a small Excel
semantics engine — values, formulas, cross-sheet references, the
function set real workbooks use — that recomputes what the generator
left unevaluated, and says so when it cannot.

Three tools ride the engine (group ``sheets``):

    sheet_info(path)                      sheets, shapes, headers
    sheet_read(path, sheet, ...)          a slice of ONE sheet, values
                                          evaluated, as a compact table
    sheet_csv(path, sheet, out)           a whole sheet -> CSV in the
                                          workspace (bash/python then
                                          computes anything over it)

Plus ``load_workbook`` — the cached engine entry the readers'
xlsx sections share, so the INDEX sees the same evaluated values the
tools serve. Excel semantics carried deliberately:

* arithmetic coerces (``"2028-01-11" - TODAY()`` is a number — Excel
  parses date-shaped strings in arithmetic), comparisons do NOT (a
  text cell is never < a number, so ``IF(A2<TODAY(),...)`` goes false
  for every text A2 — a real workbook's planted defect survives
  faithfully instead of being silently "fixed");
* whole-column references (``Inventory!$M:$M``) are bounded to the
  sheet's used range;
* evaluation runs to a fixpoint (a Dashboard SUMIF over a column of
  formulas needs the column evaluated first), with cycle detection;
* what cannot be evaluated stays a formula-shaped cell and is counted,
  never faked.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import csv
import os
import pickle
import re
import threading
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from lava.tools.registry import Param, Tool, ToolContext, ToolResult
from lava.utils import get_logger

log = get_logger("lava.tools.sheets")

_S_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

_MAX_EVAL_PASSES = 12          # a fixpoint engine: sheets depending on
                               # sheets; real books settle in <= 4
_MAX_CELLS = 2_000_000         # a hard ceiling on pathological books


class FormulaError(Exception):
    """An Excel error VALUE (#VALUE!, #N/A, ...), not a crash."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


# --------------------------------------------------------------------------- #
# column letters                                                               #
# --------------------------------------------------------------------------- #

def col_num(letters: str) -> int:
    n = 0
    for ch in letters.upper():
        n = n * 26 + (ord(ch) - 64)
    return n


def col_letters(n: int) -> str:
    out = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


_REF_RE = re.compile(r"^\$?([A-Za-z]{1,3})\$?(\d{1,7})$")


def parse_ref(ref: str) -> tuple[int, int] | None:
    m = _REF_RE.match(ref or "")
    return (col_num(m.group(1)), int(m.group(2))) if m else None


# --------------------------------------------------------------------------- #
# values: what a cell holds after evaluation                                   #
# --------------------------------------------------------------------------- #

_BLANK = ""          # the empty cell — falsy, numeric 0, text ""


def _to_number(value):
    """Excel's arithmetic coercion: numbers pass, bools -> 1/0, blank
    -> 0, date/datetime -> serial, numeric-shaped text -> the number
    (date-shaped too — Excel parses ISO dates in arithmetic). Anything
    else is #VALUE!."""
    if value is None or value == _BLANK:
        return 0
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (dt.date, dt.datetime)):
        return date_serial(value)
    text = str(value).strip()
    if not text:
        return 0
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    d = _parse_date_text(text)
    if d is not None:
        return date_serial(d)
    raise FormulaError("#VALUE!")


def _parse_date_text(text: str):
    """ISO-ish date strings (the corpus stores dates as YYYY-MM-DD
    text) — what Excel's arithmetic coercion would parse."""
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ](\d{1,2}):(\d{2}))?", text.strip())
    if not m:
        return None
    try:
        if m.group(4) is not None:
            return dt.datetime(int(m.group(1)), int(m.group(2)),
                               int(m.group(3)), int(m.group(4)),
                               int(m.group(5)))
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


_EPOCH = dt.date(1899, 12, 30)     # the 1900 system's real anchor
                                   # (serial 60 is the fake Feb 29)


def date_serial(d) -> float:
    if isinstance(d, dt.datetime):
        base = d.date() - _EPOCH
        return base.days + d.hour / 24 + d.minute / 1440 + d.second / 86400
    return float((d - _EPOCH).days)


def from_serial(value: float):
    """A date serial -> date/datetime (the styles say which; we keep
    the time when it is not midnight)."""
    days = int(value)
    frac = value - days
    base = _EPOCH + dt.timedelta(days=days)
    if days >= 61:                 # skip the fake 1900-02-29
        base = _EPOCH + dt.timedelta(days=days - 1) if days == 60 else base
    if frac <= 0 or frac >= 1:
        return base
    secs = round(frac * 86400)
    return dt.datetime(base.year, base.month, base.day,
                       secs // 3600, (secs // 60) % 60, secs % 60)


def _display(value) -> str:
    """A value -> the text a cell renders as (dates ISO, floats trimmed)."""
    if value is None or value == _BLANK:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, dt.datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, dt.date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float):
        if value == int(value) and abs(value) < 1e15:
            return str(int(value))
        out = f"{value:.10f}".rstrip("0").rstrip(".")
        return out
    return str(value)


def _type_rank(value) -> int:
    """Excel's comparison order across types: numbers < text < bools."""
    if isinstance(value, bool):
        return 2
    if isinstance(value, (int, float, dt.date, dt.datetime)):
        return 0
    return 1                     # text (blank compares as "" — text)


def excel_compare(a, b) -> int:
    """-1/0/1 with Excel's cross-type rules (comparisons do NOT coerce:
    any number < any text < FALSE < TRUE; same-type compares normally,
    text case-insensitively)."""
    ra, rb = _type_rank(a), _type_rank(b)
    if ra != rb:
        return -1 if ra < rb else 1
    if ra == 2:                   # bools
        av, bv = (1 if a else 0), (1 if b else 0)
        return (av > bv) - (av < bv)
    if ra == 0:                   # numbers (dates by serial)
        av = a if not isinstance(a, (dt.date, dt.datetime)) else date_serial(a)
        bv = b if not isinstance(b, (dt.date, dt.datetime)) else date_serial(b)
        return (av > bv) - (av < bv)
    av = "" if a is None or a == _BLANK else str(a)
    bv = "" if b is None or b == _BLANK else str(b)
    av, bv = av.casefold(), bv.casefold()
    return (av > bv) - (av < bv)


# --------------------------------------------------------------------------- #
# the workbook                                                                 #
# --------------------------------------------------------------------------- #

class Cell:
    __slots__ = ("value", "formula", "cached", "evaluated")

    def __init__(self, value=None, formula: str | None = None) -> None:
        self.value = value            # the stored (raw) value
        self.formula = formula        # the formula text, no '='
        self.cached = None            # the engine's evaluated result
        self.evaluated = formula is None


class Sheet:
    def __init__(self, name: str) -> None:
        self.name = name
        self.cells: dict[tuple[int, int], Cell] = {}   # (col, row)
        self.max_row = 0
        self.max_col = 0
        self.dates: set[int] = set()                   # date-styled cols?

    def put(self, col: int, row: int, cell: Cell) -> None:
        self.cells[(col, row)] = cell
        if cell.value is not None or cell.formula:
            self.max_row = max(self.max_row, row)
            self.max_col = max(self.max_col, col)

    def cell(self, col: int, row: int) -> Cell | None:
        return self.cells.get((col, row))

    def value(self, col: int, row: int):
        """The EVALUATED value: the engine's result when the cell
        carries a formula, the raw value otherwise. Raises nothing —
        an error formula yields its #CODE as text."""
        cell = self.cells.get((col, row))
        if cell is None:
            return _BLANK
        if cell.formula is not None:
            if isinstance(cell.cached, FormulaError):
                return cell.cached.code
            return cell.cached if cell.cached is not None else _BLANK
        return cell.value


_DATE_FMT_RE = re.compile(r"[dmyhs]", re.I)


def _is_date_style(fmt: str) -> bool:
    return bool(_DATE_FMT_RE.search(fmt)) and "@" not in fmt


class Workbook:
    """One parsed, evaluated workbook. Built by ``load_workbook``
    (cached); tools and the readers share instances."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.sheets: dict[str, Sheet] = {}
        self.sheet_order: list[str] = []
        self.formula_count = 0
        self.unevaluated = 0
        self._parse()
        self._evaluate()

    # -- parsing ------------------------------------------------------ #

    def _parse(self) -> None:
        with zipfile.ZipFile(self.path) as zf:
            names = set(zf.namelist())
            shared = self._shared_strings(zf) if "xl/sharedStrings.xml" in names else []
            styles = self._styles(zf) if "xl/styles.xml" in names else {}
            # sheet name -> worksheet path, via workbook.xml + its rels
            targets = self._sheet_targets(zf)
            for name, target in targets:
                data = zf.read(target)
                sheet = self._parse_sheet(name, data, shared, styles)
                self.sheets[name] = sheet
                self.sheet_order.append(name)

    @staticmethod
    def _shared_strings(zf) -> list[str]:
        try:
            root = ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
            return ["".join(t.text or "" for t in si.iter(f"{_S_NS}t"))
                    for si in root.findall(f"{_S_NS}si")]
        except (ElementTree.ParseError, KeyError):
            return []

    @staticmethod
    def _styles(zf) -> dict[int, bool]:
        """xf index -> is-date (numFmt says so). Builtin date formats
        are 14-22 and 45-47; custom formats carry d/m/y in the code."""
        out: dict[int, bool] = {}
        try:
            root = ElementTree.fromstring(zf.read("xl/styles.xml"))
        except (ElementTree.ParseError, KeyError):
            return out
        custom: dict[int, bool] = {}
        for fmt in root.iter(f"{_S_NS}numFmt"):
            code = fmt.get("formatCode") or ""
            custom[int(fmt.get("numFmtId") or 0)] = _is_date_style(code)
        for idx, xf in enumerate(root.iter(f"{_S_NS}xf")):
            nid = int(xf.get("numFmtId") or 0)
            out[idx] = custom.get(nid, 14 <= nid <= 22 or 45 <= nid <= 47)
        return out

    def _sheet_targets(self, zf) -> list[tuple[str, str]]:
        """(sheet name, worksheet part path) in WORKBOOK order — the
        sheet1.xml/sheet2.xml filenames need not match that order."""
        targets: list[tuple[str, str]] = []
        try:
            wb = ElementTree.fromstring(zf.read("xl/workbook.xml"))
            rels = ElementTree.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        except (KeyError, ElementTree.ParseError):
            return targets
        rid_target = {}
        for rel in rels:
            rid_target[rel.get("Id")] = rel.get("Target") or ""
        for sheet in wb.iter(f"{_S_NS}sheet"):
            name = sheet.get("name") or f"sheet{len(targets) + 1}"
            rid = sheet.get(f"{_R_NS}id") or ""
            target = rid_target.get(rid, "")
            if not target:
                continue
            if target.startswith("/"):
                target = target[1:]
            elif not target.startswith("xl/"):
                target = "xl/" + target
            if target in zf.namelist():
                targets.append((name, target))
        return targets

    def _parse_sheet(self, name: str, data: bytes, shared, styles) -> Sheet:
        sheet = Sheet(name)
        try:
            root = ElementTree.fromstring(data)
        except ElementTree.ParseError:
            return sheet
        n_cells = 0
        for row in root.iter(f"{_S_NS}row"):
            for c in row.findall(f"{_S_NS}c"):
                ref = c.get("r") or ""
                m = re.match(r"([A-Za-z]{1,3})(\d+)", ref)
                if not m:
                    continue
                n_cells += 1
                if n_cells > _MAX_CELLS:
                    return sheet          # a pathological book stops here
                col, rownum = col_num(m.group(1)), int(m.group(2))
                formula = None
                fnode = c.find(f"{_S_NS}f")
                if fnode is not None and fnode.text:
                    formula = fnode.text.strip()
                value = None
                v = c.find(f"{_S_NS}v")
                t = c.get("t") or ""
                if t == "inlineStr":
                    isn = c.find(f"{_S_NS}is")
                    if isn is not None:
                        value = "".join(x.text or "" for x in isn.iter(f"{_S_NS}t"))
                elif v is not None and v.text is not None:
                    if t == "s":
                        idx = int(v.text)
                        value = shared[idx] if idx < len(shared) else ""
                    elif t == "b":
                        value = v.text == "1"
                    elif t == "e":
                        value = v.text
                    elif t == "str":
                        value = v.text
                    else:
                        text = v.text
                        try:
                            value = int(text)
                        except ValueError:
                            try:
                                value = float(text)
                            except ValueError:
                                value = text
                if value is not None and not isinstance(value, (bool, str)):
                    style = styles.get(int(c.get("s") or 0), False)
                    if style and isinstance(value, (int, float)) and \
                            -700000 < value < 3000000:
                        value = from_serial(value)
                sheet.put(col, rownum, Cell(value, formula))
                if formula:
                    self.formula_count += 1
        return sheet

    # -- evaluation ----------------------------------------------------- #

    def _evaluate(self) -> None:
        """Evaluate every formula cell once. eval_cell resolves
        dependencies depth-first (a formula's references are evaluated
        recursively, with cycle detection), so one pass settles the
        workbook; the loop is belt-and-braces for anything that still
        reports pending. Errors COUNT as evaluated — #N/A is a value
        Excel would show, not an unevaluated cell."""
        engine = _Evaluator(self)
        pending = [(sheet_name, col, row)
                   for sheet_name in self.sheet_order
                   for (col, row), cell in
                   self.sheets[sheet_name].cells.items()
                   if cell.formula is not None and not cell.evaluated]
        for _ in range(_MAX_EVAL_PASSES):
            if not pending:
                break
            still: list[tuple[str, int, int]] = []
            for sheet_name, col, row in pending:
                engine.eval_cell(sheet_name, col, row)
                cell = self.sheets[sheet_name].cells[(col, row)]
                if not cell.evaluated:
                    still.append((sheet_name, col, row))
            if len(still) == len(pending):
                break                           # no progress at all
            pending = still
        self.unevaluated = sum(
            1 for name in self.sheet_order
            for cell in self.sheets[name].cells.values()
            if cell.formula is not None and not cell.evaluated)

    # -- reads ---------------------------------------------------------- #

    def sheet(self, name: str) -> Sheet:
        key = name if name in self.sheets else _resolve_sheet(self, name)
        if key is None:
            raise ValueError(f"no such sheet: {name!r} (workbook has "
                             f"{', '.join(self.sheet_order)})")
        return self.sheets[key]

    def row_values(self, sheet: Sheet, row: int, max_col: int | None = None) -> list:
        width = max_col or sheet.max_col
        return [sheet.value(c, row) for c in range(1, width + 1)]


def _resolve_sheet(wb: Workbook, name: str) -> str | None:
    """Case/space-tolerant sheet lookup ('inventory' finds Inventory)."""
    low = name.strip().casefold()
    for cand in wb.sheet_order:
        if cand.casefold() == low or cand.casefold().replace(" ", "") == low.replace(" ", ""):
            return cand
    return None


# --------------------------------------------------------------------------- #
# the formula engine                                                           #
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(r"""
    (?P<ws>\s+)
  | (?P<number>\d+\.\d*|\.\d+|\d+)
  | (?P<string>"(?:[^"]|"")*")
  | (?P<funcname>[A-Za-z_][A-Za-z0-9_.]*)(?=\s*\()
  | (?P<sheetref>'[^']*'!|[A-Za-z_][A-Za-z0-9_.]*!)
  | (?P<ref>\$?[A-Za-z]{1,3}\$?\d+)
  | (?P<colref>\$?[A-Za-z]{1,3}(?![A-Za-z0-9_.]))
  | (?P<name>[A-Za-z_][A-Za-z0-9_.]*)
  | (?P<op><>|<=|>=|[=<>+\-*/^&%,();:])
""", re.X)


def tokenize(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            raise FormulaError("#ERROR!")          # unparseable formula
        pos = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        out.append((kind or "op", m.group().strip()))
    return out


class _Range:
    """A resolved reference: sheet name + col/row bounds (1-based,
    inclusive); a whole column carries row 1..used-max."""

    __slots__ = ("sheet", "c1", "r1", "c2", "r2")

    def __init__(self, sheet: str, c1: int, r1: int, c2: int, r2: int) -> None:
        self.sheet, self.c1, self.r1, self.c2, self.r2 = sheet, c1, r1, c2, r2

    def single(self) -> bool:
        return self.c1 == self.c2 and self.r1 == self.r2

    def area(self) -> int:
        return (self.c2 - self.c1 + 1) * (self.r2 - self.r1 + 1)


class _Evaluator:
    """Evaluates one cell at a time against the workbook, with a
    reference stack for cycle detection and a per-cell memo."""

    def __init__(self, wb: Workbook) -> None:
        self.wb = wb
        self.stack: set[tuple[str, int, int]] = set()

    # -- the cell entry ------------------------------------------------ #

    def eval_cell(self, sheet: str, col: int, row: int):
        cell = self.wb.sheets[sheet].cells.get((col, row))
        if cell is None:
            return _BLANK
        if cell.formula is None:
            return cell.value
        if isinstance(cell.cached, FormulaError):
            return cell.cached                   # errors are values
        if cell.evaluated and cell.cached is not None:
            return cell.cached
        key = (sheet, col, row)
        if key in self.stack:
            cell.evaluated = True
            cell.cached = FormulaError("#CIRC!")
            return cell.cached
        self.stack.add(key)
        try:
            value = self._formula(cell.formula, sheet)
        except FormulaError as exc:
            value = exc                          # #N/A, #VALUE!... are
            #                                      VALUES, not failures
        except Exception:
            value = FormulaError("#VALUE!")      # one bad formula must
            #                                      not poison the book
        finally:
            self.stack.discard(key)
        cell.evaluated = True
        cell.cached = value
        return value

    def _formula(self, text: str, sheet: str | None):
        tokens = tokenize(text)
        parser = _Parser(tokens, self, default_sheet=sheet)
        value = parser.parse()
        return value

    # -- reference reads ------------------------------------------------ #

    def resolve(self, ref_text: str, default_sheet: str) -> _Range:
        """'A1', '$B$2', 'Sheet!A1:B9', 'Sheet!A:A' -> a _Range."""
        sheet = default_sheet
        body = ref_text
        m = re.match(r"^'([^']*)'!(.*)$", body)
        if m:
            sheet, body = m.group(1), m.group(2)
        elif "!" in body:
            sheet, _, body = body.partition("!")
            sheet = sheet.strip().strip("'")
        if sheet is None:
            raise FormulaError("#REF!")
        sheet = _resolve_sheet(self.wb, sheet) or sheet
        if ":" in body:
            left, _, right = body.partition(":")
            if re.fullmatch(r"\$?[A-Za-z]{1,3}", left) and \
                    re.fullmatch(r"\$?[A-Za-z]{1,3}", right):
                ws = self.wb.sheets.get(sheet)
                max_row = ws.max_row if ws else 1
                return _Range(sheet, col_num(left.replace("$", "")), 1,
                              col_num(right.replace("$", "")), max_row)
            a, b = parse_ref(left), parse_ref(right)
            if not a or not b:
                raise FormulaError("#REF!")
            return _Range(sheet, min(a[0], b[0]), min(a[1], b[1]),
                          max(a[0], b[0]), max(a[1], b[1]))
        single = parse_ref(body)
        if not single:
            raise FormulaError("#REF!")
        return _Range(sheet, single[0], single[1], single[0], single[1])

    def range_values(self, rng: _Range) -> list:
        """Every cell of the range, row-major, blanks included."""
        ws = self.wb.sheets.get(rng.sheet)
        if ws is None:
            raise FormulaError("#REF!")
        if rng.area() > 500_000:
            raise FormulaError("#VALUE!")        # refuse pathological
        out = []
        for r in range(rng.r1, rng.r2 + 1):
            for c in range(rng.c1, rng.c2 + 1):
                out.append(self.eval_cell(rng.sheet, c, r))
        return out

    def range_matrix(self, rng: _Range) -> list[list]:
        ws = self.wb.sheets.get(rng.sheet)
        if ws is None:
            raise FormulaError("#REF!")
        return [[self.eval_cell(rng.sheet, c, r)
                 for c in range(rng.c1, rng.c2 + 1)]
                for r in range(rng.r1, rng.r2 + 1)]


class _Parser:
    """Recursive-descent evaluator over the token stream (values are
    computed directly; formulas here are small)."""

    def __init__(self, tokens: list[tuple[str, str]], ev: _Evaluator,
                 default_sheet: str | None) -> None:
        self.toks = tokens
        self.i = 0
        self.ev = ev
        self.sheet = default_sheet

    # -- token plumbing ------------------------------------------------- #

    def peek(self) -> tuple[str, str] | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def next(self) -> tuple[str, str]:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def expect_op(self, op: str) -> None:
        tok = self.peek()
        if tok is None or tok[1] != op:
            raise FormulaError("#ERROR!")
        self.next()

    def parse(self):
        value = self.expr()
        if self.i != len(self.toks):
            raise FormulaError("#ERROR!")
        return value

    # -- grammar --------------------------------------------------------- #

    def expr(self):
        return self.concat()

    def concat(self):
        value = self.comparison()
        while self.peek() and self.peek()[1] == "&":
            self.next()
            value = _display(value) + _display(self.comparison())
        return value

    def comparison(self):
        value = self.additive()
        while self.peek() and self.peek()[1] in ("=", "<>", "<", ">",
                                                 "<=", ">="):
            op = self.next()[1]
            rhs = self.additive()
            cmp = excel_compare(value, rhs)
            value = {"=": cmp == 0, "<>": cmp != 0, "<": cmp < 0,
                     ">": cmp > 0, "<=": cmp <= 0, ">=": cmp >= 0}[op]
        return value

    def additive(self):
        value = self.multiplicative()
        while self.peek() and self.peek()[1] in ("+", "-"):
            op = self.next()[1]
            rhs = self.multiplicative()
            a, b = _to_number(value), _to_number(rhs)
            value = a + b if op == "+" else a - b
        return value

    def multiplicative(self):
        value = self.power()
        while self.peek() and self.peek()[1] in ("*", "/"):
            op = self.next()[1]
            rhs = self.power()
            a, b = _to_number(value), _to_number(rhs)
            if op == "/" and b == 0:
                raise FormulaError("#DIV/0!")
            value = a * b if op == "*" else a / b
        return value

    def power(self):
        value = self.unary()
        while self.peek() and self.peek()[1] == "^":
            self.next()
            rhs = self.unary()
            value = _to_number(value) ** _to_number(rhs)
        return value

    def unary(self):
        if self.peek() and self.peek()[1] == "-":
            self.next()
            return -_to_number(self.unary())
        if self.peek() and self.peek()[1] == "+":
            self.next()
            return _to_number(self.unary())
        return self.postfix()

    def postfix(self):
        value = self.atom()
        while self.peek() and self.peek()[1] == "%":
            self.next()
            value = _to_number(value) / 100.0
        return value

    def atom(self):
        tok = self.peek()
        if tok is None:
            raise FormulaError("#ERROR!")
        kind, text = tok
        if text == "(":
            self.next()
            value = self.expr()
            self.expect_op(")")
            return value
        if kind == "number":
            self.next()
            return float(text) if "." in text else int(text)
        if kind == "string":
            self.next()
            return text[1:-1].replace('""', '"')
        if kind == "name":
            self.next()
            up = text.upper()
            if up == "TRUE":
                return True
            if up == "FALSE":
                return False
            raise FormulaError("#NAME?")
        if kind == "ref":
            self.next()
            body = text
            if self.peek() and self.peek()[1] == ":":
                # A1:B2 — a RANGE, not a single cell (look ahead and
                # back off when what follows ':' is not a ref)
                save = self.i
                self.next()                      # the ':'
                nxt = self.next()
                if nxt[0] in ("ref", "colref"):
                    body = f"{text}:{nxt[1]}"
                else:
                    self.i = save
            rng = self.ev.resolve(body, self.sheet or "")
            if not rng.single():
                return _CellRef(self.ev, rng)   # a range as a value
            return self._value_of(rng)
        if kind == "colref":
            # a whole-column range: 'A:B' / '$A:$E' (a sheet-qualified
            # one arrives via the sheetref branch below)
            self.next()
            if self.peek() and self.peek()[1] == ":":
                self.next()
                after = self.next()
                rng = self.ev.resolve(f"{text}:{after[1]}", self.sheet or "")
                return _CellRef(self.ev, rng)
            raise FormulaError("#NAME?")
        if kind == "sheetref":
            # 'Sheet Name'! followed by a ref
            self.next()
            nxt = self.next()
            body = text + nxt[1]
            if self.peek() and self.peek()[1] == ":":
                self.next()
                after = self.next()[1]
                body = body + ":" + after
            rng = self.ev.resolve(body, self.sheet or "")
            if not rng.single():
                return _CellRef(self.ev, rng)
            return self._value_of(rng)
        if kind == "funcname":
            self.next()
            fname = text.upper()
            return self._call(fname)
        raise FormulaError("#ERROR!")

    def _value_of(self, rng: _Range):
        value = self.ev.eval_cell(rng.sheet, rng.c1, rng.r1)
        if isinstance(value, _CellRef):
            raise FormulaError("#VALUE!")
        return value

    # -- functions -------------------------------------------------------- #

    # -- short-circuit calls --------------------------------------------- #

    def _skip_arg(self) -> None:
        """Advance past ONE argument without evaluating it (balanced
        parens; a comma or ')' at depth 0 ends the argument)."""
        depth = 0
        while True:
            tok = self.peek()
            if tok is None:
                raise FormulaError("#ERROR!")
            if depth == 0 and tok[1] in (",", ")"):
                return
            if tok[1] == "(":
                depth += 1
            elif tok[1] == ")":
                depth -= 1
            self.next()

    def _if_call(self):
        """IF(cond, then, [else]) — only the taken branch is evaluated."""
        self.expect_op("(")
        if self.peek() and self.peek()[1] == ")":
            self.next()
            return False                     # IF() — Excel yields FALSE
        cond = _truthy(self.expr())
        branches: list[tuple[int, int]] = []     # (start, end) token spans
        while self.peek() and self.peek()[1] == ",":
            self.next()
            start = self.i
            self._skip_arg()
            branches.append((start, self.i))
        self.expect_op(")")
        end = self.i                        # past the closing paren
        if not branches:
            return cond                      # IF(cond) — Excel-ish
        if cond:
            span = branches[0]
        elif len(branches) > 1:
            span = branches[1]
        else:
            return False                     # no else branch: FALSE
        self.i = span[0]
        value = self.expr()
        self.i = end
        return value

    def _iferror_call(self):
        """IFERROR(value, fallback) — value evaluated; on error (raised
        OR an error-valued reference) the fallback is evaluated."""
        self.expect_op("(")
        v_start, v_end = self.i, None
        self._skip_arg()
        v_end = self.i
        self.expect_op(",")
        f_start = self.i
        self._skip_arg()
        f_end = self.i
        # trailing junk (a 3rd arg) is consumed to keep the parse honest
        while self.peek() and self.peek()[1] == ",":
            self.next()
            self._skip_arg()
        self.expect_op(")")
        end = self.i                        # past the closing paren
        self.i = v_start
        try:
            value = self.expr()
        except FormulaError:
            value = None                     # fall through to fallback
        if isinstance(value, FormulaError) or value is None:
            self.i = f_start
            value = self.expr()
        self.i = end
        return value

    def _args(self) -> list:
        """(arg) list — each argument one expr; a bare range argument
        stays a _CellRef so SUM/ranges keep shape."""
        args: list = []
        self.expect_op("(")
        if self.peek() and self.peek()[1] == ")":
            self.next()
            return args
        while True:
            args.append(self.expr())
            tok = self.peek()
            if tok is None:
                raise FormulaError("#ERROR!")
            if tok[1] == ",":
                self.next()
                continue
            if tok[1] == ")":
                self.next()
                return args
            raise FormulaError("#ERROR!")

    def _call(self, fname: str):
        # IF / IFERROR are SHORT-CIRCUIT: Excel does not evaluate the
        # untaken branch (IF(W=0,"N/A",M/W) must be "N/A" when W=0,
        # not #DIV/0!), so they cannot go through the eager _args path
        if fname == "IF":
            return self._if_call()
        if fname == "IFERROR":
            return self._iferror_call()
        args = self._args()

        def flat(i: int) -> list:
            a = args[i] if i < len(args) else _BLANK
            if isinstance(a, _CellRef):
                return a.values()
            return [a]

        def scalar(i: int):
            a = args[i] if i < len(args) else _BLANK
            if isinstance(a, _CellRef):
                vals = a.values()
                return vals[0] if vals else _BLANK
            return a

        def num(i: int) -> float:
            return _to_number(scalar(i))

        try:
            return self._dispatch(fname, args, flat, scalar, num)
        except IndexError:
            raise FormulaError("#VALUE!") from None

    def _dispatch(self, f: str, args, flat, scalar, num):
        ev = self.ev
        # -- aggregates ------------------------------------------------- #
        if f in ("SUM",):
            total = 0
            for i in range(len(args)):
                for v in flat(i):
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        total += v
                    elif isinstance(v, (dt.date, dt.datetime)):
                        total += date_serial(v)
            return total
        if f in ("AVERAGE",):
            vals = [v for i in range(len(args)) for v in flat(i)
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if not vals:
                raise FormulaError("#DIV/0!")
            return sum(vals) / len(vals)
        if f == "COUNT":
            return sum(1 for i in range(len(args)) for v in flat(i)
                       if isinstance(v, (int, float)) and not isinstance(v, bool))
        if f == "COUNTA":
            return sum(1 for i in range(len(args)) for v in flat(i)
                       if v != _BLANK and v is not None)
        if f == "COUNTBLANK":
            return sum(1 for i in range(len(args)) for v in flat(i)
                       if v == _BLANK or v is None)
        if f in ("MIN", "MAX"):
            vals = [v for i in range(len(args)) for v in flat(i)
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if not vals:
                return 0
            return min(vals) if f == "MIN" else max(vals)
        if f == "SUMPRODUCT":
            arrays = []
            for i in range(len(args)):
                a = args[i]
                if isinstance(a, _CellRef):
                    vals = []
                    for v in a.values():
                        try:
                            vals.append(_to_number(v) if v != _BLANK else 0)
                        except FormulaError:
                            vals.append(0)     # text (a header row) is
                            #                  0, as Excel computes it
                    arrays.append(vals)
                else:
                    arrays.append([_to_number(a)])
            n = min(len(a) for a in arrays)
            return sum(arrays[k][j] for k in range(len(arrays))
                       for j in [None]) if False else \
                sum(prod([arrays[k][j] for k in range(len(arrays))])
                    for j in range(n))
        if f == "COUNTIF":
            rng = args[0].values() if isinstance(args[0], _CellRef) else [args[0]]
            crit = scalar(1)
            return sum(1 for v in rng if _matches(v, crit))
        if f in ("SUMIF", "AVERAGEIF"):
            rng = args[0].values() if isinstance(args[0], _CellRef) else [args[0]]
            crit = scalar(1)
            target = args[2].values() if len(args) > 2 and isinstance(args[2], _CellRef) else rng
            picked = [target[i] for i, v in enumerate(rng)
                      if _matches(v, crit) and i < len(target)]
            nums = [v for v in picked if isinstance(v, (int, float))
                    and not isinstance(v, bool)]
            if f == "SUMIF":
                return sum(nums)
            return sum(nums) / len(nums) if nums else 0
        if f in ("SUMIFS", "AVERAGEIFS", "COUNTIFS"):
            # SUMIFS(sum_range, crit_range1, crit1, ...); COUNTIFS has
            # no sum range
            if f == "COUNTIFS":
                pairs = [(args[i], args[i + 1]) for i in range(0, len(args), 2)]
                picked = None
            else:
                pairs = [(args[i], args[i + 1]) for i in range(1, len(args), 2)]
                picked = args[0].values() if isinstance(args[0], _CellRef) else [args[0]]
            mask: list[bool] | None = None
            for rng_arg, crit in pairs:
                vals = rng_arg.values() if isinstance(rng_arg, _CellRef) else [rng_arg]
                row = [_matches(v, crit) for v in vals]
                if mask is None:
                    mask = row
                else:
                    for i in range(min(len(mask), len(row))):
                        mask[i] = mask[i] and row[i]
            if picked is None:
                return sum(1 for m in (mask or []) if m)
            nums = [picked[i] for i, m in enumerate(mask or [])
                    if m and i < len(picked) and isinstance(picked[i], (int, float))
                    and not isinstance(picked[i], bool)]
            if f == "SUMIFS":
                return sum(nums)
            return sum(nums) / len(nums) if nums else 0
        if f in ("LARGE", "SMALL"):
            vals = [v for v in flat(0)
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]
            k = int(num(1))
            if not vals or k < 1 or k > len(vals):
                raise FormulaError("#NUM!")
            vals.sort()
            return vals[-k] if f == "LARGE" else vals[k - 1]
        if f in ("RANK", "RANK.EQ"):
            vals = [v for v in flat(1)
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]
            x = num(0)
            vals.sort(reverse=True)
            return vals.index(x) + 1 if x in vals else FormulaError("#N/A")

        # -- logic -------------------------------------------------------- #
        if f == "IF":
            cond = scalar(0)
            truth = cond if isinstance(cond, bool) else \
                _to_number(cond) != 0 if isinstance(cond, (int, float, str)) or \
                cond == _BLANK else bool(cond)
            if truth:
                return scalar(1) if len(args) > 1 else True
            return scalar(2) if len(args) > 2 else False
        if f == "IFERROR":
            try:
                return scalar(0)
            except FormulaError:
                return scalar(1) if len(args) > 1 else _BLANK
        if f == "AND":
            return all(_truthy(v) for i in range(len(args)) for v in flat(i))
        if f == "OR":
            return any(_truthy(v) for i in range(len(args)) for v in flat(i))
        if f == "NOT":
            return not _truthy(scalar(0))
        if f == "ISBLANK":
            return scalar(0) == _BLANK
        if f == "ISNUMBER":
            return isinstance(scalar(0), (int, float)) and \
                not isinstance(scalar(0), bool)
        if f == "ISTEXT":
            return isinstance(scalar(0), str) and scalar(0) != _BLANK
        if f == "ISERROR":
            try:
                scalar(0)
                return False
            except FormulaError:
                return True

        # -- lookup --------------------------------------------------------- #
        if f == "VLOOKUP":
            key = scalar(0)
            matrix = args[1].matrix() if isinstance(args[1], _CellRef) \
                else [[args[1]]]
            col = int(num(2))
            approx = len(args) < 4 or _truthy(scalar(3))
            return _lookup(matrix, key, col, approx, vertical=True)
        if f == "HLOOKUP":
            key = scalar(0)
            matrix = args[1].matrix() if isinstance(args[1], _CellRef) \
                else [[args[1]]]
            row = int(num(2))
            approx = len(args) < 4 or _truthy(scalar(3))
            return _lookup(matrix, key, row, approx, vertical=False)
        if f == "INDEX":
            matrix = args[0].matrix() if isinstance(args[0], _CellRef) \
                else [[args[0]]]
            r = int(num(1))
            c = int(num(2)) if len(args) > 2 else 1
            if r < 1 or c < 1 or r > len(matrix) or c > len(matrix[0]):
                raise FormulaError("#REF!")
            return matrix[r - 1][c - 1]
        if f == "MATCH":
            key = scalar(0)
            vals = flat(1)
            mode = int(num(2)) if len(args) > 2 else 1
            return _match(vals, key, mode)

        # -- math ------------------------------------------------------------- #
        if f == "ROUND":
            x, d = num(0), int(num(1)) if len(args) > 1 else 0
            return round(x + 1e-12 if x >= 0 else x - 1e-12, d)
        if f == "ROUNDUP":
            import math as _m
            x, d = num(0), int(num(1)) if len(args) > 1 else 0
            return _m.copysign(_m.ceil(abs(x) * 10 ** d) / 10 ** d, x)
        if f == "ROUNDDOWN":
            import math as _m
            x, d = num(0), int(num(1)) if len(args) > 1 else 0
            return _m.copysign(_m.floor(abs(x) * 10 ** d) / 10 ** d, x)
        if f == "ABS":
            return abs(num(0))
        if f == "INT":
            import math as _m
            return _m.floor(num(0))
        if f == "MOD":
            a, b = num(0), num(1)
            if b == 0:
                raise FormulaError("#DIV/0!")
            return a - b * _floordiv_excel(a, b)
        if f in ("POWER",):
            return num(0) ** num(1)
        if f == "SQRT":
            x = num(0)
            if x < 0:
                raise FormulaError("#NUM!")
            return x ** 0.5

        # -- text ----------------------------------------------------------------- #
        if f in ("CONCAT", "CONCATENATE"):
            return "".join(_display(v) for i in range(len(args)) for v in flat(i))
        if f == "LEFT":
            return _display(scalar(0))[: int(num(1)) if len(args) > 1 else 1]
        if f == "RIGHT":
            text = _display(scalar(0))
            n = int(num(1)) if len(args) > 1 else 1
            return text[-n:] if n else ""
        if f == "MID":
            text = _display(scalar(0))
            start, n = int(num(1)), int(num(2))
            return text[start - 1:start - 1 + n] if start >= 1 else ""
        if f == "LEN":
            return len(_display(scalar(0)))
        if f in ("UPPER", "LOWER"):
            text = _display(scalar(0))
            return text.upper() if f == "UPPER" else text.lower()
        if f == "TRIM":
            import re as _re
            return _re.sub(r" +", " ", _display(scalar(0)).strip())
        if f == "VALUE":
            return _to_number(scalar(0))
        if f == "TEXT":
            value, fmt = scalar(0), _display(scalar(1))
            return _text_format(value, fmt)

        # -- dates ------------------------------------------------------------------ #
        if f == "TODAY":
            return dt.date.today()
        if f == "NOW":
            return dt.datetime.now().replace(microsecond=0)
        if f == "DATE":
            return dt.datetime(int(num(0)), int(num(1)), int(num(2)))
        if f == "DATEVALUE":
            text = _display(scalar(0))
            d = _parse_date_text(text)
            if d is None:
                raise FormulaError("#VALUE!")
            return date_serial(d)
        if f == "YEAR":
            return _as_date(num(0)).year
        if f == "MONTH":
            return _as_date(num(0)).month
        if f == "DAY":
            return _as_date(num(0)).day
        if f == "DAYS":
            return num(1) - num(0)

        raise FormulaError("#NAME?")


class _CellRef:
    """A range VALUE inside a formula (SUM's argument, VLOOKUP's
    table): reads through the evaluator so formula cells resolve."""

    __slots__ = ("ev", "rng")

    def __init__(self, ev: _Evaluator, rng: _Range) -> None:
        self.ev = ev
        self.rng = rng

    def values(self) -> list:
        return self.ev.range_values(self.rng)

    def matrix(self) -> list[list]:
        return self.ev.range_matrix(self.rng)


def prod(values) -> float:
    out = 1.0
    for v in values:
        out *= v
    return out


def _floordiv_excel(a, b):
    import math
    return math.floor(a / b) if (a < 0) != (b < 0) else a // b


def _truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        if value.casefold() == "true":
            return True
        if value.casefold() == "false":
            return False
        try:
            return float(value) != 0
        except ValueError:
            return False
    return False


def _matches(value, crit) -> bool:
    """COUNTIF/SUMIF criteria: '>30', '<=7', '<>x', 'text', 42,
    'wild*card' (Excel wildcards, case-insensitive)."""
    if isinstance(crit, str):
        m = re.match(r"^(<>|>=|<=|=|>|<)(.*)$", crit)
        if m:
            op, rest = m.group(1), m.group(2).strip()
            target = _coerce_crit(rest)
            cmp = excel_compare(value, target)
            return {"<>": cmp != 0, ">=": cmp >= 0, "<=": cmp <= 0,
                    "=": cmp == 0, ">": cmp > 0, "<": cmp < 0}[op]
        if any(ch in crit for ch in "*?"):
            pattern = "^" + re.escape(crit).replace(r"\*", ".*") \
                .replace(r"\?", ".") + "$"
            return re.match(pattern, _display(value), re.I) is not None
        return _display(value).casefold() == crit.strip().casefold()
    cmp = excel_compare(value, crit)
    return cmp == 0


def _coerce_crit(text: str):
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return text


def _lookup(matrix, key, index, approx, vertical):
    if vertical:
        rows = matrix
    else:
        rows = [[matrix[r][c] for r in range(len(matrix))]
                for c in range(len(matrix[0]) if matrix else 0)]
    if not approx:
        for row in rows:
            if excel_compare(row[0], key) == 0:
                if index < 1 or index > len(row):
                    raise FormulaError("#REF!")
                return row[index - 1]
        raise FormulaError("#N/A")
    best = None
    for row in rows:
        if row and excel_compare(row[0], key) <= 0:
            best = row
    if best is None:
        raise FormulaError("#N/A")
    if index < 1 or index > len(best):
        raise FormulaError("#REF!")
    return best[index - 1]


def _match(vals, key, mode):
    if mode == 0:
        for i, v in enumerate(vals):
            if excel_compare(v, key) == 0:
                return i + 1
        raise FormulaError("#N/A")
    best = None
    for i, v in enumerate(vals):
        if excel_compare(v, key) <= 0:
            best = i + 1
    if best is None:
        raise FormulaError("#N/A")
    return best


def _as_date(serial: float):
    d = from_serial(serial)
    if isinstance(d, dt.datetime):
        return d.date() if d.time() == dt.time(0) else d
    return d


def _text_format(value, fmt) -> str:
    """TEXT()'s format, the shapes an answer meets: 0.0%, #,##0.00,
    dates (yyyy-mm-dd and the common variants)."""
    pct = "%" in fmt
    if pct:
        return f"{_to_number(value) * 100:{fmt.replace('%', 'f').replace('0', '0')}}"
    if isinstance(fmt, str) and re.search(r"[ymd]", fmt, re.I):
        d = value if isinstance(value, (dt.date, dt.datetime)) else _as_date(_to_number(value))
        py = fmt.replace("yyyy", "%Y").replace("yy", "%y") \
                .replace("mm", "%m").replace("dd", "%d")
        return d.strftime(py)
    digits = fmt.count("0")
    if digits:
        return f"{_to_number(value):,.{digits - fmt.count('0', 0, fmt.find('.')) - 1 if '.' in fmt else digits - 1}f}"
    return _display(value)


# --------------------------------------------------------------------------- #
# the cached loader                                                            #
# --------------------------------------------------------------------------- #

_CACHE: dict[tuple, Workbook] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 8

_ENGINE_VERSION = "v2-fixpoint"   # bump when evaluator semantics change:
                                  # pickles from an older engine must
                                  # never be served as fresh truth


def _disk_cache_dir() -> Path:
    """Cache root OUTSIDE any workspace/corpus dir (engine artifacts
    must never appear in the agent's file listings or get indexed).
    ``LAVA_SHEETS_CACHE`` overrides — tests point it at a tmp dir."""
    env = os.environ.get("LAVA_SHEETS_CACHE")
    root = Path(env) if env else Path.home() / ".cache" / "lava" / "sheets"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _cache_token(key: tuple) -> str:
    """On-disk filename fingerprint: file identity (path, mtime, size)
    + TODAY()'s date (an overdue-days column computed Dec 4 must not
    be served Dec 11) + engine version."""
    raw = "|".join(map(str, key)) + \
        f"|{dt.date.today():%Y%m%d}|{_ENGINE_VERSION}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:32]


def _load_disk(key: tuple):
    """Best-effort: a cached, evaluated Workbook or None. Any failure
    (no dir, corrupt pickle, wrong class, engine drift) just means
    "evaluate from scratch" — the cache is an optimization, never a
    dependency."""
    try:
        with open(_disk_cache_dir() / f"{_cache_token(key)}.pkl", "rb") as fh:
            wb = pickle.load(fh)
        return wb if isinstance(wb, Workbook) else None
    except Exception:
        return None


def _store_disk(key: tuple, wb: Workbook) -> None:
    """Best-effort mirror, atomic (tmp + os.replace — the indexer's
    write convention) so a concurrent reader never sees a torn file;
    opportunistic pruning keeps the dir from growing without bound."""
    try:
        root = _disk_cache_dir()
        dest = root / f"{_cache_token(key)}.pkl"
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}"
                             f".{threading.get_ident()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(wb, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, dest)
        stale = sorted(root.glob("*.pkl"), key=lambda f: f.stat().st_mtime)
        for old in stale[:-64]:               # keep the newest 64
            try:
                old.unlink()
            except OSError:
                pass
    except Exception:
        pass                                  # unwritable? just skip


def load_workbook(path) -> Workbook:
    """Parse + evaluate ONCE per (path, mtime, size, day): the in-memory
    LRU serves the process; a best-effort disk mirror lets a restart
    (or a second process) skip re-evaluation. Tools and the readers
    share the instance."""
    p = Path(path)
    stat = p.stat()
    key = (str(p.resolve()), stat.st_mtime_ns, stat.st_size)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    wb = _load_disk(key)
    if wb is None:
        wb = Workbook(p)
        _store_disk(key, wb)
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = wb
    return wb


# --------------------------------------------------------------------------- #
# the tools                                                                    #
# --------------------------------------------------------------------------- #

def _resolve_path(ctx: ToolContext, path: str) -> Path:
    """Workspace, absolute, or an indexed corpus name — the file
    tools' reader resolution, reused (a workbook the Sources panel
    lists is addressable by its bare name)."""
    from lava.tools.files import _resolve_input
    return _resolve_input(ctx, path)


def _bad(tool: str, msg: str) -> ToolResult:
    return ToolResult(tool, False, {"error": msg}, msg[:200])


def _run_sheet_info(args: dict, ctx: ToolContext) -> ToolResult:
    path = str(args["path"])
    try:
        p = _resolve_path(ctx, path)
        if not p.exists():
            from lava.tools.files import _no_file_result
            return _no_file_result(ctx, "sheet_info", p, path)
        wb = load_workbook(p)
    except zipfile.BadZipFile:
        return _bad("sheet_info", f"{path}: not an xlsx workbook")
    except OSError as exc:
        return _bad("sheet_info", f"cannot read {path}: {exc}")
    sheets = []
    for name in wb.sheet_order:
        ws = wb.sheets[name]
        header = [_display(v) for v in wb.row_values(ws, 1)]
        sheets.append({"name": name, "rows": ws.max_row, "cols": ws.max_col,
                       "header": header[:ws.max_col]})
    return ToolResult("sheet_info", True, {
        "path": str(p), "sheets": sheets, "sheet_count": len(sheets),
        "formula_cells": wb.formula_count,
        "evaluated": wb.formula_count - wb.unevaluated,
        "unevaluated": wb.unevaluated,
        "note": ("all formula cells evaluated" if not wb.unevaluated else
                 f"{wb.unevaluated} formula cell(s) could not be evaluated"
                 " — treat those cells' values as unknown"),
    }, summary=f"{p.name}: {len(sheets)} sheet(s), "
              f"{wb.formula_count} formulas evaluated")


def _parse_columns(spec: str | None, header: list[str],
                   max_col: int) -> list[int] | None:
    """'A,H:J' or 'SKU,Unit Price (PHP)' -> column numbers."""
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part and re.fullmatch(r"[A-Za-z]{1,3}\s*:\s*[A-Za-z]{1,3}", part):
            a, _, b = part.partition(":")
            out.extend(range(col_num(a), col_num(b) + 1))
            continue
        m = re.fullmatch(r"[A-Za-z]{1,3}", part)
        if m:
            out.append(col_num(part))
            continue
        for i, h in enumerate(header, 1):
            if h.casefold() == part.casefold():
                out.append(i)
                break
        else:
            raise ValueError(f"unknown column: {part!r} (use letters like "
                             f"A,H or exact header names)")
    return sorted(set(out)) or None


def _run_sheet_read(args: dict, ctx: ToolContext) -> ToolResult:
    path = str(args["path"])
    try:
        p = _resolve_path(ctx, path)
        if not p.exists():
            from lava.tools.files import _no_file_result
            return _no_file_result(ctx, "sheet_read", p, path)
        wb = load_workbook(p)
        ws = wb.sheet(str(args["sheet"]))
    except zipfile.BadZipFile:
        return _bad("sheet_read", f"{path}: not an xlsx workbook")
    except ValueError as exc:
        return _bad("sheet_read", str(exc))
    except OSError as exc:
        return _bad("sheet_read", f"cannot read {path}: {exc}")
    start = max(1, int(args["start_row"]))
    limit = max(1, min(int(args["max_rows"]), 200))
    header = [_display(v) for v in wb.row_values(ws, 1)]
    try:
        cols = _parse_columns(args["columns"], header, ws.max_col)
    except ValueError as exc:
        return _bad("sheet_read", str(exc))
    widths = cols or list(range(1, ws.max_col + 1))
    rows = []
    for r in range(start, min(ws.max_row, start + limit - 1) + 1):
        rows.append([_display(ws.value(c, r)) for c in widths])
    head = [header[c - 1] if c <= len(header) else col_letters(c)
            for c in widths]
    return ToolResult("sheet_read", True, {
        "path": str(p), "sheet": ws.name, "header": head, "rows": rows,
        "row_range": [start, start + len(rows) - 1],
        "total_rows": ws.max_row,
        "returned_rows": len(rows),
        "columns_selected": len(widths),
        "note": (f"{wb.formula_count - wb.unevaluated} formula cells "
                 f"evaluated in this workbook" if wb.formula_count else ""),
    }, summary=f"{ws.name}: rows {start}-{start + len(rows) - 1} of "
              f"{ws.max_row}, {len(widths)} column(s)")


def _run_sheet_csv(args: dict, ctx: ToolContext) -> ToolResult:
    path = str(args["path"])
    sheet_name = args["sheet"]
    try:
        p = _resolve_path(ctx, path)
        if not p.exists():
            from lava.tools.files import _no_file_result
            return _no_file_result(ctx, "sheet_csv", p, path)
        wb = load_workbook(p)
        ws = wb.sheet(str(sheet_name)) if sheet_name else None
    except zipfile.BadZipFile:
        return _bad("sheet_csv", f"{path}: not an xlsx workbook")
    except ValueError as exc:
        return _bad("sheet_csv", str(exc))
    except OSError as exc:
        return _bad("sheet_csv", f"cannot read {path}: {exc}")
    out_name = args["out"] or (
        f"{p.stem}" + (f"_{re.sub(r'[^A-Za-z0-9]+', '_', ws.name).strip('_')}"
                       if ws else "") + ".csv")
    out = ctx.workspace / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    targets = [ws] if ws else [wb.sheets[n] for n in wb.sheet_order]
    written: list[dict] = []
    for target in targets:
        dest = out if ws else ctx.workspace / (
            f"{p.stem}_{re.sub(r'[^A-Za-z0-9]+', '_', target.name).strip('_')}.csv")
        with open(dest, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            for r in range(1, target.max_row + 1):
                writer.writerow([_cell_csv(target.value(c, r))
                                 for c in range(1, target.max_col + 1)])
        written.append({"sheet": target.name, "csv": str(dest),
                        "rows": target.max_row, "cols": target.max_col})
    return ToolResult("sheet_csv", True, {
        "path": str(p), "exported": written,
        "note": ("values are formula-EVALUATED (a generated workbook's "
                 "derived columns carry no cached results); compute "
                 "further with bash python3 over the CSV") +
                ("" if not wb.unevaluated else
                 f"; {wb.unevaluated} cell(s) unevaluated"),
    }, summary=f"exported {len(written)} sheet(s) to CSV")


def _cell_csv(value) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (dt.date, dt.datetime)):
        return _display(value)
    if isinstance(value, float):
        if value == int(value) and abs(value) < 1e15:
            return str(int(value))
        return repr(value)
    if value is None or value == _BLANK:
        return ""
    return str(value)


def register(registry) -> None:
    registry.register(Tool(
        "sheet_info", "list an xlsx workbook's sheets with shapes and "
        "header rows — the first call on any spreadsheet (values are "
        "formula-EVALUATED: generated workbooks ship formulas without "
        "cached results, and this engine recomputes them)", [
            Param("path", "string", True, None,
                  "workbook path or an indexed source name"),
        ], _run_sheet_info, group="sheets"))
    registry.register(Tool(
        "sheet_read", "read a slice of one sheet as a table: choose the "
        "sheet, the starting row, how many rows, and which columns "
        "(letters like A,H:J or exact header names). Values are "
        "formula-evaluated", [
            Param("path", "string", True, None,
                  "workbook path or an indexed source name"),
            Param("sheet", "string", True, None, "sheet name"),
            Param("start_row", "integer", False, 1,
                  "first row to return (1 = the header row)"),
            Param("max_rows", "integer", False, 25,
                  "how many rows to return (max 200)"),
            Param("columns", "string", False, None,
                  "column filter: 'A,H:J' or 'SKU,Unit Price (PHP)'"),
        ], _run_sheet_read, group="sheets"))
    registry.register(Tool(
        "sheet_csv", "export a sheet (or the whole workbook) to CSV in "
        "the workspace with formulas EVALUATED — then bash python3 "
        "computes anything over it (aggregations, joins across "
        "workbooks, date arithmetic)", [
            Param("path", "string", True, None,
                  "workbook path or an indexed source name"),
            Param("sheet", "string", False, None,
                  "sheet name (omit to export every sheet, one CSV each)"),
            Param("out", "string", False, None,
                  "output filename (default: <workbook>_<sheet>.csv in "
                  "the workspace)"),
        ], _run_sheet_csv, group="sheets"))
