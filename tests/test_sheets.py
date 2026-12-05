"""The sheets engine: xlsx formulas EVALUATED, not just read.

A workbook written programmatically (openpyxl et al.) ships its
formulas WITHOUT cached results — every derived column is a live
``=K2+L2`` with no ``<v>``. A reader that only looks at cached values
shows blanks for exactly the columns an answer needs. The engine
recomputes them; these tests pin the semantics that recomputation
must carry (short-circuit IF, Excel comparison rules, cycle
detection, whole-column ranges, the reader wiring) — all against
workbooks BUILT HERE as raw zip+XML, so the tests carry no
dependencies and no fixtures.
"""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as _esc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lava.tools import sheets as S

NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


# --------------------------------------------------------------------------- #
# a tiny workbook builder: raw OOXML, formulas without cached values            #
# --------------------------------------------------------------------------- #

def _sheet_xml(cells: list[str]) -> str:
    """cells: ['A1:text-or-number', 'B2:=FORMULA', ...] — a leading '='
    marks a formula cell WITH NO CACHED VALUE, exactly how openpyxl
    writes generated workbooks."""
    rows: dict[int, list[str]] = {}
    for cell in cells:
        ref, _, body = cell.partition(":")
        r = int("".join(ch for ch in ref if ch.isdigit()))
        if body.startswith("="):
            inner = f"<f>{_esc(body[1:])}</f>"
        else:
            inner = f"<v>{_esc(body)}</v>"
        rows.setdefault(r, []).append(f'<c r="{ref}">{inner}</c>')
    body = "".join(f'<row r="{r}">' + "".join(cs) + "</row>"
                   for r, cs in sorted(rows.items()))
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<worksheet xmlns="{NS}"><sheetData>{body}</sheetData>'
            '</worksheet>')


def build_workbook(sheets: dict[str, list[str]]) -> bytes:
    """A minimal-but-valid workbook: one sheet per name, no shared
    strings (values carry their text in <v>, the engine's parser reads
    it as text when it is not numeric)."""
    parts = {
        "[Content_Types].xml":
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<Types xmlns="{CT_NS}">'
            '<Default Extension="rels" ContentType="application/vnd.'
            'openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType='
            '"application/vnd.openxmlformats-officedocument.'
            'spreadsheetml.sheet.main+xml"/>'
            + "".join(
                '<Override PartName="/xl/worksheets/sheet%d.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument'
                '.spreadsheetml.worksheet+xml"/>' % i
                for i in range(1, len(sheets) + 1))
            + "</Types>",
        "_rels/.rels":
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<Relationships xmlns="{REL_NS}">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.'
            'org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml":
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="%s" xmlns:r="http://schemas.'
            'openxmlformats.org/officeDocument/2006/relationships'
            '"><sheets>' % NS
            + "".join('<sheet name="%s" sheetId="%d" r:id="rId%d"/>'
                      % (name, i, i)
                      for i, name in enumerate(sheets, 1))
            + "</sheets></workbook>",
        "xl/_rels/workbook.xml.rels":
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="%s">' % REL_NS
            + "".join(
                '<Relationship Id="rId%d" Type="http://schemas.'
                'openxmlformats.org/officeDocument/2006/relationships/'
                'worksheet" Target="worksheets/sheet%d.xml"/>' % (i, i)
                for i in range(1, len(sheets) + 1))
            + "</Relationships>",
    }
    for i, cells in enumerate(sheets.values(), 1):
        parts["xl/worksheets/sheet%d.xml" % i] = _sheet_xml(cells)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, xml in parts.items():
            zf.writestr(name, xml)
    return buf.getvalue()


def workbook_file(sheets: dict[str, list[str]]) -> Path:
    tmp = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
    tmp.write(build_workbook(sheets))
    tmp.close()
    return Path(tmp.name)


# --------------------------------------------------------------------------- #

class TokenizerTest(unittest.TestCase):
    """The grammar gates everything: refs before names, colons as
    ops, whole-column colrefs, unquoted sheet refs."""

    def test_a_bare_ref_is_a_ref_not_a_name(self):
        self.assertEqual(S.tokenize("K2+L2"),
                         [("ref", "K2"), ("op", "+"), ("ref", "L2")])

    def test_function_names_do_not_swallow_the_paren(self):
        toks = S.tokenize("SUM(A1:B2)")
        self.assertEqual(toks[0], ("funcname", "SUM"))
        self.assertIn(("op", "("), toks)

    def test_ranges_carry_their_colon(self):
        toks = S.tokenize("A1:$B$9")
        self.assertIn(("op", ":"), toks)

    def test_whole_column_ranges_tokenize(self):
        toks = S.tokenize("Suppliers!$A:$E")
        self.assertIn(("sheetref", "Suppliers!"), toks)
        self.assertIn(("colref", "$A"), toks)

    def test_true_false_are_names_the_evaluator_lifts(self):
        toks = S.tokenize("IF(A1,TRUE,FALSE)")
        self.assertIn(("name", "TRUE"), toks)
        self.assertIn(("name", "FALSE"), toks)


class EngineTest(unittest.TestCase):
    """Formula evaluation over generated (uncached) workbooks."""

    def test_plain_arithmetic_and_cross_refs(self):
        p = workbook_file({"S": ["A1:10", "B1:32", "C1:=A1+B1",
                                 "D1:=C1*2"]})
        wb = S.load_workbook(p)
        ws = wb.sheets["S"]
        self.assertEqual(ws.value(3, 1), 42)       # C1 = 10+32
        self.assertEqual(ws.value(4, 1), 84)       # D1 = C1*2
        self.assertEqual(wb.unevaluated, 0)

    def test_if_short_circuits_the_untaken_branch(self):
        # the classic: W=0 must yield "N/A", never #DIV/0!
        p = workbook_file({"S": ["W1:0", "M1:51",
                                 "X1:=IF(W1=0,\"N/A\",M1/W1)"]})
        wb = S.load_workbook(p)
        self.assertEqual(wb.sheets["S"].value(24, 1), "N/A")

    def test_iferror_catches_raised_and_value_errors(self):
        p = workbook_file({"S": ["A1:=1/0",
                                 "B1:=IFERROR(A1,\"fallback\")",
                                 "C1:=IFERROR(2+2,\"no\")"]})
        wb = S.load_workbook(p)
        ws = wb.sheets["S"]
        self.assertEqual(ws.value(2, 1), "fallback")
        self.assertEqual(ws.value(3, 1), 4)

    def test_text_dates_never_compare_below_today(self):
        # the planted defect: ISO text in R1 is TEXT, and in Excel a
        # text cell is never < a number — so the status says OK even
        # for a long-past date. The engine must preserve that, not
        # silently fix it (the honest answer recomputes from
        # DATEVALUE, which DOES coerce).
        p = workbook_file({"S": [
            "R1:2001-01-01",
            "T1:=IF(R1<TODAY(),\"Expired\",\"OK\")",
            "S1:=IF(DATEVALUE(R1)<TODAY(),\"Expired\",\"OK\")"]})
        wb = S.load_workbook(p)
        ws = wb.sheets["S"]
        self.assertEqual(ws.value(20, 1), "OK")         # T: comparison
        self.assertEqual(ws.value(19, 1), "Expired")    # S: arithmetic

    def test_vlookup_over_whole_columns_of_another_sheet(self):
        p = workbook_file({
            "Inv": ["G1:SUP-005",
                    "H1:=VLOOKUP(G1,Suppliers!$A:$B,2,FALSE)"],
            "Suppliers": ["A1:SUP-005", "B1:Nestle PH",
                          "A2:SUP-001", "B2:Coca-Cola PH"],
        })
        wb = S.load_workbook(p)
        self.assertEqual(wb.sheets["Inv"].value(8, 1), "Nestle PH")

    def test_aggregates_over_whole_columns(self):
        p = workbook_file({
            "Dash": ["B1:=SUM(Inv!$M:$M)",
                     "T1:=COUNTIF(Inv!$T:$T,\"OK\")",
                     "C1:=SUMPRODUCT(Inv!$M:$M,Inv!$H:$H)"],
            "Inv": ["M1:=1+1", "H1:10",
                    "M2:=2+2", "H2:20", "T2:OK",
                    "M3:=3+3", "H3:30", "T3:OK"],
        })
        wb = S.load_workbook(p)
        dash = wb.sheets["Dash"]
        self.assertEqual(dash.value(2, 1), 2 + 4 + 6)      # SUM over M
        self.assertEqual(dash.value(20, 1), 2)             # COUNTIF over T
        self.assertEqual(dash.value(3, 1), 20 + 80 + 180)  # SUMPRODUCT

    def test_sumsheet_headers_are_text_and_count_as_zero(self):
        # SUMPRODUCT over a column INCLUDING its header row must not
        # die on the header text (Excel treats text as 0)
        p = workbook_file({
            "D": ["B1:=SUMPRODUCT(I!$A:$A,I!$B:$B)"],
            "I": ["A1:Qty", "B1:Price", "A2:3", "B2:5"],
        })
        wb = S.load_workbook(p)
        self.assertEqual(wb.sheets["D"].value(2, 1), 15)

    def test_cycles_report_as_circ_not_a_hang(self):
        p = workbook_file({"S": ["A1:=B1", "B1:=A1"]})
        wb = S.load_workbook(p)
        ws = wb.sheets["S"]
        self.assertEqual(ws.value(1, 1), "#CIRC!")
        self.assertEqual(ws.value(2, 1), "#CIRC!")
        self.assertEqual(wb.unevaluated, 0)   # errors are VALUES

    def test_one_bad_formula_does_not_poison_the_book(self):
        p = workbook_file({"S": ["A1:=NOPE(1)", "B1:=1+1"]})
        wb = S.load_workbook(p)
        ws = wb.sheets["S"]
        self.assertEqual(ws.value(1, 1), "#NAME?")
        self.assertEqual(ws.value(2, 1), 2)

    def test_errors_are_values_not_unevaluated(self):
        p = workbook_file({"S": ["A1:=1/0", "B1:=NOSUCHFN()"]})
        wb = S.load_workbook(p)
        self.assertEqual(wb.unevaluated, 0)
        self.assertEqual(wb.formula_count, 2)


class ToolTest(unittest.TestCase):
    """sheet_info / sheet_read / sheet_csv through the registry."""

    def setUp(self):
        from lava.tools import build_registry
        from lava.tools.registry import ResultStore, ToolContext
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.p = self.work / "book.xlsx"
        self.p.write_bytes(build_workbook({
            "Dashboard": ["A1:Revenue", "B1:=SUM(Inv!$A:$A)"],
            "Inv": ["A1:5", "A2:7", "A3:=1+1"],
        }))
        self.ctx = ToolContext(workspace=self.work,
                               results=ResultStore(), chat_id="t")
        self.registry = build_registry()

    def tearDown(self):
        self.tmp.cleanup()

    def test_info_read_and_csv(self):
        info = self.registry.run("sheet_info", {"path": "book.xlsx"},
                                 self.ctx)
        self.assertTrue(info.ok, info.data)
        self.assertEqual(info.data["sheet_count"], 2)
        self.assertEqual(info.data["evaluated"], 2)

        read = self.registry.run("sheet_read", {
            "path": "book.xlsx", "sheet": "Dashboard"}, self.ctx)
        self.assertTrue(read.ok, read.data)
        self.assertIn("14", str(read.data["rows"]))   # evaluated SUM

        csv = self.registry.run("sheet_csv", {
            "path": "book.xlsx", "sheet": "Dashboard"}, self.ctx)
        self.assertTrue(csv.ok, csv.data)
        out = Path(csv.data["exported"][0]["csv"])
        self.assertTrue(out.exists())
        self.assertIn("14", out.read_text())

    def test_reader_wiring_sees_evaluated_values(self):
        from lava.tools.readers import extract_sections
        sections = extract_sections(self.p)
        self.assertIsNone(sections.placeholder)
        dash = next(a for a, _t in sections.sections if a == "Dashboard")
        text = dict(sections.sections)[dash]
        self.assertIn("B:14", text)     # the evaluated SUM indexed


class DiskCacheTest(unittest.TestCase):
    """The best-effort disk mirror: hits without re-evaluating, keys
    on the day (TODAY()-dependent values) and the engine version,
    falls back silently on corruption, and never writes next to the
    workbook (the agent's file views must stay clean)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmp.name) / "sheetcache"
        self._env = __import__("os").environ.get("LAVA_SHEETS_CACHE")
        __import__("os").environ["LAVA_SHEETS_CACHE"] = str(self.cache_dir)
        S._CACHE.clear()
        self.p = workbook_file({"S": ["A1:6", "B1:7",
                                      "C1:=A1*B1"]})

    def tearDown(self):
        __import__("os").environ.pop("LAVA_SHEETS_CACHE", None)
        if self._env is not None:
            __import__("os").environ["LAVA_SHEETS_CACHE"] = self._env
        S._CACHE.clear()
        self.tmp.cleanup()

    def test_a_cold_load_writes_the_cache_and_nothing_else(self):
        wb = S.load_workbook(self.p)
        self.assertEqual(wb.sheets["S"].value(3, 1), 42)
        pkls = list(self.cache_dir.glob("*.pkl"))
        self.assertEqual(len(pkls), 1, "exactly one pickle, in the "
                         "cache dir — never next to the workbook")
        self.assertEqual([f.name for f in self.p.parent.glob("*.pkl")], [])

    def test_a_fresh_process_is_served_without_re_evaluating(self):
        S.load_workbook(self.p)                    # cold: evaluates
        S._CACHE.clear()                           # a "new process"
        from unittest import mock
        # patch _evaluate (a method on the REAL class) — patching the
        # Workbook NAME would break pickle.load's reconstruction, and
        # unpickling never calls _evaluate anyway; only a genuinely
        # re-evaluated workbook would.
        with mock.patch.object(S.Workbook, "_evaluate",
                               side_effect=AssertionError(
                                   "re-evaluated a cached workbook")):
            wb = S.load_workbook(self.p)           # must hit the pickle
        self.assertEqual(wb.sheets["S"].value(3, 1), 42)
        self.assertEqual(wb.formula_count, 1)
        self.assertEqual(wb.unevaluated, 0)

    def test_a_rewritten_workbook_is_re_evaluated(self):
        S.load_workbook(self.p)
        # the rewrite changes SIZE too (B1:100), so the cache key
        # moves even on a filesystem with coarse mtime granularity
        self.p.write_bytes(build_workbook(
            {"S": ["A1:6", "B1:100", "C1:=A1*B1"]}))
        S._CACHE.clear()
        wb = S.load_workbook(self.p)
        self.assertEqual(wb.sheets["S"].value(3, 1), 600)  # fresh truth

    def test_a_corrupt_pickle_falls_back_and_self_heals(self):
        S.load_workbook(self.p)
        for f in self.cache_dir.glob("*.pkl"):
            f.write_bytes(b"not a pickle")
        S._CACHE.clear()
        wb = S.load_workbook(self.p)               # must not raise
        self.assertEqual(wb.sheets["S"].value(3, 1), 42)
        S._CACHE.clear()
        from unittest import mock
        with mock.patch.object(S.Workbook, "_evaluate",
                               side_effect=AssertionError("no heal")):
            wb2 = S.load_workbook(self.p)          # the good pickle back
        self.assertEqual(wb2.sheets["S"].value(3, 1), 42)

    def test_the_token_moves_with_the_day(self):
        # TODAY()-dependent cells (an overdue-days column) computed on
        # Dec 4 must never be served on Dec 5: the day is IN the key.
        import datetime as dt
        from unittest import mock
        real_date = dt.date                    # BEFORE the patch swaps it

        class FakeDate:
            @staticmethod
            def today():
                return real_date(2026, 12, 4)
        key = ("p", 1, 2)
        with mock.patch.object(S.dt, "date", FakeDate):
            dec4 = S._cache_token(key)
            FakeDate.today = staticmethod(
                lambda: real_date(2026, 12, 5))
            dec5 = S._cache_token(key)
        self.assertNotEqual(dec4, dec5)

    def test_the_token_moves_with_the_engine_version(self):
        from unittest import mock
        key = ("p", 1, 2)
        with mock.patch.object(S, "_ENGINE_VERSION", "v2-fixpoint"):
            a = S._cache_token(key)
        with mock.patch.object(S, "_ENGINE_VERSION", "v3-whatever"):
            b = S._cache_token(key)
        self.assertNotEqual(a, b)

    def test_an_unwritable_cache_dir_still_answers(self):
        __import__("os").environ["LAVA_SHEETS_CACHE"] = str(
            self.cache_dir / "under" / "a" / "file" / "blocker")
        (self.cache_dir / "under").mkdir(parents=True)
        (self.cache_dir / "under" / "a").write_text("i am a file")
        wb = S.load_workbook(self.p)               # mkdir fails -> skip
        self.assertEqual(wb.sheets["S"].value(3, 1), 42)


if __name__ == "__main__":
    unittest.main()
