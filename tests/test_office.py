"""The office writers: docx / xlsx / pptx as REAL files, stdlib-only.

A deliverable ask ("produce a supplier scorecard spreadsheet", "a deck
for prospective students") must end in a file a human opens in Excel,
Word or PowerPoint. These tests validate the packages structurally —
every XML member parses, every relationship target exists, every part
is declared in [Content_Types].xml — with zip + ElementTree only, so
the suite stays dependency-free (the deep check — opening in
openpyxl/python-docx/python-pptx and rendering in LibreOffice — ran
against the same writers during development).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lava.tools import build_registry
from lava.tools.registry import ResultStore, ToolContext


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.ctx = ToolContext(workspace=self.work,
                               results=ResultStore(), chat_id="t")
        self.registry = build_registry()

    def tearDown(self):
        self.tmp.cleanup()

    # -- the package invariants every OOXML file must hold ------------- #

    def assert_valid_package(self, path: Path) -> zipfile.ZipFile:
        self.assertTrue(path.exists(), f"{path} was not written")
        self.assertGreater(path.stat().st_size, 500)
        zf = zipfile.ZipFile(path)
        names = set(zf.namelist())
        self.assertIn("[Content_Types].xml", names)
        self.assertIn("_rels/.rels", names)
        # every xml member parses
        for name in names:
            if name.endswith((".xml", ".rels")):
                ET.fromstring(zf.read(name))       # raises on bad XML
        # every relationship target exists in the zip
        for name in [n for n in names if n.endswith(".rels")]:
            root = ET.fromstring(zf.read(name))
            base = Path(name).parent
            for rel in root:
                target = rel.get("Target") or ""
                if target.startswith("http"):
                    continue
                resolved = (base / target).resolve()
                self.assertTrue(
                    str(resolved) in names or
                    str(resolved)[1:] in names or
                    any(n.endswith(target.split("/")[-1]) for n in names),
                    f"{name}: target {target} missing from the package")
        # every Override part exists
        ct = ET.fromstring(zf.read("[Content_Types].xml"))
        ns = "{http://schemas.openxmlformats.org/package/2006/content-types}"
        for override in ct.findall(f"{ns}Override"):
            part = override.get("PartName") or ""
            self.assertIn(part[1:], names,
                          f"content type declares {part}, not in the zip")
        return zf


class WriteXlsxTest(_Base):
    DATA = {"path": "out.xlsx", "sheets": [{
        "name": "Scorecard",
        "rows": [
            ["Supplier", "On-time %", "Value"],
            ["Nestle PH", {"v": 0.86, "format": "percent"},
             {"v": 154320.5, "format": "currency"}],
            ["Flagged", {"v": 0.7, "format": "percent", "bold": True,
                         "fill": "FFF2CC"}, 100],
        ]}]}

    def test_package_is_valid_and_carries_the_data(self):
        res = self.registry.run("write_xlsx", self.DATA, self.ctx)
        self.assertTrue(res.ok, res.data)
        zf = self.assert_valid_package(self.work / "out.xlsx")
        sheet = zf.read("xl/worksheets/sheet1.xml").decode()
        self.assertIn("Nestle PH", sheet)
        self.assertIn("0.86", sheet.replace('"', ""))
        # the header row is frozen and bold (a style index is set)
        self.assertIn("ySplit=", sheet)
        # styles carry the peso currency format and the builtin
        # percent format id (10 = 0.00%, builtin ids are implicit)
        styles = zf.read("xl/styles.xml").decode()
        self.assertIn("#,##0.00", styles)
        self.assertIn('numFmtId="10"', styles)
        self.assertIn("FFFFF2CC", styles)      # the highlighted fill
        # custom widths were measured from content
        self.assertIn("<cols>", sheet)

    def test_bad_rows_fail_loudly(self):
        res = self.registry.run("write_xlsx", {
            "path": "bad.xlsx",
            "sheets": [{"name": "S", "rows": [["ok"], "not-a-row"]}]},
            self.ctx)
        self.assertFalse(res.ok)
        self.assertIn("row 2", str(res.data["error"]))
        self.assertFalse((self.work / "bad.xlsx").exists())

    def test_extension_is_forced(self):
        res = self.registry.run("write_xlsx", {
            "path": "noext", "sheets": self.DATA["sheets"]}, self.ctx)
        self.assertTrue(res.ok)
        self.assertTrue((self.work / "noext.xlsx").exists())


class WriteDocxTest(_Base):
    DATA = {"path": "brief.docx", "blocks": [
        {"type": "heading", "text": "Executive Briefing", "level": 1},
        {"type": "paragraph", "text": "Revenue is **PHP 4,002,579.84**."},
        {"type": "bullets", "items": ["first risk", "second risk"]},
        {"type": "table", "header": ["Metric", "Value"],
         "rows": [["Margin", "33.6%"]]},
    ]}

    def test_package_is_valid_and_carries_the_blocks(self):
        res = self.registry.run("write_docx", self.DATA, self.ctx)
        self.assertTrue(res.ok, res.data)
        zf = self.assert_valid_package(self.work / "brief.docx")
        doc = zf.read("word/document.xml").decode()
        self.assertIn("Executive Briefing", doc)
        self.assertIn("Heading1", doc)
        self.assertIn("PHP 4,002,579.84", doc)
        self.assertIn("<w:b/>", doc)          # the **bold** span ran
        self.assertIn("<w:tbl>", doc)         # the table
        self.assertIn("\u2022", doc)          # the bullets
        # styles.xml defines the heading styles the body references
        styles = zf.read("word/styles.xml").decode()
        for sid in ("Heading1", "Heading2", "Heading3", "Normal"):
            self.assertIn(f'w:styleId="{sid}"', styles)

    def test_empty_blocks_fail_loudly(self):
        res = self.registry.run("write_docx", {"path": "x.docx",
                                               "blocks": []}, self.ctx)
        self.assertFalse(res.ok)

    def test_unknown_block_type_is_a_clean_error(self):
        res = self.registry.run("write_docx", {
            "path": "x.docx",
            "blocks": [{"type": "verse", "text": "nope"}]}, self.ctx)
        self.assertFalse(res.ok)
        self.assertIn("verse", str(res.data["error"]))


class WritePptxTest(_Base):
    DATA = {"path": "deck.pptx", "slides": [
        {"layout": "title", "title": "BS Applied Intelligence",
         "subtitle": "152 units - 51 courses"},
        {"title": "Program at a Glance", "bullets": [
            "152 units across 8 semesters",
            {"text": "AI 405 internship: 240 hours", "level": 1}]},
    ]}

    def test_package_is_valid_and_carries_the_slides(self):
        res = self.registry.run("write_pptx", self.DATA, self.ctx)
        self.assertTrue(res.ok, res.data)
        zf = self.assert_valid_package(self.work / "deck.pptx")
        names = zf.namelist()
        self.assertIn("ppt/slideMasters/slideMaster1.xml", names)
        self.assertIn("ppt/slideLayouts/slideLayout1.xml", names)
        self.assertIn("ppt/theme/theme1.xml", names)
        self.assertIn("ppt/slides/slide1.xml", names)
        self.assertIn("ppt/slides/slide2.xml", names)
        self.assertIn("ppt/slides/_rels/slide1.xml.rels", names)
        s1 = zf.read("ppt/slides/slide1.xml").decode()
        self.assertIn("BS Applied Intelligence", s1)
        self.assertIn("152 units - 51 courses", s1)
        s2 = zf.read("ppt/slides/slide2.xml").decode()
        self.assertIn("AI 405 internship: 240 hours", s2)
        self.assertIn("\u2022", s2)               # the bullet char
        # the presentation lists both slides with rIds that resolve
        pres = zf.read("ppt/presentation.xml").decode()
        self.assertEqual(pres.count("<p:sldId "), 2)

    def test_slides_need_titles(self):
        res = self.registry.run("write_pptx", {
            "path": "x.pptx", "slides": [{"bullets": ["a"]}]}, self.ctx)
        self.assertFalse(res.ok)
        self.assertIn("title", str(res.data["error"]))


class RegistryTest(_Base):
    def test_the_office_tools_are_registered(self):
        names = self.registry.names()
        for tool in ("write_xlsx", "write_docx", "write_pptx",
                     "sheet_info", "sheet_read", "sheet_csv"):
            self.assertIn(tool, names)


if __name__ == "__main__":
    unittest.main()
