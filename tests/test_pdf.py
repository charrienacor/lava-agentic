"""The PDF reader's equation-critical paths.

The regression this pins: a ToUnicode bfrange whose destination is an
ARRAY (``<lo> <hi> [<a> <b> <c>]``) was also matched by the
single-destination pattern. The array's first three values then became
a giant range — on Cambria Math, ``[<002B> <2212> <003D>]`` turned into
U+002B..U+2212 mapped to ``=``, overwriting 8,670 glyphs. Every
equation in the deck collapsed to ``=====``.

The second half pins the font fallback that repairs ToUnicode maps
which are present but wrong (summation -> ``σ``, a large MATH variant
-> a stray codepoint).

``LineAssemblyTest`` pins the reading-order pass: math PDFs emit
scripts, primes and fraction parts in logical order at different
baselines, so equation rows must be rebuilt from content order while
prose and tables stay geometric.

``Ascii85FilterTest`` pins the filter chain: ReportLab (a very common
generator — the university chart PDFs in the wild) wraps its compressed
content streams in [/ASCII85Decode /FlateDecode] armor. When the reader
only spoke Flate/DCT, those streams were dropped and whole documents
landed as "no extractable text (scanned images?)" placeholders.
"""

from __future__ import annotations

import tempfile
import unittest
import zlib
from base64 import a85encode
from pathlib import Path

from lava.tools import pdf


CMAP = """\
/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo
<< /Registry (Adobe) /Ordering (UCS) /Supplement 0 >>
def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfrange
<01E1> <01E2> [<002C> <003B>]
endbfrange
1 beginbfrange
<0B3E> <0B40> [<002B> <2212> <003D>]
endbfrange
1 beginbfrange
<0372> <0374> <0030>
endbfrange
1 beginbfrange
<0729> <072A> <D835DC3A>
endbfrange
1 beginbfchar
<01E5> <2026>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end
"""


class CMapTest(unittest.TestCase):
    def setUp(self):
        self.font = pdf._Font.__new__(pdf._Font)
        self.font.cmap = {}
        self.font._parse_cmap(CMAP.encode("latin-1"))

    def test_destination_array_is_not_reparsed_as_a_range(self):
        # the three array values
        self.assertEqual(self.font.cmap[0x0B3E], "+")
        self.assertEqual(self.font.cmap[0x0B3F], "−")
        self.assertEqual(self.font.cmap[0x0B40], "=")
        # a code the buggy giant range used to swallow
        self.assertNotIn(0x2212, self.font.cmap)
        self.assertEqual(self.font.cmap[0x01E1], ",")
        self.assertEqual(self.font.cmap[0x01E2], ";")

    def test_plain_bfchar_and_bfrange(self):
        self.assertEqual(self.font.cmap[0x01E5], "…")
        self.assertEqual(self.font.cmap[0x0372], "0")
        self.assertEqual(self.font.cmap[0x0373], "1")
        self.assertEqual(self.font.cmap[0x0374], "2")

    def test_multibyte_destination_increments_by_codepoint(self):
        # Cambria Math's italic capital G/H are surrogate pairs
        self.assertEqual(self.font.cmap[0x0729], "𝐺")
        self.assertEqual(self.font.cmap[0x072A], "𝐻")


class MathFallbackTest(unittest.TestCase):
    def font(self, *, math_font: bool):
        font = pdf._Font.__new__(pdf._Font)
        font.math_font = math_font
        font.cid_to_gid = None
        font.cmap = {0x03C3: "σ", 0x0DCD: "\u0dcd", 0x05CF: "∇"}
        font.glyph_chars = {0x03C3: "∑", 0x0DCD: "∑", 0x05CF: "∇"}
        return font

    def test_math_font_prefers_the_glyph_for_a_mis_mapped_operator(self):
        font = self.font(math_font=True)
        self.assertEqual(font._decode_code(0x03C3), "∑")
        self.assertEqual(font._decode_code(0x0DCD), "∑")

    def test_math_font_keeps_a_correct_operator(self):
        self.assertEqual(self.font(math_font=True)._decode_code(0x05CF), "∇")

    def test_non_math_font_keeps_its_primary_mapping(self):
        self.assertEqual(self.font(math_font=False)._decode_code(0x03C3), "σ")

    def test_missing_primary_mapping_falls_back(self):
        font = self.font(math_font=False)
        font.cmap = {}
        self.assertEqual(font._decode_code(0x0DCD), "∑")


class LineAssemblyTest(unittest.TestCase):
    """Equation fragments are logical, not geometric, in these PDFs."""

    @staticmethod
    def _pieces(*items):
        return [pdf._Piece(x, y, text, size) for x, y, text, size in items]

    def test_subscript_and_prime_stay_with_their_base(self):
        pieces = self._pieces(
            (100, 500, "Loss function from an empirical distribution", 18),
            (340, 500, "𝑝", 18),
            (360, 495, "𝑑𝑎𝑡𝑎", 13.5),   # emitted before the prime
            (350, 507, "′", 13.5),
            (380, 500, "(", 18),
            (390, 500, "over the training set):", 18),
        )
        groups = pdf._lines_from_pieces(pieces)
        self.assertEqual(len(groups), 1)
        self.assertEqual([p.text for p in groups[0]],
                         ["Loss function from an empirical distribution",
                          "𝑝", "𝑑𝑎𝑡𝑎", "′", "(",
                          "over the training set):"])

    def test_fragment_attaches_to_the_following_equation(self):
        # Mirrors Optimizer.pdf p24: the stray glyph sits between two
        # equations. It is the numerator of the SECOND one, so content
        # order must win over "nearest baseline above".
        pieces = self._pieces(
            (100, 300, "𝒓", 18), (120, 300, "←", 18),
            (140, 300, "𝒓", 18), (160, 300, "+", 18),
            (180, 300, "𝒈", 18), (195, 300, "⊙", 18),
            (210, 300, "𝒈", 18),
            (100, 270, "∆", 18), (120, 270, "𝜽", 18),
            (140, 270, "←", 18), (160, 270, "−", 18),
            (180, 270, "𝒈", 18),
            (225, 282, "∈", 18),
            (195, 255, "𝛿", 18), (205, 255, "+", 18),
            (215, 255, "𝒓", 18),
            (100, 240, "𝜽", 18), (120, 240, "←", 18),
            (140, 240, "𝜽", 18), (160, 240, "+", 18),
            (180, 240, "∆", 18), (195, 240, "𝜽", 18),
        )
        groups = pdf._lines_from_pieces(pieces)
        by_first = {g[0].text: [p.text for p in g] for g in groups}
        update = by_first["∆"]
        self.assertEqual(update, ["∆", "𝜽", "←", "−", "𝒈",
                                  "∈", "𝛿", "+", "𝒓"])
        self.assertNotIn("∈", by_first["𝒓"])

    def test_prose_with_mixed_baselines_keeps_geometric_order(self):
        pieces = self._pieces(
            (200, 495, "right", 18),
            (100, 500, "left", 18),
        )
        groups = pdf._lines_from_pieces(pieces)
        self.assertEqual(len(groups), 1)
        self.assertEqual([p.text for p in groups[0]], ["left", "right"])

    def test_table_mode_keeps_geometric_order(self):
        pieces = self._pieces(
            (200, 495, "right", 18),
            (100, 500, "left", 18),
        )
        groups = pdf._lines_from_pieces(pieces, math_blocks=False)
        self.assertEqual([p.text for g in groups for p in g], ["left", "right"])


class Ascii85FilterTest(unittest.TestCase):
    """The filter chain: ASCII85 armor around a zlib blob must unwrap."""

    @staticmethod
    def _reportlab_pdf(*, filter_name=b"/ASCII85Decode") -> bytes:
        """A miniature of the real thing (UAI_Org_Chart.pdf): one page,
        a WinAnsi Helvetica, and the content stream armored exactly the
        way ReportLab writes it."""
        content = (b"BT /F1 24 Tf 72 700 Td "
                   b"(BS Applied Intelligence - Course Flow) Tj ET")
        armored = a85encode(zlib.compress(content), adobe=True)
        bodies = [
            b"<< /F1 2 0 R >>",
            b"<< /BaseFont /Helvetica /Encoding /WinAnsiEncoding"
            b" /Subtype /Type1 /Type /Font >>",
            b"<< /Contents 4 0 R /MediaBox [ 0 0 612 792 ] /Parent 5 0 R"
            b" /Resources << /Font 1 0 R >> /Type /Page >>",
            b"<< /Filter [ " + filter_name + b" /FlateDecode ] /Length "
            + str(len(armored)).encode() + b" >>\nstream\n"
            + armored + b"\nendstream",
            b"<< /Count 1 /Kids [ 3 0 R ] /Type /Pages >>",
        ]
        out = bytearray(b"%PDF-1.4\n")
        for i, body in enumerate(bodies, 1):
            out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
        return bytes(out) + b"\n%%EOF\n"

    def test_reportlab_chain_reads_text(self):
        # the regression: /ASCII85Decode dropped the stream, the reader
        # concluded "scanned images?", the Sources panel showed the
        # warning mark. The armor comes off; the text reads.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flowchart.pdf"
            path.write_bytes(self._reportlab_pdf())
            read = pdf.read_pdf(path)
        self.assertIn("BS Applied Intelligence - Course Flow", read.text)
        self.assertEqual(read.notes, [])

    def test_unsupported_filter_still_yields_the_placeholder(self):
        # unchanged degradation: a filter we do not speak (LZW) keeps the
        # stream dropped — the placeholder, never garbage
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lzw.pdf"
            path.write_bytes(self._reportlab_pdf(filter_name=b"/LZWDecode"))
            with self.assertRaises(pdf.PDFError):
                pdf.read_pdf(path)

    def test_armor_variants_all_decode(self):
        payload = b"attack at dawn"
        armored = a85encode(payload, adobe=True)
        # the Adobe wrapper CPython writes (<~ ... ~>) ...
        self.assertEqual(pdf._a85_decode(armored), payload)
        # the bare form ReportLab actually streams (no '<~') ...
        self.assertEqual(pdf._a85_decode(armored[2:]), payload)
        # a lost '~>' must not kill the stream ('~' is never data: the
        # alphabet ends at 'u', so the marker is unambiguous) ...
        self.assertEqual(pdf._a85_decode(armored[:-2]), payload)
        # 'z' zero groups and writer line-wraps ride along
        self.assertEqual(pdf._a85_decode(b"z~>"), b"\x00\x00\x00\x00")
        self.assertEqual(pdf._a85_decode(armored[:2] + b"\n  " + armored[2:]),
                         payload)

    def test_undecodable_armor_still_returns_none(self):
        # binary junk is not salvageable ASCII85 — the caller's note
        # ("scanned images?") beats a crash
        self.assertIsNone(pdf._a85_decode(b"\x80\x81\x82~>"))


if __name__ == "__main__":
    unittest.main()
