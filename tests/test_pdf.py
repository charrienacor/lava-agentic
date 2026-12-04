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
"""

from __future__ import annotations

import unittest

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


if __name__ == "__main__":
    unittest.main()
