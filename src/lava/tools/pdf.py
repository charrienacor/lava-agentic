"""A tolerant, dependency-free PDF reader: text, tables, images.

Why hand-rolled: the toolkit spec gives PDF the richest native treatment
(``read_file`` with text / tables / images modes, indexing, web fetch)
and the whole codebase is stdlib-only — pulling in pdfminer/pypdf would
break the $0/offline story the web server set. So this module implements
the subset that covers real-world exam/class documents:

* a TOLERANT object map: the raw file is scanned for ``N G obj ... endobj``
  bodies (no xref parsing — damaged linearized files still read), every
  stream is inflated (FlateDecode, with ReportLab's ASCII85 wrapper
  unwrapped first), and PDF 1.5+ object streams (ObjStm) are expanded
  so their nested objects exist too;
* a content-stream interpreter: ``Tm``/``Td``/``Tj``/``TJ`` operators with
  text positions, so lines know their x/y — the input for table
  extraction and for sane reading order;
* fonts via ``/ToUnicode`` CMaps (``bfchar``/``bfrange``), encoding
  ``/Differences``, and a latin-1 fallback — exotic encodings can still
  degrade, which is exactly what placeholder chunks are for;
* images: JPEG streams (``DCTDecode``) pass through byte-for-byte;
  flate RGB/Gray 8-bit streams are re-wrapped as PNG (zlib + CRC32).

Everything here is best-effort BY DESIGN: a broken page contributes a
note, never an exception — an unreadable file must land as a placeholder
chunk (``files_placeholder``), not kill the ingest.

Naming convention inside this module: dict keys parsed from the file
keep their leading slash (``/Type``); name VALUES (a reference target,
a filter) are stored slash-less, exactly as ``parse_value`` returns.
"""

from __future__ import annotations

import re
import struct
import zlib
from base64 import a85decode
from pathlib import Path

from lava.utils import MATH_RANGES, get_logger

log = get_logger("lava.pdf")


# --------------------------------------------------------------------------- #
# parsing PDF values                                                           #
# --------------------------------------------------------------------------- #

_WS = b" \t\r\n\f\x00"
_NUM_RE = re.compile(rb"[-+]?(\d+\.?\d*|\.\d+)")
_ESCAPES = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b",
            b"f": b"\f", b"(": b"(", b")": b")", b"\\": b"\\"}


# --------------------------------------------------------------------------- #
# the named simple-font encodings (PDF 32000-1 Tables D.1, D.2, B.2)          #
# --------------------------------------------------------------------------- #
#
# A simple font that carries /Encoding /WinAnsiEncoding (the base-14
# default ReportLab writes for text beyond pure ASCII) ships NO
# /ToUnicode map: the byte 0x96 IS the en dash by the encoding's own
# table, and reading those bytes as latin-1 left U+0096 control
# characters in the text. The tables below cover the high half of each
# named encoding; the low half is ASCII everywhere.

def _table(cp1252_high: bool = False, mac_roman: bool = False,
           standard: bool = False, pdfdoc: bool = False) -> dict[int, str]:
    out = {i: chr(i) for i in range(0x20, 0x7F)}
    if cp1252_high:
        for i in range(0x80, 0x100):
            try:   # the codec is the authority — a hand-typed C1 table
                out[i] = bytes([i]).decode("cp1252")   # here was once
            except UnicodeDecodeError:                  # off by four (the
                pass                                    # undefined slots)
        out[0x7F] = "\u2022"   # ReportLab's bullet-in-the-unused-slot
    if mac_roman:
        for i in range(0x80, 0x100):
            try:
                out[i] = bytes([i]).decode("mac-roman")
            except UnicodeDecodeError:
                pass
        out[0x7F] = ""
    if standard:
        # StandardEncoding's high half (PDF 32000-1 Table D.2)
        _STD_HIGH = {
            0xA1: "\u00a1", 0xA2: "\u00a2", 0xA3: "\u00a3", 0xA4: "\u00a4",
            0xA5: "\u00a5", 0xA6: "\u00a6", 0xA7: "\u00a7", 0xA8: "\u00b4",
            0xA9: "\u00a9", 0xAA: "\u00aa", 0xAB: "\u00ab", 0xAC: "\u00ac",
            0xAD: "\u00ad", 0xAE: "\u00ae", 0xAF: "\u00af", 0xB0: "\u00b0",
            0xB1: "\u00b1", 0xB2: "\u00b2", 0xB3: "\u00b3", 0xB4: "\u00b4",
            0xB5: "\u00b5", 0xB6: "\u00b6", 0xB7: "\u00b7", 0xB8: "\u00b8",
            0xB9: "\u00b9", 0xBA: "\u00ba", 0xBB: "\u00bb", 0xBC: "\u00bc",
            0xBD: "\u00bd", 0xBE: "\u00be", 0xBF: "\u00bf", 0xC1: "\u00c1",
            0xC2: "\u00c2", 0xC3: "\u00c3", 0xC4: "\u00c4", 0xC5: "\u00c5",
            0xC6: "\u00c6", 0xC7: "\u00c7", 0xC8: "\u00c8", 0xC9: "\u00c9",
            0xCA: "\u00ca", 0xCB: "\u00cb", 0xCC: "\u00cc", 0xCD: "\u00cd",
            0xCE: "\u00ce", 0xCF: "\u00cf", 0xD0: "\u00d0", 0xD1: "\u00d1",
            0xD2: "\u00d2", 0xD3: "\u00d3", 0xD4: "\u00d4", 0xD5: "\u00d5",
            0xD6: "\u00d6", 0xD8: "\u00d8", 0xD9: "\u00d9", 0xDA: "\u00da",
            0xDB: "\u00db", 0xDC: "\u00dc", 0xDD: "\u00dd", 0xDE: "\u00de",
            0xDF: "\u00df", 0xE0: "\u00e0", 0xE1: "\u00e1", 0xE2: "\u00e2",
            0xE3: "\u00e3", 0xE4: "\u00e4", 0xE5: "\u00e5", 0xE6: "\u00e6",
            0xE7: "\u00e7", 0xE8: "\u00e8", 0xE9: "\u00e9", 0xEA: "\u00ea",
            0xEB: "\u00eb", 0xEC: "\u00ec", 0xED: "\u00ed", 0xEE: "\u00ee",
            0xEF: "\u00ef", 0xF1: "\u00f1", 0xF2: "\u00f2", 0xF3: "\u00f3",
            0xF4: "\u00f4", 0xF5: "\u00f5", 0xF6: "\u00f6", 0xF7: "\u00f7",
            0xF8: "\u00f8", 0xF9: "\u00f9", 0xFA: "\u00fa", 0xFB: "\u00fb",
            0xFC: "\u00fc", 0xFD: "\u00fd", 0xFE: "\u00fe"}
        out.update(_STD_HIGH)
        out[0x7F] = ""
    if pdfdoc:
        # PDFDocEncoding (PDF 32000-1 Table D.1): like latin-1 with a
        # different C1 block, plus a handful of high assignments
        for i in range(0xA0, 0x100):
            out[i] = chr(i)
        _PDFDOC_C1 = {0x18: "\u02d8", 0x19: "\u02c7", 0x1A: "\u02c6",
                      0x1B: "\u02d9", 0x1C: "\u02dd", 0x1D: "\u02db",
                      0x1E: "\u02da", 0x1F: "\u02dc", 0x80: "\u2022",
                      0x82: "\u201a", 0x83: "\u0192", 0x84: "\u201e",
                      0x85: "\u2026", 0x86: "\u2020", 0x87: "\u2021",
                      0x89: "\u2030", 0x8A: "\u0160", 0x8B: "\u2039",
                      0x8C: "\u0152", 0x8D: "\u017d", 0x8E: "\u00ad",
                      0x91: "\u2018", 0x92: "\u2019", 0x93: "\u201c",
                      0x94: "\u201d", 0x95: "\u2022", 0x96: "\u2013",
                      0x97: "\u2014", 0x99: "\u2122", 0x9A: "\u0161",
                      0x9B: "\u203a", 0x9C: "\u0153", 0x9D: "\u017e",
                      0x9E: "\u0178", 0xA0: "\u20ac", 0xFD: "\u00ba",
                      0xFE: "\u00aa", 0xFF: ""}
        out.update(_PDFDOC_C1)
    return out


_ENCODING_TABLES: dict[bytes, dict[int, str]] = {
    # keys are slash-less names (parse_value strips the "/" from PDF
    # names — see its docstring); both spellings accepted anyway
    b"WinAnsiEncoding": _table(cp1252_high=True),
    b"MacRomanEncoding": _table(mac_roman=True),
    b"StandardEncoding": _table(standard=True),
    b"PDFDocEncoding": _table(pdfdoc=True),
    b"/WinAnsiEncoding": _table(cp1252_high=True),
    b"/MacRomanEncoding": _table(mac_roman=True),
    b"/StandardEncoding": _table(standard=True),
    b"/PDFDocEncoding": _table(pdfdoc=True),
}

# the /Differences glyph names an answer actually meets (the AGL
# names for punctuation, dashes, quotes and the diacritics of the
# corpora this reader targets — enough to repair a Difference that
# remaps the en dash or the eñe without shipping the whole AGL)
_GLYPH_NAME_UNI: dict[str, str] = {
    "bullet": "\u2022", "endash": "\u2013", "emdash": "\u2014",
    "ellipsis": "\u2026", "dagger": "\u2020", "daggerdbl": "\u2021",
    "quoteleft": "\u2018", "quoteright": "\u2019", "quotedblleft": "\u201c",
    "quotedblright": "\u201d", "quotesingle": "'", "quotedbl": '"',
    "hyphen": "-", "minus": "\u2212", "periodcentered": "\u00b7",
    "space": " ", "nbspace": "\u00a0", "Euro": "\u20ac",
    "ntilde": "\u00f1", "Ntilde": "\u00d1", "eacute": "\u00e9",
    "Eacute": "\u00c9", "ampersand": "&", "numbersign": "#",
    "percent": "%", "asciicircum": "^", "asciitilde": "~",
    "guillemotleft": "\u00ab", "guillemotright": "\u00bb",
    "guilsinglleft": "\u2039", "guilsinglright": "\u203a",
    "mu": "\u00b5", "dotlessi": "\u0131", "trademark": "\u2122",
    "copyright": "\u00a9", "registered": "\u00ae", "degree": "\u00b0",
    "plusminus": "\u00b1", "divide": "\u00f7", "multiply": "\u00d7",
    "afii61352": "\u2116", "parenleft": "(", "parenright": ")",
    "florin": "\u0192", "fraction": "\u2044", "fl": "\ufb02",
    "fi": "\ufb01", "Lslash": "\u0141", "lslash": "\u0142",
    "OE": "\u0152", "oe": "\u0153", "Scaron": "\u0160", "scaron": "\u0161",
    "Zcaron": "\u017d", "zcaron": "\u017e", "Ydieresis": "\u0178",
    "euro": "\u20ac", "perthousand": "\u2030",
}


def _skip_ws(buf: bytes, pos: int) -> int:
    while pos < len(buf) and buf[pos:pos + 1] in (b" ", b"\t", b"\r", b"\n",
                                                  b"\f", b"\x00"):
        pos += 1
    return pos


def _num(text: bytes):
    return float(text) if b"." in text else int(text)


def _parse_string(buf: bytes, pos: int) -> tuple[bytes, int]:
    """Literal string at ``(``pos — nested parens, \\-escapes, octal."""
    pos += 1
    out = bytearray()
    depth = 1
    while pos < len(buf):
        c = buf[pos:pos + 1]
        if c == b"\\":
            nxt = buf[pos + 1:pos + 2]
            if nxt in _ESCAPES:
                out += _ESCAPES[nxt]
                pos += 2
                continue
            if nxt and nxt in b"01234567":
                # up to THREE octal digits total (PDF 32000-1 §7.3.4.2);
                # the loop must leave pos one PAST the last digit it took
                # — stopping ON it leaked that digit into the string
                # ("\\226" decoded to \\x96 + a stray "6", so
                # "2027–2028" read as "2027\\x9662028")
                oct_digits = b""
                while len(oct_digits) < 3 and \
                        buf[pos + 1:pos + 2] in (b"0", b"1", b"2", b"3",
                                                b"4", b"5", b"6", b"7"):
                    oct_digits += buf[pos + 1:pos + 2]
                    pos += 1
                out.append(int(oct_digits, 8) & 0xFF)
                pos += 1              # past the last octal digit
                continue
            pos += 2          # unknown escape: skip both bytes
            continue
        if c == b"(":
            depth += 1
        elif c == b")":
            depth -= 1
            if depth == 0:
                return bytes(out), pos + 1
        out += c
        pos += 1
    return bytes(out), pos


def _parse_hexstring(buf: bytes, pos: int) -> tuple[bytes, int]:
    end = buf.find(b">", pos)
    if end < 0:
        end = len(buf)
    digits = re.sub(rb"[^0-9A-Fa-f]", b"", buf[pos + 1:end])
    if len(digits) % 2:
        digits += b"0"
    try:
        return bytes.fromhex(digits.decode("ascii")), end + 1
    except ValueError:
        return b"", end + 1


# keyword/name/number patterns are ALWAYS matched with .match(buf, pos)
# so .end() is an absolute offset — matching on a slice and returning
# .end() as a position re-parses the same token forever (the infinite
# loop that once OOMed this reader)
_NAME_RE = re.compile(rb"/[^/\[\]<>()%\s]*")
_KW_RE = re.compile(rb"[A-Za-z'\"*]+")


def parse_value(buf: bytes, pos: int):
    """One PDF value at pos -> (python value, next pos).

    Dicts become ``{b"/Key": value}`` (keys keep the slash), arrays
    become lists, numbers int/float, strings bytes, names slash-less
    bytes. A reference ``N G R`` becomes ``("ref", N, G)`` so callers
    resolve it against the object map; keywords (``endobj``, operators)
    come back as str.
    """
    pos = _skip_ws(buf, pos)
    if pos >= len(buf):
        return None, pos
    c = buf[pos:pos + 1]
    if c == b"<":
        if buf[pos:pos + 2] == b"<<":
            d: dict = {}
            pos += 2
            while True:
                pos = _skip_ws(buf, pos)
                if buf[pos:pos + 2] == b">>":
                    return d, pos + 2
                if pos >= len(buf):
                    return d, pos
                key, pos = parse_value(buf, pos)
                if not isinstance(key, bytes):
                    return d, pos          # broken dict: keep what we have
                val, pos = parse_value(buf, pos)
                d[b"/" + key] = val
        return _parse_hexstring(buf, pos)
    if c == b"(":
        return _parse_string(buf, pos)
    if c == b"/":
        m = _NAME_RE.match(buf, pos)
        raw = m.group(0)[1:] if m else b""
        try:
            name = re.sub(rb"#([0-9A-Fa-f]{2})",
                          lambda h: bytes([int(h.group(1), 16)]), raw)
        except ValueError:
            name = raw
        return name, pos + len(raw) + 1
    if c == b"[":
        arr: list = []
        pos += 1
        while True:
            pos = _skip_ws(buf, pos)
            if pos >= len(buf):
                return arr, pos
            if buf[pos:pos + 1] == b"]":
                return arr, pos + 1
            val, pos = parse_value(buf, pos)
            arr.append(val)
    if c in (b"-", b"+", b".") or c.isdigit():
        m = _NUM_RE.match(buf, pos)
        if m:
            first = _num(m.group(0))
            pos2 = _skip_ws(buf, m.end())
            m2 = _NUM_RE.match(buf, pos2)
            if m2:
                pos3 = _skip_ws(buf, m2.end())
                if buf[pos3:pos3 + 1] == b"R":
                    return ("ref", first, _num(m2.group(0))), pos3 + 1
            return first, m.end()
    m = _KW_RE.match(buf, pos)
    if m:
        return m.group(0).decode("latin-1", "replace"), m.end()
    return None, pos + 1


class PDFError(ValueError):
    """A file that is not a readable PDF (empty, encrypted, hopeless)."""


def _is_ref(v) -> bool:
    return isinstance(v, tuple) and len(v) == 3 and v[0] == "ref"


# --------------------------------------------------------------------------- #
# the tolerant object map                                                      #
# --------------------------------------------------------------------------- #

def _a85_decode(data: bytes) -> bytes | None:
    """PDF's ASCII85Decode (the Adobe variant): 'z' zero groups, a '~>'
    terminator, whitespace allowed anywhere between. Tolerant: a missing
    '~>' (or a stray '<~' wrapper) must not kill the stream — '~' can
    never be a data character (the alphabet ends at 'u'), so the armor
    markers are unambiguous."""
    try:
        return a85decode(data, adobe=True)
    except ValueError:
        pass
    stripped = data.strip(b" \t\n\r\v\f\x00")
    if stripped.startswith(b"<~"):
        stripped = stripped[2:]
    if stripped.endswith(b"~>"):
        stripped = stripped[:-2]
    elif stripped.endswith(b"~"):
        stripped = stripped[:-1]
    try:
        return a85decode(stripped)
    except ValueError:
        return None


class _Objects:
    """Every indirect object we can find, by (num, gen).

    Values are ``(value, stream_bytes|None)``. Two passes: raw bodies
    first (covers damaged xrefs and linearized files), then object
    streams are expanded so modern PDFs' nested objects exist.
    """

    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.map: dict[tuple[int, int], tuple[object, bytes | None]] = {}
        self._scan_raw()
        self._expand_objstm()

    def _scan_raw(self) -> None:
        for m in re.finditer(rb"(\d+)\s+(\d+)\s+obj\b", self.buf):
            num, gen = int(m.group(1)), int(m.group(2))
            if (num, gen) in self.map:
                continue
            try:
                value, pos = parse_value(self.buf, m.end())
                pos2 = _skip_ws(self.buf, pos)
                if self.buf[pos2:pos2 + 6] == b"stream":
                    stream, _ = self._stream_bytes(value, pos2)
                else:
                    stream = None
                self.map[(num, gen)] = (value, stream)
            except Exception:            # a broken body must not stop the rest
                continue

    def _stream_bytes(self, stream_dict, pos: int) -> tuple[bytes | None, int]:
        """Decoded bytes of a stream whose dict was parsed (pos -> 'stream')."""
        pos = _skip_ws(self.buf, pos)
        if self.buf[pos:pos + 6] != b"stream":
            return None, pos
        pos += 6
        if self.buf[pos:pos + 2] == b"\r\n":
            pos += 2
        elif self.buf[pos:pos + 1] in (b"\n", b"\r"):
            pos += 1
        end = None
        if isinstance(stream_dict, dict):
            length = stream_dict.get(b"/Length")
            if _is_ref(length):
                entry = self.map.get((length[1], length[2]))
                length = entry[0] if entry else None
            if isinstance(length, int) and 0 <= length <= len(self.buf) - pos:
                cand = _skip_ws(self.buf, pos + length)
                if self.buf[cand:cand + 9] == b"endstream":
                    end = pos + length
        if end is None:                   # tolerant path: find the marker
            end = self.buf.find(b"endstream", pos)
            if end < 0:
                end = len(self.buf)
        data = self.buf[pos:end]
        if data.endswith(b"\r\n"):
            data = data[:-2]
        elif data.endswith((b"\n", b"\r")):
            data = data[:-1]
        return self._filter(data, stream_dict), end

    def _filter(self, data: bytes, stream_dict) -> bytes | None:
        """Apply /Filter: FlateDecode inflates, ASCII85Decode unwraps the
        Adobe armor (ReportLab's default chain is [/ASCII85Decode
        /FlateDecode]), DCTDecode passes the JPEG through; anything else
        (LZW, JBIG2, RunLength...) is unsupported and returns None — the
        caller records a note, never garbage."""
        filt = stream_dict.get(b"/Filter") if isinstance(stream_dict, dict) else None
        names = [f.decode("latin-1", "replace") for f in
                 (filt if isinstance(filt, list) else ([filt] if filt else []))
                 if isinstance(f, bytes)]
        if not names:
            return data
        try:
            for name in names:
                if name in ("FlateDecode", "Fl"):
                    data = zlib.decompress(data)
                elif name in ("ASCII85Decode", "A85"):
                    data = _a85_decode(data)
                    if data is None:
                        return None
                elif name in ("DCTDecode", "DCT"):
                    return data if name == names[-1] else None
                else:
                    return None
            return data
        except zlib.error:
            return None

    def _expand_objstm(self) -> None:
        """PDF 1.5+ object streams: inflate, then parse inner objects."""
        for (num, gen), (value, stream) in list(self.map.items()):
            if not isinstance(value, dict) or value.get(b"/Type") != b"ObjStm":
                continue
            n, first = value.get(b"/N"), value.get(b"/First")
            if not isinstance(n, int) or not isinstance(first, int) or not stream:
                continue
            try:
                header = stream[:first].split()
                pairs = [(int(header[i]), int(header[i + 1]))
                         for i in range(0, 2 * n, 2)]
                for onum, off in pairs:
                    if (onum, 0) in self.map:
                        continue
                    val, _ = parse_value(stream, first + off)
                    self.map[(onum, 0)] = (val, None)
            except Exception:
                continue

    def entry(self, v):
        """A reference's (value, stream) entry, or None for non-refs."""
        if _is_ref(v):
            return self.map.get((v[1], v[2]))
        return None

    def resolve(self, v):
        """Follow ONE ref level (spec-safe: refs to refs are illegal)."""
        e = self.entry(v)
        return e[0] if e is not None else v


# --------------------------------------------------------------------------- #
# fonts                                                                        #
# --------------------------------------------------------------------------- #

def _hex_utf16(raw: bytes) -> str:
    if len(raw) % 2:
        raw += b"\x00"
    return raw.decode("utf-16-be", "replace")


# The ToUnicode map is not always trustworthy: math PDFs routinely
# emit a placeholder map (Cambria Math maps its summation glyph to
# U+03C3 and a large variant to U+0DCD). These ranges are where a
# glyph fallback is allowed to correct a wrong primary mapping.
_MATH_SYMBOL_RANGES = (
    (0x2190, 0x21FF),       # arrows
    (0x2200, 0x22FF),       # mathematical operators
    (0x27C0, 0x27EF),       # miscellaneous mathematical symbols-A
    (0x2980, 0x2AFF),       # miscellaneous mathematical symbols-B
    (0x2B00, 0x2BFF),       # miscellaneous symbols and arrows
)


def _is_math_symbol(text: str) -> bool:
    if len(text) != 1:
        return False
    point = ord(text)
    return any(lo <= point <= hi for lo, hi in _MATH_SYMBOL_RANGES)


def _tt_tables(data: bytes) -> dict[str, tuple[int, int]]:
    """A TrueType/OpenType table directory -> tag -> (offset, length)."""
    tables: dict[str, tuple[int, int]] = {}
    try:
        count = struct.unpack_from(">H", data, 4)[0]
    except struct.error:
        return tables
    for i in range(count):
        pos = 12 + i * 16
        if pos + 16 > len(data):
            break
        tag = data[pos:pos + 4].decode("latin-1")
        offset, length = struct.unpack_from(">II", data, pos + 8)
        if offset > len(data):
            continue
        tables[tag] = (offset, min(length, len(data) - offset))
    return tables


def _tt_cmap_reverse(data: bytes, tables: dict) -> dict[int, int]:
    """The embedded font's cmap -> {glyph id: Unicode codepoint}.

    Formats 4 (BMP) and 12 (full Unicode) cover the fonts the PDF
    reader meets in practice. This is the FALLBACK, not the primary
    decoder: it exists to repair placeholder ToUnicode mappings.
    """
    entry = tables.get("cmap")
    if entry is None:
        return {}
    base = entry[0]
    try:
        count = struct.unpack_from(">H", data, base + 2)[0]
    except struct.error:
        return {}
    reverse: dict[int, int] = {}

    def put(gid: int, code: int) -> None:
        if gid and code != 0xFFFF and gid not in reverse:
            reverse[gid] = code

    for i in range(count):
        rec = base + 4 + i * 8
        if rec + 8 > len(data):
            break
        _platform, _encoding, offset = struct.unpack_from(">HHI", data, rec)
        sub = base + offset
        if sub + 2 > len(data):
            continue
        try:
            fmt = struct.unpack_from(">H", data, sub)[0]
            if fmt == 4:                       # BMP segments
                seg_x2 = struct.unpack_from(">H", data, sub + 6)[0]
                seg = seg_x2 // 2
                end_p = sub + 14
                start_p = end_p + seg_x2 + 2
                delta_p = start_p + seg_x2
                range_p = delta_p + seg_x2
                if range_p + seg_x2 > len(data):
                    continue
                for s in range(seg):
                    end = struct.unpack_from(">H", data, end_p + 2 * s)[0]
                    start = struct.unpack_from(">H", data, start_p + 2 * s)[0]
                    delta = struct.unpack_from(">H", data, delta_p + 2 * s)[0]
                    ro = struct.unpack_from(">H", data, range_p + 2 * s)[0]
                    for code in range(start, end + 1):
                        if code == 0xFFFF:
                            continue
                        if ro == 0:
                            gid = (code + delta) & 0xFFFF
                        else:
                            pos = range_p + 2 * s + ro + 2 * (code - start)
                            if pos + 2 > len(data):
                                continue
                            gid = struct.unpack_from(">H", data, pos)[0]
                            if gid:
                                gid = (gid + delta) & 0xFFFF
                        put(gid, code)
            elif fmt == 12:                    # full Unicode groups
                groups = struct.unpack_from(">I", data, sub + 12)[0]
                for g in range(groups):
                    pos = sub + 16 + g * 12
                    if pos + 12 > len(data):
                        break
                    start, end, start_gid = struct.unpack_from(
                        ">III", data, pos)
                    if end < start or end - start > 0x110000:
                        continue
                    for code in range(start, end + 1):
                        put(start_gid + (code - start), code)
        except struct.error:
            continue
    return reverse


def _tt_math_variants(data: bytes, tables: dict) -> dict[int, int]:
    """OpenType MATH variants -> base glyph id.

    A large summation is not a Unicode codepoint of its own: it is a
    variant glyph whose base is ``summation`` (U+2211). The MATH table
    is how the font itself records that relationship, so a variant can
    borrow its base's Unicode character even when ToUnicode cannot.
    """
    entry = tables.get("MATH")
    if entry is None:
        return {}
    base = entry[0]
    try:
        variants = base + struct.unpack_from(">H", data, base + 8)[0]
        vert_cov = variants + struct.unpack_from(">H", data, variants + 2)[0]
        horiz_cov = variants + struct.unpack_from(">H", data, variants + 4)[0]
        vert_count = struct.unpack_from(">H", data, variants + 6)[0]
        horiz_count = struct.unpack_from(">H", data, variants + 8)[0]
        constructions = [
            variants + struct.unpack_from(
                ">H", data, variants + 10 + 2 * i)[0]
            for i in range(vert_count + horiz_count)
        ]
    except struct.error:
        return {}

    def coverage(offset: int) -> dict[int, int]:
        cov: dict[int, int] = {}
        try:
            fmt = struct.unpack_from(">H", data, offset)[0]
            count = struct.unpack_from(">H", data, offset + 2)[0]
            if fmt == 1:
                for i in range(count):
                    gid = struct.unpack_from(
                        ">H", data, offset + 4 + 2 * i)[0]
                    cov[gid] = i
            elif fmt == 2:
                for i in range(count):
                    pos = offset + 4 + 6 * i
                    start, end, index = struct.unpack_from(
                        ">HHH", data, pos)
                    for gid in range(start, end + 1):
                        cov[gid] = index + (gid - start)
        except struct.error:
            pass
        return cov

    out: dict[int, int] = {}
    for cov_offset, total, first in ((vert_cov, vert_count, 0),
                                     (horiz_cov, horiz_count, vert_count)):
        if total <= 0:
            continue
        for gid, index in coverage(cov_offset).items():
            if first + index >= len(constructions):
                continue
            construction = constructions[first + index]
            try:
                count = struct.unpack_from(">H", data, construction + 2)[0]
                for j in range(count):
                    variant = struct.unpack_from(
                        ">H", data, construction + 4 + 4 * j)[0]
                    out.setdefault(variant, gid)
            except struct.error:
                continue
    return out


class _Font:
    """Bytes -> text via /ToUnicode, /Encoding (named or /Differences
    over a /BaseEncoding), or latin-1."""

    def __init__(self, font_dict: dict, objects: _Objects) -> None:
        self.cmap: dict[int, str] = {}
        self.two_byte = False
        self.math_font = False
        self.glyph_chars: dict[int, str] = {}
        self.cid_to_gid: bytes | None = None
        sub = objects.resolve(font_dict.get(b"/Subtype"))
        if isinstance(sub, bytes) and sub == b"Type0":
            self.two_byte = True
        basefont = objects.resolve(font_dict.get(b"/BaseFont"))
        if isinstance(basefont, bytes):
            self.math_font = b"math" in basefont.lower()
        self._tounicode(font_dict, objects)
        if self.two_byte:
            self._embedded_glyphs(font_dict, objects)
        if not self.cmap:
            self._encoding(font_dict, objects)
        if not self.cmap:
            for i in range(0x20, 0x100):     # latin-1 baseline
                self.cmap.setdefault(i, chr(i))

    # -- named encodings (the base-14 story) ------------------------ #
    #
    # A simple font with /Encoding /WinAnsiEncoding (ReportLab's
    # default for text outside pure ASCII) has NO /ToUnicode map: the
    # byte 0x96 IS the en dash by the encoding's own table. Decoding
    # those bytes as latin-1 left U+0096 control characters in the
    # text — and ReportLab additionally maps the bullet to the
    # otherwise-unused 0x7F slot, which every real reader honors.

    def _encoding(self, font_dict: dict, objects: _Objects) -> None:
        enc = objects.resolve(font_dict.get(b"/Encoding"))
        if isinstance(enc, bytes):
            base = _ENCODING_TABLES.get(enc)
            if base:
                self.cmap.update(base)
            return
        if isinstance(enc, dict):
            # an encoding DICT: /Differences applied over /BaseEncoding
            # (the spec's default for a nonsymbolic font is Standard)
            base_name = objects.resolve(enc.get(b"/BaseEncoding"))
            base = _ENCODING_TABLES.get(base_name) \
                if isinstance(base_name, bytes) else None
            if base:
                self.cmap.update(base)
            self._differences(font_dict, objects)

    def _tounicode(self, font_dict: dict, objects: _Objects) -> None:
        entry = objects.entry(font_dict.get(b"/ToUnicode"))
        if not entry or not entry[1]:
            return
        try:
            self._parse_cmap(entry[1])
        except Exception:
            pass

    def _parse_cmap(self, data: bytes) -> None:
        """Parse bfchar/bfrange entries.

        A bfrange has two grammars: ``<lo> <hi> <dst>`` and
        ``<lo> <hi> [<dst> ...]``. They MUST be matched as ONE
        alternation: parsing the single-destination form separately lets
        it reinterpret an array's first three values as a range. That
        exact bug mapped 8,670 codes to "=" on a Cambria Math font — the
        array ``[<002B> <2212> <003D>]`` became the range
        U+002B..U+2212 ending at "=", erasing every equation symbol. The
        array alternative consumes the whole bracket, so its inner hex
        strings can never be read as another entry.
        """
        text = data.decode("latin-1", "replace")
        for m in re.finditer(r"beginbfchar(.*?)endbfchar", text, re.S):
            for mm in re.finditer(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>",
                                  m.group(1)):
                self.cmap[int(mm.group(1), 16)] = \
                    _hex_utf16(bytes.fromhex(mm.group(2)))
        entry_re = re.compile(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*"
            r"(?:\[(.*?)\]|<([0-9A-Fa-f]+)>)", re.S)
        for m in re.finditer(r"beginbfrange(.*?)endbfrange", text, re.S):
            for mm in entry_re.finditer(m.group(1)):
                lo, hi = int(mm.group(1), 16), int(mm.group(2), 16)
                if not (0 <= hi - lo <= 65535):
                    continue
                if mm.group(3) is not None:      # destination array
                    dsts = re.findall(r"<([0-9A-Fa-f]+)>", mm.group(3))
                    for i, dst in enumerate(dsts[: hi - lo + 1]):
                        self.cmap[lo + i] = _hex_utf16(
                            bytes.fromhex(dst))
                    continue
                raw_dst = bytes.fromhex(mm.group(4))
                if not raw_dst:
                    continue
                # destinations are UTF-16BE; a 4-byte value is a
                # surrogate pair (math italic letters live above U+FFFF)
                width = len(raw_dst) if len(raw_dst) in (2, 4) else 2
                base = int.from_bytes(raw_dst, "big")
                for offset, code in enumerate(range(lo, hi + 1)):
                    try:
                        raw = (base + offset).to_bytes(width, "big")
                    except OverflowError:
                        break
                    self.cmap[code] = _hex_utf16(raw)

    def _embedded_glyphs(self, font_dict: dict, objects: _Objects) -> None:
        """The embedded font's cmap + MATH variants, as a fallback.

        This is what repairs equations when ToUnicode lies: a Cambria
        Math PDF maps its summation glyph to ``σ`` and a large
        summation variant to a stray Malayalam codepoint. The font
        itself still knows the base glyph is ``summation`` (U+2211) and
        that the large glyph is a MATH variant of it, so that truth is
        used whenever the primary mapping is missing or is not a math
        symbol while the fallback is.
        """
        try:
            descendants = objects.resolve(font_dict.get(b"/DescendantFonts"))
            cid_font = (objects.resolve(descendants[0])
                        if isinstance(descendants, list) and descendants
                        else font_dict)
            if not isinstance(cid_font, dict):
                return
            if not self.math_font:
                descendant_base = objects.resolve(
                    cid_font.get(b"/BaseFont"))
                if isinstance(descendant_base, bytes):
                    self.math_font = b"math" in descendant_base.lower()
            descriptor = objects.resolve(cid_font.get(b"/FontDescriptor"))
            if not isinstance(descriptor, dict):
                return
            raw = descriptor.get(b"/FontFile2")
            entry = objects.entry(raw) if _is_ref(raw) else None
            if not entry or not entry[1]:
                return
            data = entry[1]
            tables = _tt_tables(data)
            reverse = _tt_cmap_reverse(data, tables)
            glyphs: dict[int, str] = {}
            for gid, code in reverse.items():
                try:
                    glyphs[gid] = chr(code)
                except ValueError:
                    pass
            for variant, base_gid in _tt_math_variants(data, tables).items():
                code = reverse.get(base_gid)
                if code is not None:
                    try:
                        glyphs.setdefault(variant, chr(code))
                    except ValueError:
                        pass
            self.glyph_chars = glyphs
            raw_map = cid_font.get(b"/CIDToGIDMap")
            if isinstance(raw_map, bytes) and raw_map == b"Identity":
                self.cid_to_gid = None
            else:
                map_entry = (objects.entry(raw_map)
                             if _is_ref(raw_map) else None)
                if map_entry and map_entry[1]:
                    self.cid_to_gid = map_entry[1]
        except Exception:
            self.glyph_chars = {}
            self.cid_to_gid = None

    def _glyph_char(self, code: int) -> str:
        if not self.glyph_chars:
            return ""
        if self.cid_to_gid is not None:
            pos = code * 2
            if pos + 1 >= len(self.cid_to_gid):
                return ""
            gid = (self.cid_to_gid[pos] << 8) | self.cid_to_gid[pos + 1]
        else:
            gid = code
        return self.glyph_chars.get(gid, "")

    def _decode_code(self, code: int) -> str:
        """One CID -> text, preferring the font's math truth when the
        ToUnicode map is a placeholder."""
        primary = self.cmap.get(code, "")
        fallback = self._glyph_char(code)
        if not fallback:
            return primary
        if not primary:
            return fallback
        if (self.math_font and _is_math_symbol(fallback)
                and not _is_math_symbol(primary)):
            return fallback
        return primary

    def _differences(self, font_dict: dict, objects: _Objects) -> None:
        enc = objects.resolve(font_dict.get(b"/Encoding"))
        if not isinstance(enc, dict):
            return
        diffs = objects.resolve(enc.get(b"/Differences"))
        if not isinstance(diffs, list):
            return
        code = 0
        for item in diffs:
            if isinstance(item, (int, float)):
                code = int(item)
            elif isinstance(item, bytes):
                name = item.decode("latin-1", "replace")
                mapped = _GLYPH_NAME_UNI.get(name)
                self.cmap[code] = mapped if mapped else name[:1]
                code += 1

    def decode(self, raw: bytes) -> str:
        if self.two_byte:
            if len(raw) % 2:
                raw += b"\x00"
            return "".join(self._decode_code((raw[i] << 8) | raw[i + 1])
                           for i in range(0, len(raw), 2))
        return "".join(self.cmap.get(b, "") for b in raw)


# --------------------------------------------------------------------------- #
# content-stream interpreter                                                  #
# --------------------------------------------------------------------------- #

class _Piece:
    __slots__ = ("x", "y", "text", "size")

    def __init__(self, x: float, y: float, text: str, size: float) -> None:
        self.x, self.y, self.text, self.size = x, y, text, size


def _parse_tj_array(stream: bytes, pos: int) -> tuple[list, int]:
    """A TJ array -> its parts (strings kept, kern numbers dropped)."""
    pos += 1
    parts: list = []
    while pos < len(stream):
        c = stream[pos:pos + 1]
        if c == b"]":
            return parts, pos + 1
        if c == b"(":
            raw, pos = _parse_string(stream, pos)
            parts.append(raw)
            continue
        if c == b"<" and stream[pos:pos + 2] != b"<<":
            raw, pos = _parse_hexstring(stream, pos)
            parts.append(raw)
            continue
        m = _NUM_RE.match(stream, pos)
        if m:
            parts.append(_num(m.group(0)))
            pos = m.end()
            continue
        pos += 1
    return parts, pos


def _content_tokens(stream: bytes):
    """Yield (kind, value): 'op' keywords, 'str', 'num', 'name',
    'tjarray' (a TJ array's decoded parts), 'dict' (skipped inline)."""
    pos, n = 0, len(stream)
    while pos < n:
        c = stream[pos:pos + 1]
        if c in (b" ", b"\t", b"\r", b"\n", b"\f", b"\x00"):
            pos += 1
            continue
        if c == b"%":                       # comment
            nl = stream.find(b"\n", pos)
            pos = n if nl < 0 else nl + 1
            continue
        if c == b"(":
            raw, pos = _parse_string(stream, pos)
            yield "str", raw
            continue
        if c == b"<":
            if stream[pos:pos + 2] == b"<<":
                _, pos = parse_value(stream, pos)
                yield "dict", None
            else:
                raw, pos = _parse_hexstring(stream, pos)
                yield "str", raw
            continue
        if c == b"/":
            m = _NAME_RE.match(stream, pos)
            yield "name", m.group(0)[1:] if m else b""
            pos = m.end() if m else pos + 1
            continue
        if c == b"[":
            arr, pos = _parse_tj_array(stream, pos)
            yield "tjarray", arr
            continue
        if c in (b"-", b"+", b".") or c.isdigit():
            m = _NUM_RE.match(stream, pos)
            if m:
                yield "num", _num(m.group(0))
                pos = m.end()
                continue
        m = _KW_RE.match(stream, pos)
        if m:
            yield "op", m.group(0).decode("latin-1")
            pos = m.end()
        else:
            pos += 1


def interpret_page(stream: bytes, fonts: dict) -> list[_Piece]:
    """Run one page's content stream -> positioned text pieces.

    Positions are approximate by design: we track the text matrix's
    translation (``Tm`` e/f, ``Td``/``TD`` line moves) — enough for
    reading order and table columns, immune to the rotation/skew
    nonsense a stdlib reader has no business modeling.
    """
    pieces: list[_Piece] = []
    ops: list = []
    x = y = 0.0
    size = 10.0
    font = fonts.get(None)
    for kind, val in _content_tokens(stream):
        if kind != "op":
            ops.append((kind, val))
            continue
        nums = [v for k, v in ops if k == "num"][-6:]
        strs = [v for k, v in ops if k == "str"]
        try:
            if val == "BT":
                # BT resets the text + line matrices (PDF 32000-1 §9.4):
                # every BT...ET block positions from (0, 0) again
                x = y = 0.0
            elif val == "Tf" and nums:
                fname = [v for k, v in ops if k == "name"][-1:] or [None]
                font = fonts.get(b"/" + fname[0] if fname[0] else None,
                                 fonts.get(None))
                size = abs(float(nums[-1])) or 10.0
            elif val == "Tm" and len(nums) >= 6:
                x, y = float(nums[-2]), float(nums[-1])
            elif val in ("Td", "TD") and len(nums) >= 2:
                x += float(nums[-2])
                y += float(nums[-1])
            elif val == "Tj" and strs:
                _emit(pieces, strs[0], font, x, y, size)
            elif val == "TJ":
                for arr in [v for k, v in ops if k == "tjarray"]:
                    joined = b"".join(p for p in arr if isinstance(p, bytes))
                    if joined:
                        _emit(pieces, joined, font, x, y, size)
            elif val == "'" and strs:
                _emit(pieces, strs[0], font, x, y, size)
            elif val == '"' and strs:
                _emit(pieces, strs[-1], font, x, y, size)
        except Exception:
            pass                              # one bad operator skips
        ops = []
    return pieces


def _emit(pieces, raw: bytes, font, x: float, y: float, size: float) -> None:
    if not raw:
        return
    text = font.decode(raw) if font else raw.decode("latin-1", "replace")
    if not text.strip():
        return
    pieces.append(_Piece(x, y, text.strip(), size or 10.0))


# --------------------------------------------------------------------------- #
# reading order: pieces -> lines                                               #
# --------------------------------------------------------------------------- #

# Math runs are emitted in LOGICAL order inside the content stream: a
# fraction's numerator and denominator, or a subscript and its own
# sub-subscript, arrive in reading order even though their baselines
# differ. Rebuilding those runs by x position alone scrambles them, so
# equation rows are recognised and their fragments are re-emitted in
# content order. Prose and tables keep the geometric x order. The
# ranges themselves (which characters count as math) are the ONE
# shared list in lava.utils.MATH_RANGES — the same list the answer
# composer typesets by, so the reader and the composer can never
# disagree about what math looks like (the two files once carried
# byte-identical private copies of it, "kept in sync" by a comment).

# A relation is what makes a row an equation rather than a sentence
# that merely mentions a variable.
_MATH_RELATIONS = frozenset("=←→~≈≤≥<>∑∫√")


def _is_math_text(text: str) -> bool:
    for ch in text:
        point = ord(ch)
        if any(lo <= point <= hi for lo, hi in MATH_RANGES):
            return True
    return False


def _row_span(group: list[_Piece]) -> tuple[float, float]:
    """Approximate left/right extent of a line, in points."""
    return (min(p.x for p in group),
            max(p.x + len(p.text) * p.size * 0.5 for p in group))


def _lines_from_pieces(pieces: list[_Piece],
                       math_blocks: bool = True) -> list[list[_Piece]]:
    """Pieces -> visual lines, with equation fragments reassembled.

    The first pass clusters on baseline. Tolerance uses the LARGER of
    the piece and its row: a 13.5pt subscript 5.6pt below an 18pt
    baseline belongs to that line, but testing only the piece's own
    size (5.4pt) would strand it on a line of its own.

    The second pass is for math. Numerators, denominators, summation
    limits and sub-subscripts sit above/below the baseline yet are
    emitted in logical order. An equation row therefore pulls in nearby
    SHORT fragments and emits the whole block in content order;
    ordinary prose and table rows keep strict geometric order.
    """
    if not pieces:
        return []
    order = {id(p): i for i, p in enumerate(pieces)}
    rows: list[list[_Piece]] = []
    baselines: list[float] = []
    sizes: list[float] = []

    def row_x_near(group: list[_Piece], piece: _Piece, margin: float) -> bool:
        x0, x1 = _row_span(group)
        px0 = piece.x
        px1 = piece.x + len(piece.text) * piece.size * 0.5
        return not (px0 > x1 + margin or px1 < x0 - margin)

    for p in sorted(pieces, key=lambda q: (-q.y, q.x)):
        best = -1
        best_delta = 0.0
        for i, baseline in enumerate(baselines):
            delta = abs(baseline - p.y)
            # A piece at its own baseline joins purely by y, as before.
            # Reaching further (to capture a script or prime) is only
            # allowed when it is horizontally attached to that row;
            # otherwise distant diagram labels would be glued together.
            if delta <= max(2.5, p.size * 0.4):
                allowed = True
            elif delta <= max(2.5, max(p.size, sizes[i]) * 0.4):
                # Single characters (scripts, primes) follow the old
                # y-only rule: they often sit just past the row's right
                # edge, and their arrival is what widens the row span
                # for the fraction around them. Longer runs must also
                # be horizontally attached; a wrapped prose line must
                # not be pulled in.
                text = p.text.strip()
                allowed = (len(text) <= 1
                           or (len(text) <= 8
                               and row_x_near(rows[i], p,
                                              0.5 * max(p.size, sizes[i]))))
            else:
                allowed = False
            if allowed and (best < 0 or delta < best_delta):
                best, best_delta = i, delta
        if best < 0:
            rows.append([p])
            baselines.append(p.y)
            sizes.append(p.size)
        else:
            rows[best].append(p)
            sizes[best] = max(sizes[best], p.size)
            # Keep the row's original baseline. Re-basing it on a larger
            # piece that joined from a script position would pull the
            # next prose line inside the tolerance.

    if not math_blocks:
        for group in rows:
            group.sort(key=lambda q: q.x)
        return rows

    def text_of(group: list[_Piece]) -> str:
        return "".join(p.text for p in group)

    def math_count(group: list[_Piece]) -> int:
        return sum(1 for p in group if _is_math_text(p.text))

    def min_order(group: list[_Piece]) -> int:
        return min(order[id(p)] for p in group)

    def is_fragment(group: list[_Piece]) -> bool:
        return len(text_of(group)) <= 8

    def is_seed(i: int) -> bool:
        """A row that can anchor an equation block."""
        group = rows[i]
        text = text_of(group)
        if _MATH_RELATIONS.intersection(text) and len(group) >= 4:
            return True
        return math_count(group) >= 2 and len(text) > 8

    def is_fragment_row(i: int) -> bool:
        """A row small enough to be a fraction part, limit or script."""
        group = rows[i]
        text = text_of(group)
        if _MATH_RELATIONS.intersection(text) and len(text) > 3:
            return False            # another equation, not part of one
        return is_fragment(group) or (
            math_count(group) >= 2 and len(text) > 8)

    def near(a: int, b: int) -> bool:
        if abs(baselines[a] - baselines[b]) > 1.5 * max(sizes[a], sizes[b]):
            return False
        ax0, ax1 = _row_span(rows[a])
        bx0, bx1 = _row_span(rows[b])
        margin = 0.5 * max(sizes[a], sizes[b])
        return not (ax1 < bx0 - margin or bx1 < ax0 - margin)

    seeds = [i for i in range(len(rows)) if is_seed(i)]
    seed_set = set(seeds)
    assigned: dict[int, int] = {}
    for i in range(len(rows)):
        if i in seed_set or not is_fragment_row(i):
            continue
        best = -1
        best_delta = 0.0
        for s in seeds:
            if not near(i, s):
                continue
            delta = abs(baselines[i] - baselines[s])
            if best < 0 or delta < best_delta:
                best, best_delta = s, delta
        # The fragment must come AFTER its seed in the content stream;
        # otherwise it belongs to the preceding line (a numerator the
        # exporter emitted before the base row).
        if best >= 0 and min_order(rows[i]) > min_order(rows[best]):
            assigned[i] = best

    # A numerator may sit over the gap AFTER its base row, and a wrapped
    # fraction can put its denominator one step beyond the seed's
    # radius. Re-attach through an already-placed fragment when that
    # lands the piece on a nearer equation row. The fragment still has
    # to follow that row's seed in the content stream.
    for _ in range(len(rows)):
        changed = False
        for i in range(len(rows)):
            if i in seed_set or not is_fragment_row(i):
                continue
            best_seed = assigned.get(i)
            best_distance = (abs(baselines[i] - baselines[best_seed])
                             if best_seed is not None else None)
            for anchor in assigned:
                if anchor == i or not near(i, anchor):
                    continue
                seed = assigned[anchor]
                if seed == best_seed:
                    continue
                if min_order(rows[i]) <= min_order(rows[seed]):
                    continue
                distance = abs(baselines[i] - baselines[seed])
                if best_distance is None or distance < best_distance:
                    best_seed, best_distance = seed, distance
            if best_seed is not None and assigned.get(i) != best_seed:
                assigned[i] = best_seed
                changed = True
        if not changed:
            break

    groups: list[tuple[float, list[_Piece]]] = []
    for seed in seeds:
        block = [seed]
        block.extend(i for i, s in assigned.items() if s == seed)
        group = [p for i in block for p in rows[i]]
        if len(block) > 1 or len({round(p.y, 3) for p in group}) > 1:
            group.sort(key=lambda p: order[id(p)])
        else:
            group.sort(key=lambda p: p.x)
        groups.append((baselines[seed], group))
    for i in range(len(rows)):
        if i in seed_set or i in assigned:
            continue
        group = rows[i]
        # Content order is only safe for math: prose rows can contain
        # small baseline shifts (italics, mixed fonts) that would look
        # like scripts but must still read left to right.
        if math_count(group) and len({round(p.y, 3) for p in group}) > 1:
            group.sort(key=lambda p: order[id(p)])
        else:
            group.sort(key=lambda p: p.x)
        groups.append((baselines[i], group))
    groups.sort(key=lambda item: -item[0])
    return [group for _, group in groups]


def _line_text(group: list[_Piece]) -> str:
    """Join a line's pieces, inserting a space where the x-gap says one."""
    parts: list[str] = []
    prev: _Piece | None = None
    for p in group:
        gap = (p.x - (prev.x + len(prev.text) * max(prev.size, 1) * 0.5)
               if prev else 0.0)
        if prev and gap > max(prev.size * 0.9, 3.0):
            parts.append(" ")
        parts.append(p.text)
        prev = p
    return "".join(parts).strip()


# --------------------------------------------------------------------------- #
# tables: x-gap clustering over consecutive lines                              #
# --------------------------------------------------------------------------- #

def _cells(group: list[_Piece]) -> tuple[list[tuple[float, str]], bool]:
    """Split one line into cells -> (cells, estimated_columns).

    Two signals, in order: x-gaps between pieces (a real tabular layout
    shows each cell as its own text op — real column x positions), then
    runs of 2+ spaces INSIDE a piece (tables whose renderer emitted one
    string per row — the column x positions must be ESTIMATED, so the
    caller aligns such rows positionally, not by x)."""
    cells: list[tuple[float, str]] = []
    run: list[_Piece] = []
    estimated = False
    prev: _Piece | None = None
    for p in group:
        gap = (p.x - (prev.x + len(prev.text) * max(prev.size, 1) * 0.5)
               if prev else 0.0)
        if run and gap > max(prev.size * 2.2, 8.0):
            cells += _split_spaces(run, run[0].x)
            estimated = True
            run = []
        run.append(p)
        prev = p
    if run:
        cells += _split_spaces(run, run[0].x)
    return [c for c in cells if c[1]], estimated


def _split_spaces(run: list[_Piece], x0: float) -> list[tuple[float, str]]:
    """A run of pieces at one x: one cell, or several when its text is
    space-padded (columns separated by runs of 2+ spaces). The column
    positions are estimates — the caller aligns on them positionally."""
    text = _line_text(run)
    if not re.search(r"\S\s{2,}\S", text):
        return [(x0, text)]
    char_w = max(run[0].size * 0.5, 1.0)
    out: list[tuple[float, str]] = []
    x = x0
    for piece in re.split(r"(\s{2,})", text):
        if piece.strip():
            out.append((x, piece.strip()))
        x += len(piece) * char_w
    return out


def _aligned(a: list[float], b: list[float], tol: float = 6.0) -> bool:
    """Two rows start their cells at (nearly) the same x positions."""
    if abs(len(a) - len(b)) > 1:
        return False
    i = j = matched = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tol:
            matched += 1
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return matched >= max(1, min(len(a), len(b)) - 1)


def _tables_from_lines(lines: list[list[_Piece]]) -> list[list[list[str]]]:
    """Runs of >=2 grid-like lines become tables (best effort).

    Rows with REAL column x positions align on x; rows whose columns
    were split from space padding (estimated x) align positionally —
    same column count, same first column start — because their
    estimated x values are only proportional to text length."""
    tables: list[list[list[str]]] = []
    run: list[list[str]] = []
    run_cols: list[float] = []
    run_estimated = False

    def flush() -> None:
        nonlocal run, run_cols, run_estimated
        if len(run) >= 2 and all(len(r) >= 2 for r in run):
            tables.append(run)
        run, run_cols, run_estimated = [], [], False

    for group in lines:
        cells, estimated = _cells(group)
        if len(cells) < 2:
            flush()
            continue
        starts = [c[0] for c in cells]
        if run and (
                (_aligned(run_cols, starts) and not estimated)
                or (estimated and run_estimated
                    and len(starts) == len(run_cols)
                    and abs(starts[0] - run_cols[0]) <= 12.0)):
            run.append([c[1] for c in cells])
            run_cols = starts
            run_estimated = run_estimated and estimated
        else:
            flush()
            run = [[c[1] for c in cells]]
            run_cols = starts
            run_estimated = estimated
    flush()
    return tables


# --------------------------------------------------------------------------- #
# images                                                                       #
# --------------------------------------------------------------------------- #

def _png(w: int, h: int, gray: bool, data: bytes) -> bytes:
    """Wrap raw 8-bit scanlines as a PNG (filter byte 0 per row)."""
    channels = 1 if gray else 3
    stride = w * channels
    raw = bytearray()
    for row in range(h):
        raw.append(0)
        raw += data[row * stride:(row + 1) * stride]

    def chunk(tag: bytes, body: bytes) -> bytes:
        return (struct.pack(">I", len(body)) + tag + body +
                struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 1 if gray else 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) +
            chunk(b"IEND", b""))


def extract_images(objects: _Objects, out_dir: Path, stem: str) -> list[Path]:
    """Every decodable embedded image -> a file in out_dir.

    JPEG streams are copied byte-for-byte; flate RGB/Gray 8-bit streams
    are re-wrapped as PNG. CMYK / indexed / JBIG2 images are skipped —
    the caller reports them as not extracted, never as garbage.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    idx = 0
    for (_num, _gen), (value, stream) in sorted(objects.map.items()):
        if not isinstance(value, dict) or value.get(b"/Subtype") != b"Image":
            continue
        if not stream:
            continue
        filt = objects.resolve(value.get(b"/Filter"))
        names = [f.decode("latin-1", "replace") for f in
                 (filt if isinstance(filt, list) else ([filt] if filt else []))
                 if isinstance(f, bytes)]
        w = objects.resolve(value.get(b"/Width"))
        h = objects.resolve(value.get(b"/Height"))
        bpc = objects.resolve(value.get(b"/BitsPerComponent"))
        cs = objects.resolve(value.get(b"/ColorSpace"))
        cs_name = cs.decode("latin-1", "replace") if isinstance(cs, bytes) else ""
        try:
            if "DCTDecode" in names or "DCT" in names:
                dest = out_dir / f"{stem}-{idx}.jpg"
                dest.write_bytes(stream)
                saved.append(dest)
                idx += 1
            elif (names in ([], ["FlateDecode"], ["Fl"]) and
                  isinstance(w, int) and isinstance(h, int) and bpc == 8 and
                  cs_name in ("DeviceRGB", "DeviceGray") and
                  len(stream) >= w * h * (3 if cs_name == "DeviceRGB" else 1)):
                dest = out_dir / f"{stem}-{idx}.png"
                dest.write_bytes(_png(w, h, cs_name == "/DeviceGray", stream))
                saved.append(dest)
                idx += 1
        except Exception as exc:              # one bad image skips
            log.debug("image %d skipped: %s", idx, exc)
    return saved


# --------------------------------------------------------------------------- #
# page / font plumbing                                                         #
# --------------------------------------------------------------------------- #

def _page_dicts(objects: _Objects) -> list[dict]:
    """Page dicts in reading order: page-tree /Kids order when the tree
    is intact, else object-number order (the file's own order)."""
    pages: list[dict] = [v[0] for v in objects.map.values()
                         if isinstance(v[0], dict) and v[0].get(b"/Type") == b"Page"]
    ordered: list[dict] = []
    seen: set[int] = set()
    for value, _stream in objects.map.values():
        if isinstance(value, dict) and value.get(b"/Type") == b"Pages":
            kids = objects.resolve(value.get(b"/Kids"))
            if not isinstance(kids, list):
                continue
            for kid in kids:
                kid = objects.resolve(kid)
                if isinstance(kid, dict) and kid.get(b"/Type") == b"Page" \
                        and id(kid) not in seen:
                    seen.add(id(kid))
                    ordered.append(kid)
    if len(ordered) == len(pages) and ordered:
        return ordered
    numbered = sorted(
        ((k[0], v[0]) for k, v in objects.map.items()
         if isinstance(v[0], dict) and v[0].get(b"/Type") == b"Page"),
        key=lambda t: t[0])
    return [v[1] for v in numbered]


def _collect_fonts(objects: _Objects, pages: list[dict]) -> dict:
    """Font map keyed by resource name (``/F1``) as pages declare them;
    ``None`` is the latin-1 fallback used before any ``Tf`` lands."""
    fonts: dict = {None: _Font({}, objects)}
    for page in pages:
        res = objects.resolve(page.get(b"/Resources"))
        if not isinstance(res, dict):
            continue
        fdict = objects.resolve(res.get(b"/Font"))
        if not isinstance(fdict, dict):
            continue
        for name, ref in fdict.items():
            if name in fonts:
                continue
            entry = objects.entry(ref) if _is_ref(ref) else None
            if entry is None and isinstance(ref, dict):
                entry = (ref, None)
            if entry and isinstance(entry[0], dict):
                try:
                    fonts[name] = _Font(entry[0], objects)
                except Exception:
                    pass
    return fonts


def _page_content(objects: _Objects, page: dict) -> bytes | None:
    """A page's content streams, inflated and concatenated. The RAW
    /Contents value is an indirect ref (or an array of them) — test for
    refs BEFORE resolving (resolve() hands back the stream DICT, which
    no longer looks like a ref)."""
    raw = page.get(b"/Contents")
    refs: list = [raw] if _is_ref(raw) else (
        [c for c in raw if _is_ref(c)] if isinstance(raw, list) else [])
    data = bytearray()
    for ref in refs:
        entry = objects.entry(ref)
        if entry and entry[1]:
            data += entry[1]
    return bytes(data) if data else None


# --------------------------------------------------------------------------- #
# public API                                                                   #
# --------------------------------------------------------------------------- #

class PDFRead:
    """Everything one read produced: pages of lines, plus notes."""

    def __init__(self, pages: list[list[str]], notes: list[str]) -> None:
        self.pages = pages          # pages[i] = list of line strings
        self.notes = notes

    @property
    def text(self) -> str:
        return "\n\n".join("\n".join(lines) for lines in self.pages)


def read_pdf(path) -> PDFRead:
    """Text mode: per-page lines in reading order. Raises PDFError when
    nothing readable exists (the caller turns that into a placeholder)."""
    raw = Path(path).read_bytes()
    if not raw.startswith(b"%PDF"):
        raise PDFError(f"{path}: not a PDF (missing %PDF header)")
    if b"/Encrypt" in raw[:65536]:
        raise PDFError(f"{path}: encrypted PDFs are not supported")
    objects = _Objects(raw)
    pages = _page_dicts(objects)
    if not pages:
        raise PDFError(f"{path}: no pages found")
    fonts = _collect_fonts(objects, pages)
    notes: list[str] = []
    out: list[list[str]] = []
    for pno, page in enumerate(pages, 1):
        lines_out: list[str] = []
        try:
            stream = _page_content(objects, page)
            if not stream:
                notes.append(f"page {pno}: no text content")
            else:
                pieces = interpret_page(stream, fonts)
                for group in _lines_from_pieces(pieces):
                    text = _line_text(group)
                    if text:
                        lines_out.append(text)
        except Exception as exc:
            notes.append(f"page {pno}: {exc}")
        out.append(lines_out)
    if not any(out):
        raise PDFError(f"{path}: no extractable text (scanned images?)")
    return PDFRead(out, notes)


def pdf_tables(path) -> list[dict]:
    """Tables mode: [{page, rows: [[cell, ...], ...]}, ...]."""
    raw = Path(path).read_bytes()
    if not raw.startswith(b"%PDF"):
        raise PDFError(f"{path}: not a PDF")
    objects = _Objects(raw)
    pages = _page_dicts(objects)
    fonts = _collect_fonts(objects, pages)
    tables: list[dict] = []
    for pno, page in enumerate(pages, 1):
        try:
            stream = _page_content(objects, page)
            if not stream:
                continue
            pieces = interpret_page(stream, fonts)
            lines = _lines_from_pieces(pieces, math_blocks=False)
            for table in _tables_from_lines(lines):
                tables.append({"page": pno, "rows": table})
        except Exception:
            continue
    return tables


def pdf_images(path, out_dir) -> list[Path]:
    """Images mode: every decodable embedded image, written to out_dir."""
    raw = Path(path).read_bytes()
    if not raw.startswith(b"%PDF"):
        raise PDFError(f"{path}: not a PDF")
    return extract_images(_Objects(raw), Path(out_dir), Path(path).stem)
