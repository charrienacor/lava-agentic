"""Small shared helpers (logging, sentence splitting, WAV concat).

Only what two or more modules need — everything else stays local to its
module. All stdlib, all cheap.
"""

from __future__ import annotations

import logging
import re
import struct
import sys

# a terminator run, with its trailing closing quotes/brackets: where a
# sentence may cut. A PERIOD BETWEEN DIGITS IS NOT ONE — "3.13.1" and
# "$3.50" are a version and a decimal, never three sentence fragments.
_TERMINATOR_RE = re.compile(r"[.!?…]+[\"')\]]*")

# content words only: question filler never retrieves anything. Shared by
# the question decomposer (lava.decompose) and the extractive composer
# (lava.agent) so a term means the same thing in both.
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have how i in is it its of on "
    "or that the this to was what when where which who why will with you "
    "about into over under does did do can could should would tell me my "
    "our your their there here please many much were".split())


def get_logger(name: str) -> logging.Logger:
    """A logger that works headless: WARN+ to stderr, once configured.

    ``lava serve`` installs the handler once; library use (tests) gets a
    NullHandler so importing lava never spams a host application.
    """
    log = logging.getLogger(name)
    if not logging.getLogger().handlers and not log.handlers:
        log.addHandler(logging.NullHandler())
    return log


def install_logging(verbose: bool = False) -> None:
    """Root logging for the CLI: stderr, one line, no decorations."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def split_sentences(text: str) -> list[str]:
    """Sentence-split for TTS (whole answers must be read aloud).

    The server synthesizes per sentence (see WebServer._synth_all) so a
    Piper hiccup on one sentence never clips the rest; the browser's
    system-voice twin chunks the same way (lava.js splitForSystemVoice).
    A period between digits is a version or a decimal, not a boundary —
    "Python 3.13.1 is out." stays one sentence, for reading aloud and
    for extractive quoting alike; a sentence may still END in a number
    ("…denied 47.") — only digit.digit periods are kept whole.
    """
    text = text or ""
    out: list[str] = []
    start = 0
    for m in _TERMINATOR_RE.finditer(text):
        end = m.end()
        if (text[m.start()] == "." and m.start() > 0
                and text[m.start() - 1].isdigit()
                and end < len(text) and text[end].isdigit()):
            continue                      # 3.13 / 3.50: not a boundary
        sentence = text[start:end].strip()
        if sentence:
            out.append(sentence)
        start = end
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def content_terms(text: str) -> set[str]:
    """The content words of a text, lowercased — question and sentence
    share this vocabulary, so a hit scores by what it actually says."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 2}


def _wav_fmt_fields(wav: bytes) -> tuple[int, int, int, int] | None:
    """(audioFormat, channels, rate, bits) from a PCM WAV's ``fmt ``
    chunk, found by WALKING the chunks — never by fixed offsets. A
    walker survives the layouts real writers emit (a LIST chunk before
    fmt, a 46-byte fmt with extension bits); fixed offsets read
    byteRate as audioFormat and call the file garbage (the bug this
    replaced: every canonical WAV parsed as unusable)."""
    if len(wav) < 12 or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        return None
    off, end = 12, len(wav)
    while off + 8 <= end:
        cid = wav[off:off + 4]
        size = struct.unpack_from("<I", wav, off + 4)[0]
        if cid == b"fmt ":
            if size < 16 or off + 8 + 16 > end:
                return None
            body = off + 8
            audio_fmt, channels = struct.unpack_from("<HH", wav, body)
            rate = struct.unpack_from("<I", wav, body + 4)[0]
            bits = struct.unpack_from("<H", wav, body + 14)[0]
            return audio_fmt, channels, rate, bits
        off += 8 + size + (size & 1)
    return None


def concat_wav(wavs: list[bytes]) -> bytes | None:
    """Concatenate PCM WAV byte strings into one stream.

    All parts must share the Piper voice's format (same rate/channels/
    width — the same synth produced them). Returns None when nothing
    usable arrives; a first part with a bad header wins the same None:
    silence is better than garbage on the speaker.
    """
    if not wavs:
        return None
    head = wavs[0]
    fmt = _wav_fmt_fields(head)
    if fmt is None:
        return None
    audio_fmt, channels, rate, bits = fmt
    if audio_fmt != 1 or channels < 1 or rate < 1 or bits not in (8, 16, 24, 32):
        return None
    width = bits // 8

    def pcm(b: bytes) -> bytes | None:
        if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
            return None
        off, end = 12, len(b)
        while off + 8 <= end:
            cid, size = b[off:off + 4], struct.unpack_from("<I", b, off + 4)[0]
            if cid == b"data":
                return b[off + 8:off + 8 + size]
            off += 8 + size + (size & 1)
        return None

    parts = [p for p in (pcm(w) for w in wavs) if p]
    if not parts:
        return None
    body = b"".join(parts)
    header = bytearray()
    header += b"RIFF"
    header += struct.pack("<I", 36 + len(body))
    header += b"WAVEfmt "
    header += struct.pack("<IHHIIHH", 16, 1, channels, rate,
                          rate * channels * width, channels * width,
                          width * 8)
    header += b"data"
    header += struct.pack("<I", len(body))
    return bytes(header) + body
