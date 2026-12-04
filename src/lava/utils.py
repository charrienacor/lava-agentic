"""Small shared helpers (logging, sentence splitting, ages).

Only what two or more modules need — everything else stays local to its
module. All stdlib, all cheap.
"""

from __future__ import annotations

import logging
import re
import sys
import time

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


# Unicode code-point ranges that make a character "math" — Greek, the
# operator and arrow blocks, letterlike symbols, the mathematical
# alphanumerics. Shared by the PDF reader (is this row an equation?)
# and the answer composer (is this body math, to be typeset?): ONE
# list, so the reader that accepts an equation and the composer that
# renders one can never disagree about what math looks like. The two
# modules once carried identical private copies kept "in sync" by a
# comment — sync enforced by nobody; this is the enforcement.
MATH_RANGES = (
    (0x0370, 0x03FF),       # Greek
    (0x1F00, 0x1FFF),       # Greek extended
    (0x2032, 0x2037),       # primes
    (0x2100, 0x214F),       # letterlike symbols
    (0x2190, 0x21FF),       # arrows
    (0x2200, 0x22FF),       # mathematical operators
    (0x27C0, 0x27EF),       # miscellaneous mathematical symbols-A
    (0x2980, 0x2AFF),       # miscellaneous mathematical symbols-B
    (0x2B00, 0x2BFF),       # miscellaneous symbols and arrows
    (0x1D400, 0x1D7FF),     # mathematical alphanumeric symbols
)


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
    """Sentence-split for TTS and extractive quoting alike.

    The browser's system-voice fallback chunks answers the same way
    (lava.js splitForSystemVoice), and the extractive composer quotes
    by sentence. A period between digits is a version or a decimal,
    not a boundary — "Python 3.13.1 is out." stays one sentence, for
    reading aloud and for extractive quoting alike; a sentence may
    still END in a number ("…denied 47.") — only digit.digit periods
    are kept whole.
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


# --------------------------------------------------------------------------- #
# ages — the recency discipline's arithmetic, in ONE place                   #
# --------------------------------------------------------------------------- #

def age_seconds(ts: float | None) -> float:
    """How many seconds old a timestamp is, per the HOST clock — the
    one "now" that is true for the machine the person is talking
    to. Clamped at zero: a future stamp (server skew, a mis-parsed
    date) reads as just-now, never as a negative age — the stated
    date still ships beside it, so the reader sees what the page
    claimed either way."""
    if ts is None:
        return 0.0
    return max(0.0, time.time() - float(ts))


def age_words(ts: float | None) -> str:
    """A timestamp's age in words — "26 hours old", "3 days old",
    "5 months old", "2 years old" — computed, never judged.

    The recency discipline's rule 5 as a function: an age is clock
    arithmetic against a parsed date, not something a model infers
    from a year string (training-era "now" is months wrong by
    construction). Hours under two days (the unit a same-day fetch
    cares about), days under three months, months under two years,
    years beyond — coarse buckets on purpose: the number is a
    judgement aid, the DATES stay the evidence. None (or a zero)
    is "" — no date parsed, so no age pretended."""
    if not ts:
        return ""
    seconds = age_seconds(ts)
    hours = seconds / 3600
    if hours < 48:
        return _plural(max(1, round(hours)), "hour") + " old"
    days = hours / 24
    if days < 90:
        return _plural(max(1, round(days)), "day") + " old"
    months = days / 30
    if months < 24:
        return _plural(max(1, round(months)), "month") + " old"
    return _plural(max(1, round(days / 365)), "year") + " old"


def _plural(n: int, unit: str) -> str:
    return f"{n} {unit}" if n == 1 else f"{n} {unit}s"

