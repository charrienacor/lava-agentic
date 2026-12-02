"""Formula formatting for answers: LaTeX for the eye.

A model naturally writes math as ``$...$``. The browser deliberately
does not treat a lone ``$`` as a math delimiter (prices are dollars
too), so an answer full of ``$SST = \\sum ...$`` reaches the screen as
raw LaTeX. ``format_answer`` rewrites math-y dollar pairs to the
unambiguous ``\\(...\\)`` / ``\\[...\\]`` delimiters the browser's
KaTeX auto-render picks up, and canonicalizes Unicode math inside any
math segment to LaTeX commands.

The rules are deliberately conservative:

* code fences, inline code and URLs are left exactly as written;
* ``$5``, ``$1,000`` and ``$5 to $10`` stay dollars (a pair only counts
  when its body carries real math);
* a formula that is alone on its line is promoted to display math.

Everything here is standard-library only.
"""

from __future__ import annotations

import re
import unicodedata

# --------------------------------------------------------------------------- #
# Unicode math -> LaTeX                                                       #
# --------------------------------------------------------------------------- #

# Commands carry a trailing space so an adjacent variable cannot turn
# ``A\\capB`` into one unknown command. The final whitespace pass
# collapses duplicates.
_UNICODE_LATEX = {
    "∩": r"\cap ", "∪": r"\cup ", "∈": r"\in ", "∉": r"\notin ",
    "⊆": r"\subseteq ", "⊂": r"\subset ", "⊇": r"\supseteq ",
    "⊃": r"\supset ", "×": r"\times ", "⋅": r"\cdot ",
    "·": r"\cdot ", "÷": r"\div ", "±": r"\pm ", "∓": r"\mp ",
    "≤": r"\leq ", "≥": r"\geq ", "≠": r"\neq ", "≈": r"\approx ",
    "≅": r"\cong ", "∝": r"\propto ", "≡": r"\equiv ",
    "∼": r"\sim ", "~": r"\sim ", "−": "-", "–": "-",
    "→": r"\to ", "←": r"\leftarrow ", "↔": r"\leftrightarrow ",
    "⇒": r"\Rightarrow ", "⇐": r"\Leftarrow ",
    "⇔": r"\Leftrightarrow ", "↦": r"\mapsto ",
    "∑": r"\sum ", "∏": r"\prod ", "∫": r"\int ", "∮": r"\oint ",
    "∞": r"\infty ", "∅": r"\emptyset ", "∀": r"\forall ",
    "∃": r"\exists ", "∂": r"\partial ", "∇": r"\nabla ",
    "√": r"\surd ", "∠": r"\angle ", "⊥": r"\perp ",
    "∥": r"\parallel ", "°": r"^{\circ}", "′": "'", "″": "''",
    "…": r"\ldots ", "⋯": r"\cdots ", "⋮": r"\vdots ",
    "⋱": r"\ddots ",
    # Greek (lower)
    "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ",
    "δ": r"\delta ", "ε": r"\epsilon ", "ζ": r"\zeta ",
    "η": r"\eta ", "θ": r"\theta ", "ι": r"\iota ",
    "κ": r"\kappa ", "λ": r"\lambda ", "μ": r"\mu ",
    "ν": r"\nu ", "ξ": r"\xi ", "π": r"\pi ", "ρ": r"\rho ",
    "σ": r"\sigma ", "τ": r"\tau ", "υ": r"\upsilon ",
    "φ": r"\phi ", "χ": r"\chi ", "ψ": r"\psi ", "ω": r"\omega ",
    # Greek (upper)
    "Γ": r"\Gamma ", "Δ": r"\Delta ", "Θ": r"\Theta ",
    "Λ": r"\Lambda ", "Ξ": r"\Xi ", "Π": r"\Pi ",
    "Σ": r"\Sigma ", "Υ": r"\Upsilon ", "Φ": r"\Phi ",
    "Ψ": r"\Psi ", "Ω": r"\Omega ",
}

_UNICODE_LATEX_RE = re.compile(
    "|".join(re.escape(ch) for ch in
             sorted(_UNICODE_LATEX, key=len, reverse=True)))

_SUPERSCRIPTS = str.maketrans(
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ",
    "0123456789+-=()ni")
_SUBSCRIPTS = str.maketrans(
    "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎",
    "0123456789+-=()")
_SUP_RE = re.compile(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ]+)")
_SUB_RE = re.compile(r"([₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎]+)")

# √(x) and √x are far more common than a bare radical.
_SQRT_PAREN_RE = re.compile(r"√\s*\(([^()]*)\)")
_SQRT_CHAR_RE = re.compile(r"√\s*([A-Za-z0-9])")

# The character ranges the PDF reader already treats as math. Kept in
# sync with lava.tools.pdf._MATH_RANGES (a duplicate, not an import:
# the answer formatter must stay cheap and independent of the reader).
_MATH_RANGES = (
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

_MATH_CHAR_RE = re.compile(
    "[" +
    "".join(f"\\U{lo:08X}-\\U{hi:08X}" for lo, hi in _MATH_RANGES) +
    r"=+\-*/^_<>≤≥≈≠≡∑∏∫∮√∞∂∇∩∪∈∉⊆⊂⊇⊃×⋅÷±∓→←↔⇒⇐⇔↦"
    r"²³¹⁰⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎]")

# What makes a body math rather than prose that mentions a variable.
# Deliberately narrower than _MATH_CHAR_RE.
_STRONG_MATH_RE = re.compile(
    r"[=<>≤≥≈≠≡∑∏∫∮√→←↔⇒⇐⇔↦]")

# A dollar pair is math only when its body looks like math. This is
# what keeps "$1500" / "$3000" and "$5 to $10" as dollars.
_MATH_COMMAND_RE = re.compile(r"\\[A-Za-z]+")
_MATH_OPERATOR_RE = re.compile(
    r"[=+\-*/^_<>≤≥≈≠≡∑∏∫∮√∞∂∇∩∪∈∉⊆⊂⊇⊃×⋅÷±∓→←↔⇒⇐⇔↦]")
_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def _is_math_body(body: str) -> bool:
    """True when a ``$...$`` body is math, not currency or prose."""
    s = body.strip()
    if not s or len(s) > 400:
        return False
    if "://" in s or s.startswith(("/", "~")):
        return False
    # An empty/trailing operator after a number is a price range
    # ("$100-$200"), not subtraction.
    if re.fullmatch(r"[\d,.\s]+[-–]\s*", s):
        return False
    if re.fullmatch(r"[\d,.\s]+", s):
        return False
    if _MATH_COMMAND_RE.search(s):
        return True
    if re.fullmatch(r"[A-Za-z]", s):
        return True
    if _SUP_RE.search(s) or _SUB_RE.search(s):
        return True
    if _MATH_OPERATOR_RE.search(s):
        # "$5 to $10" pairs "5 to " — no operator, but the word-count
        # guard below catches longer prose that happens to contain a
        # dash or slash.
        words = _WORD_RE.findall(s)
        if len(words) >= 4 and not _STRONG_MATH_RE.search(s):
            return False
        return True
    if _MATH_CHAR_RE.search(s):
        return True
    return False


def canonicalize_math(body: str) -> str:
    """Unicode math -> the LaTeX a browser's KaTeX can typeset."""
    s = body.strip()
    if not s:
        return s
    # Scripts first: NFKC would flatten ² to 2 and lose the meaning.
    s = _SUP_RE.sub(
        lambda m: "^{" + m.group(1).translate(_SUPERSCRIPTS) + "}", s)
    s = _SUB_RE.sub(
        lambda m: "_{" + m.group(1).translate(_SUBSCRIPTS) + "}", s)
    # Radicals: √(x) -> \sqrt{x}, √x -> \sqrt{x}. A bare √ becomes
    # \surd in the symbol pass.
    s = _SQRT_PAREN_RE.sub(r"\\sqrt{\1}", s)
    s = _SQRT_CHAR_RE.sub(r"\\sqrt{\1}", s)
    # Mathematical italic letters (𝑆, 𝑦, …) are ordinary ASCII in
    # LaTeX; NFKC is exactly that normalization.
    s = unicodedata.normalize("NFKC", s)
    s = _UNICODE_LATEX_RE.sub(lambda m: _UNICODE_LATEX[m.group(0)], s)
    s = s.replace("−", "-").replace("–", "-")
    # Characters that are comments/alignment/tab in TeX must survive as
    # literal text when they came from prose inside a formula.
    s = re.sub(r"(?<!\\)%", r"\\%", s)
    s = re.sub(r"(?<!\\)&", r"\\&", s)
    s = re.sub(r"(?<!\\)#", r"\\#", s)
    s = re.sub(r"(?<!\\)\$", r"\\$", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


# --------------------------------------------------------------------------- #
# answer text -> display LaTeX                                                #
# --------------------------------------------------------------------------- #

# Code fences / inline code / URLs are opaque: a formula inside a code
# sample is code, and a query string is not math.
_PROTECTED_RE = re.compile(
    r"(?P<fence>```.*?```|~~~.*?~~~)"
    r"|(?P<code>`[^`\n]*`)"
    r"|(?P<url>(?:https?://|www\.)\S+)",
    re.S)

# Display before inline, and \(...\) / \[...\] before the dollar
# forms, so a $$...$$ body is never mistaken for two inline pairs.
_MATH_RE = re.compile(
    r"(?P<display>\$\$(?P<display_body>.+?)\$\$)"
    r"|(?P<inline>(?<!\$)\$(?!\$)(?P<inline_body>[^$\n]+?)(?<!\$)\$(?!\$))"
    r"|(?P<paren>\\\((?P<paren_body>.+?)\\\))"
    r"|(?P<bracket>\\\[(?P<bracket_body>.+?)\\\])",
    re.S)

_INLINE_ONLY_RE = re.compile(r"\\\((.+?)\\\)([.,;:]?)", re.S)


def _math_repl(match: re.Match) -> str:
    if match.group("display") is not None:
        return r"\[" + canonicalize_math(match.group("display_body")) + r"\]"
    if match.group("paren") is not None:
        return r"\(" + canonicalize_math(match.group("paren_body")) + r"\)"
    if match.group("bracket") is not None:
        return r"\[" + canonicalize_math(match.group("bracket_body")) + r"\]"
    body = match.group("inline_body") or ""
    if not _is_math_body(body):
        return match.group(0)
    return r"\(" + canonicalize_math(body) + r"\)"


def _promote_display_lines(text: str) -> str:
    """A line that is nothing but one inline formula becomes display
    math; prose around a formula keeps it inline."""
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        m = _INLINE_ONLY_RE.fullmatch(stripped)
        if m:
            indent = line[:len(line) - len(line.lstrip())]
            out.append(indent + r"\[" + m.group(1) + r"\]" + m.group(2))
        else:
            out.append(line)
    return "\n".join(out)


def _format_text(text: str) -> str:
    if not text:
        return text
    text = _MATH_RE.sub(_math_repl, text)
    return _promote_display_lines(text)


def format_answer(text: str) -> str:
    """Rewrite a finished answer's math for the browser's KaTeX.

    ``$...$`` becomes ``\\(...\\)`` (or ``\\[...\\]`` when the formula
    is the whole line), ``$$...$$`` becomes ``\\[...\\]``, and Unicode
    operators/scripts inside any math segment become LaTeX commands.
    Code fences, inline code, URLs and dollar amounts are untouched.
    """
    if not text:
        return text
    out: list[str] = []
    last = 0
    for match in _PROTECTED_RE.finditer(text):
        out.append(_format_text(text[last:match.start()]))
        out.append(match.group(0))
        last = match.end()
    out.append(_format_text(text[last:]))
    return "".join(out)
