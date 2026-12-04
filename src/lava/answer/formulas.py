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

from lava.utils import MATH_RANGES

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

# The math character ranges are the ONE shared list, lava.utils
# MATH_RANGES — the same list the PDF reader recognizes equations by.
# Importing it from lava.utils keeps this formatter exactly as cheap
# and reader-independent as it was (utils is stdlib-only, no reader
# machinery pulled in), while the duplicate the two files once
# carried — "kept in sync" by a comment, enforced by nobody — is gone:
# the reader and the composer can no longer drift on what math is.
_MATH_CHAR_RE = re.compile(
    "[" +
    "".join(f"\\U{lo:08X}-\\U{hi:08X}" for lo, hi in MATH_RANGES) +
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


# --------------------------------------------------------------------------- #
# bare LaTeX: delimiter-less commands the model wrote straight into prose      #
# --------------------------------------------------------------------------- #

# ``format_answer``'s dollar pass only rewrites DELIMITED math ($...$,
# $$...$$, \(...\), \[...\]). A model also writes formulas with NO
# delimiters at all — "the fraction \frac{a}{b} of the total" — and
# those reached the screen as raw LaTeX (the browser's hint regex never
# even fires: no \[, \( or $$ anywhere). This pass finds such islands
# and wraps them in \( ... \) (or \[ ... \] when the formula is the
# whole line, which _promote_display_lines would then keep display).

# Doubled backslashes are escape confusion ("\\frac"), not LaTeX: a
# known command (or a math delimiter) preceded by two backslashes
# collapses to one. Whitelisted, so a doubled-backslash Windows path
# (C:\\Users) is not mangled — and paths are usually in code anyway.
_LATEX_COMMANDS = frozenset("""
    frac dfrac tfrac cfrac sqrt binom sum prod int oint lim log ln exp
    sin cos tan begin end text mathrm mathbf mathit mathbb textbf
    boldsymbol vec hat bar overline underline overbrace underbrace
    overset underset substack stackrel over atop left right middle
    alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta
    iota kappa lambda mu nu xi pi rho sigma tau upsilon phi varphi chi
    psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi
    Omega infty times cdot div pm mp leq geq neq approx equiv sim
    propto in notin subset supset subseteq supseteq cup cap forall
    exists partial nabla angle perp parallel surd ldots cdots to
    rightarrow leftarrow Rightarrow Leftarrow Leftrightarrow mapsto
    circ quad qquad cases matrix pmatrix bmatrix vmatrix Bmatrix Vmatrix
    aligned alignedx displaystyle limits
""".split())

_DOUBLED_RE = re.compile(r"\\\\([A-Za-z]+|[()\[\]])")


def _normalize_doubled(text: str) -> str:
    """\\frac -> \\frac, \\( -> \\( — but only before a KNOWN LaTeX
    command or a math delimiter, and only in this pass's UNPROTECTED
    text (code, URLs and already-delimited math are opaque)."""
    return _DOUBLED_RE.sub(
        lambda m: "\\" + m.group(1)
        if (m.group(1).isalpha() and m.group(1) in _LATEX_COMMANDS)
        or not m.group(1).isalpha()
        else m.group(0),
        text)


# A trigger is a command WITH a brace argument — \frac{, \sqrt{,
# \begin{ — the structured LaTeX prose never contains. (\pi r^2 alone
# is NOT a trigger: it only joins an island a trigger started, so a
# stray "\pi" in prose stays prose.)
_ARG_TRIGGER_RE = re.compile(r"\\([A-Za-z]+)\{")
_CMD_AT_RE = re.compile(r"\\[A-Za-z]+")
# glue OUTSIDE an environment: no | < > — they are table pipes and
# blockquote markers in prose, and one trigger in a markdown table row
# would otherwise mathify the whole row
_GLUE = set("+-*/=^_()[]!0123456789")
_GLUE_ENV = _GLUE | set("&|<>")               # inside \begin{math env}
_MAX_ISLAND = 400

# A second trigger class: no-arg SYMBOLS and FUNCTIONS (\\pi, \\times,
# \\log, \\sum …) start an island too — "A = \\pi r^2" carries no brace
# at all, and the island's glue expansion picks up the rest. left/right
# are joinable-but-not-triggers (a lone \\left is a KaTeX error), and
# begin/end only trigger for MATH environments — a LaTeX list
# (\\begin{itemize}) would render as a red KaTeX error, worse than the
# raw text it is.
_NOARG_TRIGGERS = frozenset("""
    alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta
    iota kappa lambda mu nu xi pi rho sigma tau upsilon phi varphi chi
    psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi
    Omega infty times cdot div pm mp leq geq neq approx equiv sim
    propto in notin subset supset subseteq supseteq cup cap forall
    exists partial nabla angle perp parallel surd ldots cdots to
    rightarrow leftarrow Rightarrow Leftarrow Leftrightarrow mapsto
    circ log ln sin cos tan exp lim min max sup inf det gcd sum prod
    int oint
""".split())
_MATH_ENVS = frozenset("""
    cases matrix pmatrix bmatrix vmatrix Bmatrix Vmatrix aligned align
    gather split array
""".split())
_NOARG_TRIGGER_RE = re.compile(r"\\([A-Za-z]+)(?![A-Za-z{])")


def _is_trigger(cmd: str, line: str, at: int) -> bool:
    """Which commands may START an island. A brace-argument command
    always may (\\frac{ — structured LaTeX); a no-arg symbol may
    (\\pi); begin/end only for math environments."""
    if _ARG_TRIGGER_RE.match(line, at):
        if cmd in ("begin", "end"):
            m = re.match(r"\\(?:begin|end)\{([A-Za-z]+)\}", line[at:])
            return bool(m and m.group(1) in _MATH_ENVS)
        return True
    return cmd in _NOARG_TRIGGERS


def _balanced_right(line: str, i: int) -> int | None:
    """Index just past the `}` matching the `{` at ``i`` (None: never
    closes on this line — the island stops at the trigger, unwrapped)."""
    depth = 0
    n = len(line)
    while i < n:
        c = line[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def _balanced_left(line: str, i: int) -> int | None:
    """Index of the `{` matching the `}` at ``i`` (i at the `}`)."""
    depth = 0
    while i >= 0:
        c = line[i]
        if c == "}":
            depth += 1
        elif c == "{":
            depth -= 1
            if depth == 0:
                return i
        i -= 1
    return None


def _expand_left(line: str, start: int) -> int:
    """Island start: walk backward over math glue — operators, digits,
    balanced groups, single-letter variables, backslash commands — and
    stop at prose (a 2+ letter word with no backslash). A space is
    crossed only when the token before it is still math."""
    i = start
    while i > 0:
        c = line[i - 1]
        if c in _GLUE or c == "}":
            if c == "}":
                j = _balanced_left(line, i - 1)
                if j is None:
                    break
                i = j
                continue
            i -= 1
            continue
        if c.isspace():
            j = i - 1
            while j > 0 and line[j - 1].isspace():
                j -= 1
            if j == 0:
                break
            p = line[j - 1]
            if p in _GLUE or p in ")}":
                i = j
                continue
            if p.isalpha():
                k = j
                while k > 0 and line[k - 1].isalpha():
                    k -= 1
                if j - k == 1:
                    i = k
                    continue
                if k > 0 and line[k - 1] == "\\":
                    i = k - 1
                    continue
            break
        if c.isalpha():
            k = i
            while k > 0 and line[k - 1].isalpha():
                k -= 1
            if k > 0 and line[k - 1] == "\\":
                i = k - 1
                continue
            if i - k == 1:
                i = k
                continue
            break
        break
    return i


def _expand_right(line: str, pos: int) -> int:
    """Island end: from the trigger's backslash, consume commands with
    their balanced groups, operators, digits — and stop at prose. A
    space is crossed only when math resumes after it; sentence
    punctuation (. , ; :) never joins, so "... \\frac{a}{b}." keeps its
    period outside the formula. Inside a math environment (a consumed
    \\begin{cases}…), & and \\\\ are structure, not prose — the island
    runs to the matching \\end."""
    n = len(line)
    i = pos
    env = None                                   # \begin{X} consumed: X
    while i < n:
        g = _GLUE_ENV if env else _GLUE
        c = line[i]
        if c == "\\":
            if env and line[i:i + 2] == "\\\\":
                i += 2                           # a row separator
                continue
            m = _CMD_AT_RE.match(line, i)
            if not m:
                break
            i = m.end()
            if i < n and line[i] == "{":
                j = _balanced_right(line, i)
                if j is None:
                    break
                name = line[i + 1:j - 1]
                if env is None and m.group(0) == "\\begin" and \
                        name in _MATH_ENVS:
                    env = name
                elif env is not None and m.group(0) == f"\\end{{{env}}}":
                    env = None
                i = j
            continue
        if c == "{":
            j = _balanced_right(line, i)
            if j is None:
                break
            i = j
            continue
        if c in g:
            i += 1
            continue
        if c.isalpha():
            # a bare variable letter ("\\pi r^2"): ONE letter joins,
            # a prose word does not
            k = i
            while k < n and line[k].isalpha():
                k += 1
            if k - i == 1 or (k < n and line[k] in "^_"):
                i = k
                continue
            break
        if c.isspace():
            j = i
            while j < n and line[j].isspace():
                j += 1
            nxt_ok = line[j] in g or line[j] in "{}\\" if j < n else False
            if nxt_ok:
                i = j
                continue
            if j < n and line[j].isalpha():
                # a SINGLE-letter variable after the glue ("\\pi r^2",
                # "\\sum … x_i") is still math; a prose word is not
                k = j
                while k < n and line[k].isalpha():
                    k += 1
                if k - j == 1 or (k < n and line[k] in "^_"):
                    i = j
                    continue
            break
        break
    return i


_BARE_PROTECT_RE = re.compile(
    r"(?P<fence>```.*?```|~~~.*?~~~)"
    r"|(?P<code>`[^`\n]*`)"
    r"|(?P<url>(?:https?://|www\.)\S+)"
    r"|(?P<math>\\\(.+?\\\)|\\\[.+?\\\])",
    re.S)


def _wrap_bare_line(line: str) -> str:
    """One line's bare-LaTeX islands, wrapped. Islands are line-local
    (a formula never spans lines here; display blocks are $$'s job)."""
    out: list[str] = []
    pos = 0
    covered = 0                                  # end of the last island
    for m in _CMD_AT_RE.finditer(line):
        start = m.start()
        if start < covered:
            continue                             # inside a found island
        if not _is_trigger(m.group(0)[1:], line, start):
            continue
        left = _expand_left(line, start)
        right = _expand_right(line, start)
        while right > left and line[right - 1].isspace():
            right -= 1                           # no stray space in \(\)
        if right - left > _MAX_ISLAND or right <= left:
            continue
        island = line[left:right]
        first = _CMD_AT_RE.search(island)
        if first is None or \
                not _is_trigger(first.group(0)[1:], island, first.start()):
            continue                             # expansion lost the hint
        covered = right
        out.append(line[pos:left])
        display = line[:left].strip() == "" and line[right:].strip() == ""
        if display:
            out.append(r"\[" + island + r"\]")
        else:
            out.append(r"\(" + island + r"\)")
        pos = right
    if pos == 0:
        return line
    out.append(line[pos:])
    return "".join(out)


def _wrap_bare_latech(text: str) -> str:
    """Find delimiter-less LaTeX islands in the answer's prose and wrap
    them for KaTeX. Code fences, inline code, URLs and already-delimited
    math are opaque; the trigger is an argument-taking command (\\frac{,
    \\sqrt{, \\begin{ — the \\frac{}{} class), and the island grows
    only over math glue, never prose."""
    if "\\" not in text:
        return text
    out: list[str] = []
    last = 0
    for match in _BARE_PROTECT_RE.finditer(text):
        out.append(_wrap_chunk(text[last:match.start()]))
        out.append(match.group(0))
        last = match.end()
    out.append(_wrap_chunk(text[last:]))
    return "".join(out)


def _wrap_chunk(chunk: str) -> str:
    if "\\" not in chunk:
        return chunk
    chunk = _normalize_doubled(chunk)
    return "\n".join(_wrap_bare_line(line) for line in chunk.split("\n"))


def _format_text(text: str) -> str:
    if not text:
        return text
    text = _MATH_RE.sub(_math_repl, text)
    text = _wrap_bare_latech(text)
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
