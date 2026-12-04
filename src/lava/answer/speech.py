"""Spoken answers: the text a voice should SAY, not the markup it draws.

Spoken text has two masters. The eye reads the rendered bubble —
emphasis, code, links and KaTeX. The ear cannot read any of that: a
system voice says "asterisk asterisk bold asterisk asterisk", and a
raw LaTeX formula becomes a stream of backslashes and braces.

The chat's formatting rules are DATA (``config/markup.yaml``, the same
file ``/markup.json`` serves to the browser's generic engine). This
module applies those rules *backwards*: where the page wraps the first
capturing group in a tag, speech keeps that group and drops the
delimiters. Add a rule to markup.yaml and both the bubble and the voice
learn it — no delimiter list lives here.

Math is the one thing the rules do not cover: the browser typesets the
``\\(...\\)`` / ``\\[...\\]`` segments ``format_answer`` produces, and
``math_to_speech`` turns the same segments into words. It is a small,
generic LaTeX reader — fractions, roots, scripts, operators, Greek,
functions and accents — never a table of particular equations.

Everything here is standard-library only and never raises: a broken
markup.yaml or an odd formula must not silence an answer.
"""

from __future__ import annotations

import re

from lava.config import load_markup
from lava.answer.formulas import _is_math_body

# --------------------------------------------------------------------------- #
# markup.yaml rules -> plain text                                             #
# --------------------------------------------------------------------------- #

# The engine matches every rule in ONE alternation pass and keeps the
# first capture group that participated — mirroring that here means a
# rule's inserted text can never be re-matched by a later rule, exactly
# like the page (bold content that itself looks italic stays whole).
_RULE_CACHE: dict[tuple[str, ...], tuple[re.Pattern, list[tuple[int, int]]] | None] = {}


def _compile_rules(
        rules: list[dict],
) -> tuple[re.Pattern, list[tuple[int, int]]] | None:
    key = tuple(str(r.get("pattern", "")) for r in rules)
    if key in _RULE_CACHE:
        return _RULE_CACHE[key]
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    group = 0
    try:
        for rule in rules:
            pattern = str(rule.get("pattern") or "")
            if not pattern:
                continue
            compiled = re.compile(pattern)
            parts.append("(" + pattern + ")")
            # outer group is the rule's branch; its inner captures follow
            spans.append((group + 1, group + 1 + compiled.groups))
            group += 1 + compiled.groups
        built = re.compile("|".join(parts), re.MULTILINE) if parts else None
    except re.error:
        built = None
    result = (built, spans) if built is not None and spans else None
    _RULE_CACHE[key] = result
    return result


def strip_markup(text: str, rules: list[dict] | None = None) -> str:
    """Drop the delimiters of every formatting rule, keep their content.

    This is the inverse of the browser's renderer: the same one-pass
    alternation, the same "first participating capture is the content"
    contract. No rule set means the identity function — the same honest
    degradation as a missing markup.yaml in the page.
    """
    source = str(text or "")
    if rules is None:
        try:
            rules = load_markup().get("rules") or []
        except Exception:
            rules = []
    built = _compile_rules(rules)
    if built is None:
        return source
    pattern, spans = built

    def repl(match: re.Match) -> str:
        for lo, hi in spans:
            if match.group(lo) is None:
                continue
            for g in range(lo + 1, hi + 1):
                if match.group(g) is not None:
                    return match.group(g)
        return match.group(0)

    try:
        return pattern.sub(repl, source)
    except re.error:
        return source


# --------------------------------------------------------------------------- #
# LaTeX -> words                                                              #
# --------------------------------------------------------------------------- #

_GREEK = {
    "alpha": "alpha", "beta": "beta", "gamma": "gamma", "delta": "delta",
    "epsilon": "epsilon", "varepsilon": "epsilon", "zeta": "zeta",
    "eta": "eta", "theta": "theta", "vartheta": "theta", "iota": "iota",
    "kappa": "kappa", "lambda": "lambda", "mu": "mu", "nu": "nu",
    "xi": "xi", "pi": "pi", "varpi": "pi", "rho": "rho", "sigma": "sigma",
    "tau": "tau", "upsilon": "upsilon", "phi": "phi", "varphi": "phi",
    "chi": "chi", "psi": "psi", "omega": "omega",
    "Gamma": "Gamma", "Delta": "Delta", "Theta": "Theta", "Lambda": "Lambda",
    "Xi": "Xi", "Pi": "Pi", "Sigma": "Sigma", "Upsilon": "Upsilon",
    "Phi": "Phi", "Psi": "Psi", "Omega": "Omega",
}

_COMMANDS = {
    # functions
    "sin": "sine", "cos": "cosine", "tan": "tangent", "cot": "cotangent",
    "sec": "secant", "csc": "cosecant", "arcsin": "arc sine",
    "arccos": "arc cosine", "arctan": "arc tangent", "log": "log",
    "ln": "natural log", "exp": "exponential", "lim": "limit",
    "max": "maximum", "min": "minimum", "det": "determinant",
    "gcd": "G C D", "mod": "modulo", "bmod": "modulo",
    # relations and operators
    "times": "times", "cdot": "times", "div": "divided by",
    "pm": "plus or minus", "mp": "minus or plus",
    "leq": "less than or equal to", "le": "less than or equal to",
    "geq": "greater than or equal to", "ge": "greater than or equal to",
    "neq": "not equal to", "ne": "not equal to",
    "approx": "approximately", "sim": "similar to", "simeq": "approximately",
    "equiv": "equivalent to", "propto": "proportional to",
    "infty": "infinity", "partial": "partial", "nabla": "nabla",
    "to": "approaches", "rightarrow": "approaches",
    "leftarrow": "left arrow", "leftrightarrow": "left and right arrow",
    "Rightarrow": "implies", "Leftarrow": "is implied by",
    "Leftrightarrow": "if and only if", "mapsto": "maps to",
    "in": "in", "notin": "not in", "ni": "contains",
    "subset": "subset of", "subseteq": "subset of or equal to",
    "supset": "superset of", "supseteq": "superset of or equal to",
    "cup": "union", "cap": "intersection", "emptyset": "empty set",
    "varnothing": "empty set", "forall": "for all", "exists": "there exists",
    "angle": "angle", "perp": "perpendicular to",
    "parallel": "parallel to", "degree": "degrees", "circ": "degrees",
    "ldots": "ellipsis", "cdots": "ellipsis", "dots": "ellipsis",
    "vdots": "ellipsis", "ddots": "ellipsis",
    # spacing / sizing: silent
    "quad": " ", "qquad": " ", "left": "", "right": "",
    "big": "", "Big": "", "bigg": "", "Bigg": "",
    "bigl": "", "bigr": "", "Bigl": "", "Bigr": "",
    "textstyle": "", "displaystyle": "", "scriptstyle": "",
    "limits": "", "nolimits": "",
}

_UNICODE = {
    "≤": " less than or equal to ", "≥": " greater than or equal to ",
    "≈": " approximately ", "≠": " not equal to ", "±": " plus or minus ",
    "∓": " minus or plus ", "×": " times ", "·": " times ",
    "⋅": " times ", "÷": " divided by ", "−": " minus ",
    "∞": " infinity ", "√": " square root of ", "∂": " partial ",
    "∇": " nabla ", "∑": " sum of ", "∏": " product of ",
    "∫": " integral of ", "∮": " contour integral of ",
    "∈": " in ", "∉": " not in ", "⊆": " subset of ",
    "⊂": " subset of ", "⊇": " superset of ", "⊃": " superset of ",
    "∩": " intersection ", "∪": " union ", "∅": " empty set ",
    "→": " approaches ", "←": " left arrow ", "↔": " left and right arrow ",
    "⇒": " implies ", "⇐": " is implied by ", "⇔": " if and only if ",
    "π": " pi ", "µ": " micro ",
}

_OPERATORS = {
    "=": " equals ", "<": " less than ", ">": " greater than ",
    "+": " plus ", "-": " minus ", "*": " times ", "/": " divided by ",
    "%": " percent ", "!": " factorial ", "&": ", ",
}

# ``\frac{a}{b}`` and friends take braced arguments; a tiny balanced
# reader handles one level of nesting without a full parser.
def _group(text: str, start: int) -> tuple[str | None, int]:
    """Content of the brace group starting at ``start`` (which is '{')."""
    if start >= len(text) or text[start] != "{":
        return None, start
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    return None, len(text)


def _replace_braced(text: str, names: tuple[str, ...], fn) -> str:
    """Replace ``\\name{arg}`` using ``fn(name, arg)``, balancing braces."""
    command = re.compile(r"\\(?:" + "|".join(names) + r")\s*\{")
    out: list[str] = []
    pos = 0
    while True:
        match = command.search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        out.append(text[pos:match.start()])
        content, end = _group(text, match.end() - 1)
        if content is None:
            out.append(text[match.start():match.end()])
            pos = match.end()
            continue
        out.append(fn(match.group(0)[1:].split("{", 1)[0].strip(), content))
        pos = end
    return "".join(out)


def _replace_frac(text: str) -> str:
    """``\\frac{num}{den}`` -> "num over den" (nested braces handled)."""
    out: list[str] = []
    pos = 0
    while True:
        at = text.find(r"\frac", pos)
        if at < 0:
            out.append(text[pos:])
            break
        out.append(text[pos:at])
        i = at + len(r"\frac")
        while i < len(text) and text[i].isspace():
            i += 1
        num, after = _group(text, i)
        if num is None:
            out.append(r"\frac")
            pos = i
            continue
        while after < len(text) and text[after].isspace():
            after += 1
        den, end = _group(text, after)
        if den is None:
            out.append(num)
            pos = after
            continue
        out.append(f"{num} over {den}")
        pos = end
    return "".join(out)


def _replace_sqrt(text: str) -> str:
    """``\\sqrt{x}`` -> "square root of x" (optional ``[n]`` index)."""
    out: list[str] = []
    pos = 0
    while True:
        at = text.find(r"\sqrt", pos)
        if at < 0:
            out.append(text[pos:])
            break
        out.append(text[pos:at])
        i = at + len(r"\sqrt")
        while i < len(text) and text[i].isspace():
            i += 1
        index = ""
        if i < len(text) and text[i] == "[":
            end = text.find("]", i + 1)
            if end > i:
                index = text[i + 1:end].strip()
                i = end + 1
        while i < len(text) and text[i].isspace():
            i += 1
        if i < len(text) and text[i] == "{":
            body, end = _group(text, i)
        else:
            body, end = None, i
            if i < len(text) and text[i].isalnum():
                body, end = text[i], i + 1
        if body is None:
            out.append("square root of ")
            pos = end
            continue
        if index:
            out.append(f"{index}th root of {body}")
        else:
            out.append(f"square root of {body}")
        pos = end
    return "".join(out)


def _replace_accents(text: str) -> str:
    accents = {
        "bar": "{0} bar", "overline": "{0} bar", "hat": "{0} hat",
        "widehat": "{0} hat", "tilde": "{0} tilde",
        "widetilde": "{0} tilde", "vec": "vector {0}",
        "dot": "{0} dot", "ddot": "{0} double dot",
    }
    text = _replace_braced(text, tuple(accents), lambda name, arg:
                           accents[name].format(arg))
    # the unbraced spelling is just as common: \bar y, \vec v
    text = re.sub(r"\\(bar|overline|hat|widehat|tilde|widetilde|vec|dot|ddot)"
                  r"\s+([A-Za-z0-9])",
                  lambda m: accents[m.group(1)].format(m.group(2)), text)
    return text


def _replace_wrappers(text: str) -> str:
    names = ("text", "textrm", "textnormal", "mbox", "mathrm", "mathbf",
             "mathit", "mathsf", "mathtt", "mathbb", "mathcal",
             "operatorname")
    return _replace_braced(text, names, lambda _name, arg: arg)


_BIG_OPS = {
    "sum": "sum", "prod": "product", "int": "integral",
    "oint": "contour integral",
}


def _replace_big_ops(text: str) -> str:
    """``\\sum_{i=1}^{n} x`` -> "the sum from i equals 1 to n of x"."""
    command = re.compile(r"\\(sum|prod|int|oint)(?![A-Za-z])")
    out: list[str] = []
    pos = 0
    while True:
        match = command.search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        out.append(text[pos:match.start()])
        name = _BIG_OPS[match.group(1)]
        i = match.end()
        sub = sup = ""
        while True:
            while i < len(text) and text[i].isspace():
                i += 1
            if i < len(text) and text[i] == "_" and not sub:
                i += 1
                while i < len(text) and text[i].isspace():
                    i += 1
                sub, i = _group(text, i) if i < len(text) and text[i] == "{" \
                    else ((text[i], i + 1) if i < len(text) else ("", i))
                continue
            if i < len(text) and text[i] == "^" and not sup:
                i += 1
                while i < len(text) and text[i].isspace():
                    i += 1
                sup, i = _group(text, i) if i < len(text) and text[i] == "{" \
                    else ((text[i], i + 1) if i < len(text) else ("", i))
                continue
            break
        pieces = [f"the {name}"]
        if sub and sup:
            pieces.append(f"from {sub} to {sup}")
        elif sub:
            pieces.append(f"over {sub}")
        elif sup:
            pieces.append(f"up to {sup}")
        pieces.append("of")
        out.append(" ".join(pieces) + " ")
        pos = i
    return "".join(out)


def _power(body: str) -> str:
    body = body.strip()
    if body in ("2", "²"):
        return " squared"
    if body in ("3", "³"):
        return " cubed"
    if body in ("", " "):
        return ""
    if body == r"\circ" or body == "circ":
        return " degrees"
    return f" to the power of {body}"


def math_to_speech(expr: str) -> str:
    """One LaTeX expression -> words a TTS voice can say.

    Generic, not a table of known equations: fractions, roots, big
    operators with limits, scripts, accents, Greek letters, functions
    and operators each have a word. Unknown commands disappear instead
    of being spelled as backslashes.
    """
    text = str(expr or "")
    if not text.strip():
        return ""
    # environments: matrix rows/cols become pauses
    text = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}", " ", text)
    text = text.replace(r"\\", ". ").replace("&", ", ")
    # structures with arguments, innermost first
    for _ in range(4):
        before = text
        text = _replace_frac(text)
        text = _replace_sqrt(text)
        text = _replace_wrappers(text)
        text = _replace_accents(text)
        if text == before:
            break
    text = _replace_big_ops(text)
    # scripts (the wrappers above removed the structural braces)
    text = re.sub(r"\^\s*\{([^{}]*)\}", lambda m: _power(m.group(1)), text)
    text = re.sub(r"\^\s*([A-Za-z0-9+\-])",
                  lambda m: _power(m.group(1)), text)
    text = re.sub(r"_\s*\{([^{}]*)\}", lambda m: " sub " + m.group(1), text)
    text = re.sub(r"_\s*([A-Za-z0-9+\-])",
                  lambda m: " sub " + m.group(1), text)
    # named things
    text = re.sub(r"\\([A-Za-z]+)",
                  lambda m: _GREEK.get(m.group(1))
                  or _COMMANDS.get(m.group(1), " "), text)
    text = re.sub(r"\\[,;:!]", " ", text)
    text = text.replace("{", "").replace("}", "")
    # symbols and operators
    for ch, word in _UNICODE.items():
        text = text.replace(ch, word)
    # protect decimal points while operator spacing runs
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)   # 1,000 -> 1000
    for ch, word in _OPERATORS.items():
        text = text.replace(ch, word)
    text = text.replace("|", " ").replace("'", " prime ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\bof\s+of\b", "of", text)
    return text.strip()


# --------------------------------------------------------------------------- #
# the whole answer                                                            #
# --------------------------------------------------------------------------- #

_CITATION_RE = re.compile(r"\s*\[\d{1,2}\]")
_FENCE_RE = re.compile(
    r"```[^\n`]*\n?(.*?)\n?```|~~~[^\n~]*\n?(.*?)\n?~~~", re.S)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+?)`")
_MATH_RE = re.compile(
    r"\$\$(?P<display>.+?)\$\$"
    r"|\\\[(?P<bracket>.+?)\\\]"
    r"|\\\((?P<paren>.+?)\\\)"
    r"|(?<!\$)\$(?!\$)(?P<dollar>[^$\n]+?)(?<!\$)\$(?!\$)", re.S)

_HEADING_RE = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+")
_QUOTE_RE = re.compile(r"(?m)^[ \t]{0,3}>[ \t]?")
_BULLET_RE = re.compile(r"(?m)^[ \t]{0,3}[-*+•][ \t]+")
_NUMBER_RE = re.compile(r"(?m)^[ \t]{0,3}\d{1,3}[.)][ \t]+")
_HR_RE = re.compile(r"(?m)^[ \t]{0,3}(?:[-*_][ \t]*){3,}$")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_TABLE_RULE_RE = re.compile(
    r"(?m)^[ \t]*\|?(?:[ \t]*:?-{2,}:?[ \t]*\|)+[ \t]*:?-?[ \t]*$")


def _stash(text: str, saved: list[str]) -> str:
    saved.append(text)
    return f"\x00S{len(saved) - 1}\x00"


def _restore(text: str, saved: list[str]) -> str:
    def repl(match: re.Match) -> str:
        i = int(match.group(1))
        return saved[i] if 0 <= i < len(saved) else ""
    return re.sub(r"\x00S(\d+)\x00", repl, text)


def _math_speech(match: re.Match) -> str:
    body = (match.group("display") or match.group("bracket")
            or match.group("paren") or match.group("dollar") or "")
    if match.group("dollar") is not None and not _is_math_body(body):
        return match.group(0)          # "$5 to $10" stays dollars
    return math_to_speech(body)


def speakable_text(text: str, rules: list[dict] | None = None) -> str:
    """An answer as the voice should say it.

    Formatting follows markup.yaml (the dynamic rule set), code and math
    are kept out of the delimiter pass, and the result is one clean
    stream of sentences. Never raises: on any surprise the original text
    is still speakable, just less pretty.
    """
    try:
        source = str(text or "")
        source = _CITATION_RE.sub("", source)

        saved: list[str] = []
        # code first: backticks protect their content from every later
        # pass (a Python sample's ``**kwargs`` is code, not bold)
        def stash_fence(match: re.Match) -> str:
            body = match.group(1) if match.group(1) is not None \
                else match.group(2) or ""
            return _stash(re.sub(r"\s+", " ", body).strip(), saved)

        source = _FENCE_RE.sub(stash_fence, source)
        source = _INLINE_CODE_RE.sub(
            lambda m: _stash(re.sub(r"\s+", " ", m.group(1)).strip(), saved),
            source)
        # math before markup too: a formula may contain paired
        # asterisks or underscores that are operators, not emphasis
        source = _MATH_RE.sub(
            lambda m: _stash(_math_speech(m), saved), source)

        if rules is None:
            try:
                rules = load_markup().get("rules") or []
            except Exception:
                rules = []
        source = strip_markup(source, rules)

        # structural markdown the emphasis rules do not cover: the page
        # shows headings and list text, never the markers
        source = _TABLE_RULE_RE.sub("", source)
        source = _HR_RE.sub(" ", source)
        source = _HEADING_RE.sub("", source)
        source = _QUOTE_RE.sub("", source)
        source = _BULLET_RE.sub("", source)
        source = _NUMBER_RE.sub("", source)
        source = _IMAGE_RE.sub(r"\1", source)
        source = _LINK_RE.sub(r"\1", source)
        source = _HTML_TAG_RE.sub(" ", source)

        source = _restore(source, saved)
        source = re.sub(r"[ \t]+", " ", source)
        source = re.sub(r" *\n *", "\n", source)
        source = re.sub(r"\n{2,}", ". ", source)
        source = re.sub(r"\n", ". ", source)
        source = re.sub(r"([.!?;:,])\s*\.(?:\s|$)", r"\1 ", source)
        source = re.sub(r"\.\s*\.", ".", source)
        source = re.sub(r"\s+([,.;:!?])", r"\1", source)
        source = re.sub(r"[ \t]{2,}", " ", source)
        return source.strip()
    except Exception:
        return re.sub(r"\s*\[\d{1,2}\]", "",
                      str(text or "")).strip()


__all__ = ["speakable_text", "strip_markup", "math_to_speech"]
