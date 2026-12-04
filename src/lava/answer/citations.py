"""Citation alignment for finished answers.

The agentic loop's citation check has two halves, and they are
symmetric:

* ``agentic._validate_citations`` — a ``[n]`` marker that resolves to
  no source is a hallucinated citation; it is stripped before the
  answer ships;
* ``keep_cited`` (here) — a source no ``[n]`` marker points at is not
  a reference; it is dropped before the answer ships, and the
  survivors are renumbered so the bubble's markers and the references
  row below it stay aligned.

Without the second half an answer that cites ``[1]`` alone can carry a
row of every source the tools merely *saw* (up to three urls per
search, the fetched page, retrieval hits) — sources that were never
referenced by anything. The row below the bubble is a reference list,
not a reading list.

The function is deliberately self-contained (a ``\\s*[n]`` marker that
resolves to nothing is stripped here too, so the deterministic answer
paths in ``lava.agent`` — which do not run the agentic check first —
get the same hygiene from this one call).
"""

from __future__ import annotations

import re

# A citation marker with its leading whitespace captured separately:
# stripping takes the whitespace with it (a dropped marker must not
# leave a double space), rewriting keeps it untouched.
_CITE_MARK_RE = re.compile(r"(\s*)\[(\d{1,2})\]")


def keep_cited(text: str, citations: list[str]) -> tuple[str, list[str], int]:
    """Keep only the citations the answer's [n] markers point at.

    Returns ``(text, citations, dropped)`` where ``dropped`` counts the
    sources nothing cited. Markers are renumbered to the survivors
    (``[3]`` becomes ``[2]`` when source 2 goes), and a marker that
    resolves to nothing is stripped with its leading whitespace. The
    citation order — hence the numbering — is the list's own order,
    never the order markers appear in the text.
    """
    limit = len(citations)
    used = sorted({int(m.group(2)) for m in _CITE_MARK_RE.finditer(text)
                   if 1 <= int(m.group(2)) <= limit})
    renumber = {old: new for new, old in enumerate(used, 1)}
    dropped = limit - len(used)

    def repl(match: re.Match) -> str:
        new = renumber.get(int(match.group(2)))
        if new is None:
            return ""            # resolves to nothing: marker and space go
        return f"{match.group(1)}[{new}]"

    kept = [citations[old - 1] for old in used]
    return _CITE_MARK_RE.sub(repl, text), kept, dropped
