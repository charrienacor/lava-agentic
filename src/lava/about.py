"""Who made this — read from the package's OWN metadata, never written
here.

``pyproject.toml`` is the single source of truth for the author, and
this module is the one place that reads it out. Two routes, first one
that answers wins:

* **installed** — ``importlib.metadata`` carries ``[project] authors``
  into any installed run (``pip install -e '.[all]'`` included, which is
  exactly what ``run.sh`` does);
* **the checkout** — a bare ``PYTHONPATH=src`` run (tests, a fresh
  clone) has no dist-info, so the source tree's own ``pyproject.toml``
  is parsed instead: ``tomllib`` on 3.11+, a targeted read of the
  ``authors = [...]`` line under ``[project]`` on 3.10.

Nothing found is "" — and every answer built on this omits its line
honestly rather than inventing a name. The deterministic path's meta
answer (``agent._meta_answer``) and the agentic path's system prompt
(``agentic._system_prompt``) both source the author HERE, so the name
exists once, in the packaging, and changes everywhere when it changes
there.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

# src/lava/about.py -> the project root (src/lava -> src -> root)
_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

_NAME_EQ = re.compile(r"\bname\s*=\s*[\"']([^\"']+)[\"']")


@lru_cache(maxsize=1)
def author() -> str:
    """The author's name from the package's own metadata, or "" when no
    metadata names one. The value is cached: it cannot change during a
    run, and the agentic path reads it on every turn's system prompt."""
    for reader in (_from_installed_metadata, _from_pyproject):
        try:
            name = reader()
        except Exception:
            name = ""
        if name:
            return name
    return ""


def _clean(raw: str) -> str:
    """One author's display name: the part before any email address
    (``Author-email`` is ``Name <who@where>``), stripped and whole."""
    return (raw or "").split("<", 1)[0].strip().strip("\"'").strip()


def _from_installed_metadata() -> str:
    """The dist-info route (an installed lava, editable included)."""
    from importlib.metadata import metadata
    md = metadata("lava")
    return _clean(md.get("Author", "") or md.get("Author-email", ""))


def _from_pyproject(path: Path | None = None) -> str:
    """The checkout route: the source tree's own pyproject.toml.
    ``tomllib`` is the honest parser (3.11+); on 3.10 the ``[project]``
    table's ``authors`` line is read directly — the packaging spec's
    own shape for ``authors = [{ name = "..." }, ...]``."""
    text = (path or _PYPROJECT).read_text(encoding="utf-8")
    try:
        import tomllib
    except ImportError:                      # 3.10: no tomllib yet
        return _authors_from_the_line(text)
    try:
        project = tomllib.loads(text).get("project", {})
    except Exception:
        return ""
    for entry in project.get("authors") or []:
        name = entry.get("name") if isinstance(entry, dict) else None
        if name:
            return _clean(name)
    return ""


def _authors_from_the_line(text: str) -> str:
    """``[project]``'s authors line, name entries only — enough for the
    pyproject this ships on a Python without tomllib. Anything that is
    not that shape is "" (honest), never a guess."""
    in_project = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project = stripped == "[project]"
            continue
        if not in_project or "authors" not in stripped or "=" not in stripped:
            continue
        names = _NAME_EQ.findall(stripped)
        if names:
            return _clean(names[0])
    return ""
