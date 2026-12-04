"""The stack's values, resolved from files + environment.

WHAT the stack runs on no longer lives in code. Three files are the
source of truth — edit them, not Python:

    config/settings.yaml     the stack: LLM (models, temperature, api
                             url), search endpoints, the search
                             identity (user agent, language, region)
    config/prompts.yaml      every prompt the app sends an LLM
    config/markup.yaml       the chat UI's rich-text rules — which
                             delimiters render as which emphasis
                             (OPTIONAL: no file, no emphasis)

This module is the resolution, nothing more: read the files, lay the
environment over them (highest first: the real environment, then
.env lines, then settings.yaml), and hand every module one frozen
``Config`` — so the agent and the tools all agree on
what is wired, and ``context_status`` / the hello payload report it
without re-reading anything in six modules.

Keys never live in the files: GEMINI_API_KEY (the LLM planner),
TAVILY_API_KEY (web search) and GITHUB_TOKEN go in ``.env``
— ``. ./.env`` in run.sh's shell, or this module's own reader for
python -m lava; real environment variables always win, and
``LAVA_DOTENV`` points at another file or is ``off``.

``LAVA_CONFIG_DIR`` relocates this whole config/ folder.

Endpoint/binary overrides exist for the tests (LAVA_LLM_API_URL,
LAVA_TAVILY_URL, LAVA_DDG_URL, LAVA_NEWS_URL,
LAVA_LLM_PRIMARY_MODEL, ...) so the whole
stack is exercisable offline against fakes — the same code paths
the real endpoints drive.

Why a config.py at all, if the values live in yaml: something must
read the files, and five modules consume a typed ``Config`` — the
alternative is every module parsing dicts itself. This file holds no
values of its own.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# the app root (src/lava/config.py -> three levels up: the lava/ dir
# that run.sh, .env, config/ and models/ sit next to)
APP_ROOT = Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    """Where settings.yaml and prompts.yaml live (LAVA_CONFIG_DIR)."""
    return Path(os.environ.get("LAVA_CONFIG_DIR") or APP_ROOT / "config")


# ---- yaml reading ------------------------------------------------------------ #

def read_yaml(path: Path) -> dict:
    """One yaml file -> a dict.

    PyYAML when the host has it; otherwise lava's reader for the
    subset the shipped files use (nested maps, scalars, quoted
    strings, block lists of scalars AND of mappings, flow lists of
    scalars, block scalars). The subset is the contract: both readers
    agree on these files — the built-in one names the line that
    leaves it.
    """
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml                        # optional, never required
    except ImportError:
        return _read_yaml_subset(text)
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def _read_yaml_subset(text: str) -> dict:
    """The no-dependency reader for the subset the shipped files use.

    Supports: comments (#), blank lines, nested maps by indentation,
    plain scalars (numbers, true/false, null/~), 'single' and "double"
    quoted strings, block lists of scalars ("- item") and of mappings
    ("- key: value" with the item's keys below the dash), flat flow
    lists of scalars ("[a, b]"), block scalars (| literal and >
    folded, with '-' chomping), trailing comments after plain
    scalars. Rejects flow style beyond flat lists ({...}, nesting)
    with a clear error instead of mis-parsing it.
    """
    lines = text.splitlines()
    value, i = _yaml_block(lines, 0, 0)
    i = _yaml_skip_blank(lines, i)
    if value is None or i != len(lines):
        where = f"line {i + 1}" if i < len(lines) else "end of file"
        raise ValueError(f"yaml: unparsed content at {where}")
    return value


def _yaml_skip_blank(lines: list[str], i: int) -> int:
    while i < len(lines) and (not lines[i].strip()
                             or lines[i].lstrip().startswith("#")):
        i += 1
    return i


def _yaml_indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _yaml_block(lines: list[str], i: int, indent: int):
    """One block at exactly `indent`: a map or a list of scalars."""
    i = _yaml_skip_blank(lines, i)
    if i >= len(lines) or _yaml_indent(lines[i]) < indent:
        return None, i
    content = lines[i].lstrip()
    if content.startswith(("{", "[")):
        raise ValueError(f"yaml: flow style is outside the supported "
                         f"subset (line {i + 1}): {content!r}")
    if content.startswith("- ") or content == "-":
        return _yaml_list(lines, i, indent)
    return _yaml_map(lines, i, indent)


def _yaml_child_indent(lines: list[str], i: int, parent: int) -> int | None:
    """The indent of the next content line, if it is deeper than parent."""
    j = _yaml_skip_blank(lines, i)
    if j < len(lines) and _yaml_indent(lines[j]) > parent:
        return _yaml_indent(lines[j])
    return None


def _yaml_map(lines: list[str], i: int, indent: int):
    mapping: dict = {}
    while True:
        i = _yaml_skip_blank(lines, i)
        if i >= len(lines) or _yaml_indent(lines[i]) != indent:
            break
        content = lines[i].lstrip()
        name, sep, rest = content.partition(":")
        if not sep or not name.strip() or name != name.strip():
            raise ValueError(f"yaml: expected 'key: value' "
                             f"(line {i + 1}): {content!r}")
        rest = rest.strip()
        if rest.startswith("#"):            # the value is only a comment
            rest = ""                       # -> a nested block, or null
        i += 1
        if not rest:                       # a nested block, or null
            child = _yaml_child_indent(lines, i, indent)
            if child is None:
                mapping[name] = None
            else:
                mapping[name], i = _yaml_block(lines, i, child)
        elif rest in ("|", "|-", ">", ">-"):
            mapping[name], i = _yaml_scalar_block(lines, i, indent, rest)
        else:
            mapping[name] = _yaml_scalar_inline(rest, i)
    return mapping, i


def _yaml_pair_shape(item: str) -> bool:
    """"key: value" (or bare "key:") — a mapping item under a dash, not
    a scalar that merely contains a colon: the separator must be a
    colon followed by a space or end-of-item, so "https://x" is a plain
    scalar and "name: codeblock" is a pair. A '#' before the colon
    means the colon is COMMENT text ("gemini-x  # cheap: the everyday
    turns" is a scalar with a comment), not a separator."""
    head, sep, rest = item.partition(":")
    if not sep or not head.strip() or head != head.strip():
        return False
    if "#" in head:
        return False
    return rest == "" or rest[:1] in " \t"


def _yaml_list(lines: list[str], i: int, indent: int):
    items = []
    while True:
        i = _yaml_skip_blank(lines, i)
        if (i >= len(lines) or _yaml_indent(lines[i]) != indent
                or not lines[i].lstrip().startswith("- ")):
            break
        item = lines[i].lstrip()[2:].strip()
        if item.startswith("#"):            # the item is only a comment
            item = ""                       # -> a nested block, or null
        i += 1
        if not item:                        # a nested block under '-'
            child = _yaml_child_indent(lines, i, indent)
            if child is None:
                items.append(None)
            else:
                value, i = _yaml_block(lines, i, child)
                items.append(value)
        elif (item[:1] not in ("'", '"', "[", "|", ">")
              and _yaml_pair_shape(item)):
            # a MAPPING item: "- key: value", the item's other keys on
            # the lines below the dash. The dash is only indent —
            # blank it (the line is this item's first line now, at the
            # child indent its siblings already use) and parse the map
            # from there; it stops by itself at the next '- ' line.
            # The mutation is safe: that line is consumed by exactly
            # this call, and the parsed tree never re-reads it.
            child = _yaml_child_indent(lines, i, indent)
            if child is None:               # single pair, nothing below
                head, _, rest = item.partition(":")
                rest = rest.strip()
                items.append({head: _yaml_scalar_inline(rest, i - 1)}
                             if rest else {head: None})
                continue
            lines[i - 1] = " " * child + item
            value, i = _yaml_map(lines, i - 1, child)
            items.append(value)
        elif item in ("|", "|-", ">", ">-"):
            value, i = _yaml_scalar_block(lines, i, indent, item)
            items.append(value)
        else:
            items.append(_yaml_scalar_inline(item, i))
    return items, i


def _yaml_scalar_block(lines: list[str], i: int, parent: int, header: str):
    """A | or > block: raw lines deeper than the key, verbatim."""
    body: list[str] = []
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            body.append("")                 # blanks inside stay
            i += 1
            continue
        if _yaml_indent(line) <= parent:
            break
        body.append(line)
        i += 1
    while body and not body[-1].strip():
        body.pop()
    width = next((_yaml_indent(ln) for ln in body if ln.strip()), 0)
    kept = ["" if not ln.strip()
            else ln[min(_yaml_indent(ln), width):] for ln in body]
    if header[0] == ">":                    # folded: lines join on spaces
        text = " ".join(kept)
    else:
        text = "\n".join(kept)
    if header.endswith("-"):                 # chomping: '-' keeps none
        return text, i
    return text + "\n", i


def _yaml_flow_list(text: str, line_no: int) -> list:
    """[a, b, 'c'] — the ONE flow shape the shipped files use: a flat
    list of scalars. Commas inside quotes are data; anything deeper
    (a nested flow, a flow map) or an unterminated list is a loud
    error, never a silent mis-parse."""
    end = text.find("]")
    if end == -1:
        raise ValueError(f"yaml: unterminated flow list "
                         f"(line {line_no}): {text!r}")
    tail = text[end + 1:].strip()
    if tail and not tail.startswith("#"):
        raise ValueError(f"yaml: junk after the flow list "
                         f"(line {line_no}): {tail!r}")
    inner = text[1:end].strip()
    if not inner:
        return []
    parts, cur, quote = [], [], None
    for ch in inner:
        if quote:
            if ch == quote:
                quote = None
            cur.append(ch)
            continue
        if ch in ("'", '"'):
            quote = ch
            cur.append(ch)
            continue
        if ch == ",":
            parts.append("".join(cur))
            cur = []
            continue
        if ch in "[{":
            raise ValueError(f"yaml: nested flow is outside the "
                             f"supported subset (line {line_no}): "
                             f"{text!r}")
        cur.append(ch)
    parts.append("".join(cur))
    return [_yaml_scalar_inline(part.strip(), line_no)
            for part in parts if part.strip()]


def _yaml_scalar_inline(text: str, line_no: int):
    t = text.strip()
    if t[:1] == "[":                         # [a, b] — a flat flow list
        return _yaml_flow_list(t, line_no)
    if t[:1] in ("'", '"'):                  # quoted: verbatim, no comments
        return _yaml_quoted_scalar(t, line_no)
    for marker in (" #", "\t#"):             # a comment starts at space + #
        at = t.find(marker)
        if at != -1:
            t = t[:at].rstrip()
    if t in ("", "~", "null", "Null", "NULL"):
        return None
    if t in ("true", "True", "false", "False"):
        return t in ("true", "True")
    if t[:1] in ("{", "["):
        raise ValueError(f"yaml: flow style is outside the supported "
                         f"subset (line {line_no}): {t!r}")
    digits = t[1:] if t[:1] == "-" else t
    if digits.isdigit() and (digits == "0" or not digits.startswith("0")):
        return int(t)
    try:
        value = float(t)                     # our numbers never spell inf
    except ValueError:
        return t
    if t.lower() in ("inf", "-inf", "+inf", "nan", "infinity"):
        return t
    return value


def _yaml_quoted_scalar(t: str, line_no: int) -> str:
    """A quoted scalar's body, with the quote rules YAML gives it.

    The one rule that matters for the SHIPPED files: in a
    SINGLE-quoted scalar a doubled quote folds to one literal —
    ``'it''s'`` is "it's" (an apostrophe inside is written twice).
    The reader this replaces stopped at the FIRST quote it saw, so four
    shipped prompt lines — ``primary''s`` among them — silently loaded
    TRUNCATED on a host without PyYAML: the words the model and the
    user hear cut mid-sentence, with the non-empty boot check none the
    wiser. Doubling folds here, per the spec, because the shipped
    files write their quotes this way; in a DOUBLE-quoted scalar a bare
    quote TERMINATES (the spec's own rule — doubling is not an escape
    there), and the shipped subset simply uses no double-quoted
    values: a file that does, or that needs backslash escapes, is
    outside the subset and gets a loud error rather than a wrong
    value. Anything left after the closing quote that is not a
    trailing comment is an error naming the line, never a silent
    drop."""
    quote = t[0]
    body = t[1:]
    out: list[str] = []
    i = 0
    while i < len(body):
        if body[i] == quote:
            if quote == "'" and i + 1 < len(body) \
                    and body[i + 1] == quote:
                out.append(quote)            # the doubled pair: one quote
                i += 2
                continue
            break                            # the closing quote
        out.append(body[i])
        i += 1
    else:                                    # no closing quote found at all
        raise ValueError(f"yaml: unterminated quote "
                         f"(line {line_no}): {t!r}")
    rest = body[i + 1:].strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"yaml: junk after the closing quote "
                         f"(line {line_no}): {rest!r}")
    return "".join(out)


def _llm_chain(s: dict, lookup) -> tuple[str, ...]:
    """The model chain, in try-order. Precedence:

    1. ``LAVA_LLM_MODELS`` — comma-separated, the whole chain at once;
    2. ``llm.models`` in settings.yaml (the shipped layout);
    3. the legacy pair — ``LAVA_LLM_PRIMARY_MODEL`` / ``LAVA_LLM_FALLBACK_MODEL``
       (and old settings.yaml's primary_model/fallback_model keys),
       still honored so an existing .env keeps working after an update.

    Deduped, order preserved, first slot = primary. Empty → the shipped
    default chain (a clear boot error, not a silent one-model chain).
    """
    def clean(items) -> list[str]:
        out: list[str] = []
        for item in items:
            name = str(item).strip()
            if name and name not in out:
                out.append(name)
        return out

    env_chain = lookup("LAVA_LLM_MODELS", "")
    if env_chain.strip():
        chain = clean(env_chain.split(","))
        if chain:
            return tuple(chain)
    try:
        chain = clean(_mapping_get(s, "llm.models", "settings.yaml"))
        if chain:
            return tuple(chain)
    except Exception:
        pass                      # an older settings.yaml without the key
    legacy: list[str] = []
    for name in (lookup("LAVA_LLM_PRIMARY_MODEL", ""),
                 lookup("LAVA_LLM_FALLBACK_MODEL", "")):
        if name.strip() and name.strip() not in legacy:
            legacy.append(name.strip())
    if not legacy:
        for key in ("llm.primary_model", "llm.fallback_model"):
            try:
                name = str(_mapping_get(s, key, "settings.yaml")).strip()
            except Exception:
                continue
            if name and name not in legacy:
                legacy.append(name)
    return tuple(legacy) or _DEFAULT_LLM_MODELS


def _weak_hosts(s: dict) -> tuple[str, ...]:
    """The social/UGC hosts whose search results are dropped when the
    same search returns editorial or official pages. OPTIONAL key: an
    older or minimal settings.yaml without it means no filtering — the
    empty tuple, not an error (see _llm_chain's legacy tolerance)."""
    try:
        hosts = _mapping_get(s, "search.weak_hosts", "settings.yaml")
    except ValueError:
        return ()
    if not isinstance(hosts, list):
        return ()
    return tuple(str(h).strip().lower() for h in hosts
                 if str(h).strip())


def _exclude_domains(s: dict) -> tuple[str, ...]:
    """The hosts BANNED from search results outright — dropped
    unconditionally, kept never (unlike weak_hosts, which yields when
    it is all there is). OPTIONAL key: no key in settings.yaml means
    nothing is banned — the empty tuple, not an error."""
    try:
        hosts = _mapping_get(s, "search.exclude_domains", "settings.yaml")
    except ValueError:
        return ()
    if not isinstance(hosts, list):
        return ()
    return tuple(str(h).strip().lower() for h in hosts
                 if str(h).strip())


def _vlm_chain(s: dict, lookup) -> tuple[str, ...]:
    """The VISION model chain, in try-order. Precedence:

    1. ``LAVA_VLM_MODELS`` — comma-separated, the whole chain at once;
    2. ``llm.vlm_models`` in settings.yaml (the vision-capable chain
       — the models that take images inline);
    3. empty → the TEXT chain itself (``__post_init__``): no
       vision-specific model name exists in this file, and an older
       settings.yaml without the key simply rides the chain it has.
    """
    env_chain = lookup("LAVA_VLM_MODELS", "")
    if env_chain.strip():
        chain = [name.strip() for name in env_chain.split(",")
                 if name.strip()]
        if chain:
            return tuple(chain)
    try:
        chain = [str(item).strip() for item in
                 _mapping_get(s, "llm.vlm_models", "settings.yaml")]
        chain = [name for name in chain if name]
        if chain:
            return tuple(chain)
    except Exception:
        pass                  # an older settings.yaml without the key
    return ()                 # __post_init__ rides the text chain


# ---- the two files ------------------------------------------------------------- #

# every settings key the code reads — validated at load, so a missing
# value is a clear boot error naming the key, not a None deep in a turn
_SETTING_KEYS = (
    "llm.models", "llm.temperature", "llm.api_url",
    "search.tavily_url", "search.ddg_url", "search.news_url",
    "search.bing_news_url", "search.time_ranges",
    "search.stale_after_days",
    "search.user_agent", "search.accept_language",
    "search.ddg_kl", "search.news_hl", "search.news_gl", "search.news_ceid",
    "triage.web_markers", "triage.news_markers",
    "triage.primary_url_patterns",
)

# every prompt the code sends — same contract as _SETTING_KEYS
PROMPT_KEYS = ("triage_changing", "agentic_system", "agentic_now_line",
               "agentic_nudge_json", "agentic_nudge_final",
               "agentic_context_pressure", "agentic_context_folded",
               "agentic_bash_refusal",
               "greeting",
               "llm_unavailable_answer",
               "view_image_prompt",
               "web_answer_corroborated", "web_answer_date_conflict",
               "web_answer_single_source", "web_answer_secondary",
               "web_escalation_lead",
               "web_answer_dated_lead", "web_answer_undated_lead",
               "web_answer_stale",
               "web_answer_date_note", "web_answer_page_mute",
               "web_answer_unreadable", "web_answer_unfetchable",
               "web_answer_service_down")

_SETTINGS_CACHE: dict[str, tuple[int, dict]] = {}
_PROMPTS_CACHE: dict[str, tuple[int, dict]] = {}


def _mapping_get(mapping: dict, dotted: str, source: str):
    value = mapping
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"{source}: missing '{dotted}'")
        value = value[part]
    return value


def _load_validated(filename: str, keys: tuple[str, ...],
                    cache: dict[str, tuple[int, dict]], *,
                    nonempty: bool = False) -> dict:
    path = config_dir() / filename
    if not path.is_file():
        raise RuntimeError(f"{path} not found — config/ ships with the "
                           f"app (LAVA_CONFIG_DIR points elsewhere)")
    mtime = path.stat().st_mtime_ns
    cached = cache.get(str(path))
    if cached and cached[0] == mtime:
        return cached[1]
    data = read_yaml(path)
    for key in keys:
        value = _mapping_get(data, key, filename)
        if nonempty and not (isinstance(value, str) and value.strip()):
            raise RuntimeError(f"{filename}: '{key}' is missing or empty "
                               f"— a prompt is words, not a placeholder")
    cache[str(path)] = (mtime, data)
    return data


def settings() -> dict:
    """settings.yaml, validated and cached by (path, mtime)."""
    return _load_validated("settings.yaml", _SETTING_KEYS, _SETTINGS_CACHE)


def load_prompts() -> dict:
    """prompts.yaml — every prompt the app sends, validated likewise
    (present AND non-empty: a prompt is words)."""
    return _load_validated("prompts.yaml", PROMPT_KEYS, _PROMPTS_CACHE,
                           nonempty=True)


# ---- markup.yaml: the chat UI's rich-text rules ------------------------ #
# which delimiters in an answer render as which emphasis. The rules are
# DATA (this file's header documents them); the UI ships a generic
# engine that renders whatever rules it is served. Two lists the engine
# and this loader share, both SAFETY lists, not content: no rule may
# emit an element outside the tag allowlist, and a name must be a slug
# because it becomes a CSS class — a quoted or spaced name could not be
# one. Style TOKENS are not validated here: the engine ignores the ones
# it does not know (a vocabulary check would duplicate the engine's own
# list and drift with it).
_MARKUP_CACHE: dict[str, tuple[int, dict]] = {}
_MARKUP_TAGS = ("strong", "em", "b", "i", "u", "s", "del", "ins",
                "code", "pre", "mark", "span")
_MARKUP_NAME = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def load_markup() -> dict:
    """markup.yaml, validated and cached by (path, mtime) — the chat
    UI's rich-text rules (see that file's header for the rule shape).

    Unlike settings.yaml and prompts.yaml this file is OPTIONAL: no
    file means no rules, and the UI renders plain text — emphasis is
    cosmetic, so its absence degrades honestly instead of failing the
    boot. A file that IS present must be RIGHT: every rule is checked
    here so a typo is a loud error naming the rule at load, not a
    half-rendered chat page later — name a slug (and unique), tag on
    the allowlist, pattern compiling with at least one capturing
    group (the first group that matched is the rendered content),
    styles a non-empty list of tokens."""
    path = config_dir() / "markup.yaml"
    if not path.is_file():
        return {"rules": []}
    mtime = path.stat().st_mtime_ns
    cached = _MARKUP_CACHE.get(str(path))
    if cached and cached[0] == mtime:
        return cached[1]
    data = read_yaml(path)
    raw = data.get("rules")
    if raw is None:
        raise RuntimeError(f"{path}: missing 'rules' (an empty list is "
                           f"plain text; the key must be there)")
    if not isinstance(raw, list):
        raise RuntimeError(f"{path}: 'rules' must be a list of rules")
    rules: list[dict] = []
    names: set[str] = set()
    for i, item in enumerate(raw):
        where = f"{path}: rule {i}"
        if not isinstance(item, dict) or not {"name", "tag", "pattern",
                                              "styles"} <= set(item):
            raise RuntimeError(f"{where}: must be a mapping with name, "
                               f"tag, pattern, styles")
        name, tag = item["name"], item["tag"]
        pattern, styles = item["pattern"], item["styles"]
        if not (isinstance(name, str) and _MARKUP_NAME.match(name)):
            raise RuntimeError(f"{where}: 'name' must be 1-32 chars of "
                               f"A-Z a-z 0-9 _ - (it becomes the CSS "
                               f"class mk-<name>)")
        if name in names:
            raise RuntimeError(f"{where}: duplicate name '{name}' — "
                               f"one class per rule")
        names.add(name)
        if tag not in _MARKUP_TAGS:
            raise RuntimeError(f"{where}: 'tag' must be one of "
                               f"{', '.join(_MARKUP_TAGS)} — the UI "
                               f"renders only these elements")
        if not (isinstance(pattern, str) and pattern.strip()):
            raise RuntimeError(f"{where}: 'pattern' is missing or empty")
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise RuntimeError(f"{where}: 'pattern' does not compile: "
                               f"{exc}") from None
        if compiled.groups < 1:
            raise RuntimeError(f"{where}: 'pattern' needs at least one "
                               f"capturing group — the first group that "
                               f"matched is the rendered content")
        if not (isinstance(styles, list) and styles and
                all(isinstance(tok, str) and tok.strip()
                    for tok in styles)):
            raise RuntimeError(f"{where}: 'styles' must be a non-empty "
                               f"list of style tokens")
        rules.append({"name": name, "tag": tag, "pattern": pattern,
                      "styles": list(styles)})
    result = {"rules": rules}
    _MARKUP_CACHE[str(path)] = (mtime, result)
    return result


# ---- .env: the credentials layer ----------------------------------------------- #

def load_dotenv() -> dict[str, str]:
    """KEY=VALUE pairs from .env — a loader, not a mutator.

    Reads ``LAVA_DOTENV`` (an explicit file, or ``off`` to disable);
    otherwise the first of ``./.env`` and ``<app root>/.env``. Comments
    and blank lines skip; optional quotes strip; ``export KEY=...``
    parses like bash. The result is a FALLBACK layer — the real
    environment always wins, and nothing here writes to os.environ.
    """
    override = os.environ.get("LAVA_DOTENV", "").strip()
    if override.lower() in ("off", "0", "no", "none"):
        return {}
    paths = ([Path(override)] if override
             else [Path.cwd() / ".env", APP_ROOT / ".env"])
    for path in paths:
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        values: dict[str, str] = {}
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            name = name.strip()
            if name.startswith("export "):      # bash-style, fine here too
                name = name[len("export "):].strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and \
                    value[0] in ("'", '"'):
                value = value[1:-1]
            if name:
                values[name] = value
        return values
    return {}


def env_or_dotenv(name: str, *alts: str) -> str:
    """A credential's value: the real environment first, then .env.

    The one seam for code that reads a key directly (GITHUB_TOKEN,
    sign-in secrets) instead of through ``Config`` — the same precedence
    ``Config.from_env`` applies, without writing to ``os.environ``.
    """
    for key in (name, *alts):
        if os.environ.get(key):
            return os.environ[key]
    dotenv = load_dotenv()
    for key in (name, *alts):
        if dotenv.get(key):
            return dotenv[key]
    return ""


# ---- the resolved truth --------------------------------------------------------- #

def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value else default


def _int_env(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _mcp_servers(dotenv: dict[str, str]) -> dict[str, str]:
    """MCP servers: settings.yaml ``mcp.servers`` (name -> command),
    with ``LAVA_MCP_SERVERS`` (``name=command; name2=command2``) laid
    over it. A bad entry is skipped, never a boot error — an optional
    extension must not brick the app."""
    try:
        configured = dict((settings().get("mcp") or {}).get("servers") or {})
    except Exception:
        configured = {}
    if not isinstance(configured, dict):
        configured = {}
    env_raw = os.environ.get("LAVA_MCP_SERVERS") or dotenv.get("LAVA_MCP_SERVERS") or ""
    for part in env_raw.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        name, _, command = part.partition("=")
        if name.strip() and command.strip():
            configured[name.strip()] = command.strip()
    return {str(k): str(v) for k, v in configured.items()
            if str(k).strip() and str(v).strip()}


_S = settings()        # the dataclass defaults ARE the file's values —
# bare Config() means "exactly what the shipped settings.yaml says"

# the chain the shipped settings.yaml carries (kept here as the
# bare-Config default — a test pins file and constant together)
_DEFAULT_LLM_MODELS = ("gemini-3.5-flash-lite",   # fast, cheap, everyday
                       "gemini-4-hydrogen",       # stronger, agentic
                       "gemini-3.8-flash",        # stable last resort
                       "gemini-3.6-flash",        # capacity alternates:
                       "gemini-3.7-flash")        # free-tier 503 waves


def _as_bool(value, default: bool = True) -> bool:
    """A settings/env value that may be a YAML bool or its text twin."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if not text:
        return default
    return text not in ("0", "false", "off", "no", "disable", "disabled")


def _bool_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return _as_bool(value, default) if value not in (None, "") else default


@dataclass
class Config:
    """Everything resolved once at startup (frozen truth)."""

    # the fallback CHAIN, tried in order until one answers (Gemini
    # 3.x/4.x models think first — a busy model or a hiccuping one
    # must not take the turn down). Empty llm_models + the legacy
    # llm_primary/llm_fallback pair set: the pair IS the chain (old
    # constructions keep working); both empty: the shipped default.
    llm_models: tuple[str, ...] = ()
    llm_vlm_models: tuple[str, ...] = ()    # vision: empty rides llm_models
    llm_primary: str = ""
    llm_fallback: str = ""
    llm_temperature: float = float(_mapping_get(_S, "llm.temperature",
                                                "settings.yaml"))
    # thinking tokens share the output budget and dominate latency; a
    # CAP (thinkingConfig.thinkingBudget) bounds them. None = the field
    # is not sent at all (the model's own default behavior).
    llm_thinking_budget: int | None = None
    # social/UGC hosts whose search results are dropped when editorial or
    # official pages exist in the same result set (data: search.weak_hosts)
    search_weak_hosts: tuple[str, ...] = ()
    search_exclude_domains: tuple[str, ...] = ()
    llm_api_key: str = ""
    llm_api_url: str = _mapping_get(_S, "llm.api_url", "settings.yaml")

    tavily_key: str = ""
    tavily_url: str = _mapping_get(_S, "search.tavily_url", "settings.yaml")
    ddg_url: str = _mapping_get(_S, "search.ddg_url", "settings.yaml")
    news_url: str = _mapping_get(_S, "search.news_url", "settings.yaml")
    # the news fallback chain's SECOND engine: Google News RSS answers
    # with redirector links a stdlib fetch cannot follow (the target is
    # computed client-side); Bing News RSS answers with apiclick links
    # urllib follows to the real article — the chain keeps a fetchable
    # answer on the board when Google's links go JS-only
    bing_news_url: str = _mapping_get(_S, "search.bing_news_url",
                                      "settings.yaml")
    # the search identity — WHO the fallback engines' requests say they
    # are (settings.yaml's search.user_agent / accept_language) and
    # WHERE they search from (the region keys, each named for the engine
    # parameter it feeds). The defaults ARE the shipped file's values,
    # like every default above: bare Config() means exactly what the
    # file says, and the code carries no browser identity of its own —
    # a User-Agent pinned to one Chrome build in the Python is a 403
    # waiting for the build to age out, fixable only by a release.
    search_user_agent: str = _mapping_get(_S, "search.user_agent",
                                         "settings.yaml")
    search_accept_language: str = _mapping_get(
        _S, "search.accept_language", "settings.yaml")
    search_ddg_kl: str = _mapping_get(_S, "search.ddg_kl",
                                      "settings.yaml")
    search_news_hl: str = _mapping_get(_S, "search.news_hl",
                                       "settings.yaml")
    search_news_gl: str = _mapping_get(_S, "search.news_gl",
                                       "settings.yaml")
    search_news_ceid: str = _mapping_get(_S, "search.news_ceid",
                                         "settings.yaml")

    # the agentic loop's guardrails (lava.agent): how many LLM decisions
    # a turn may take, and its wall-clock budget — a loop that can
    # neither finish nor fail must not run forever
    agent_max_steps: int = 10
    agent_budget_s: float = 240.0
    # MCP servers: name -> command line (a stdio MCP server the agent
    # may call; see lava/tools/mcp.py). Optional by design — no servers
    # configured means no MCP tools registered
    mcp_servers: dict = field(default_factory=dict)

    @staticmethod
    def from_env() -> "Config":
        # three layers, one truth: the real environment, then .env,
        # then settings.yaml (the code carries no values of its own)
        dotenv = load_dotenv()
        s = settings()

        def lookup(name: str, default: str = "") -> str:
            return (os.environ.get(name)
                    or dotenv.get(name) or default)

        key = (os.environ.get("GEMINI_API_KEY")
               or os.environ.get("GOOGLE_API_KEY")
               or os.environ.get("LAVA_GEMINI_KEY")
               or dotenv.get("GEMINI_API_KEY")
               or dotenv.get("GOOGLE_API_KEY")
               or dotenv.get("LAVA_GEMINI_KEY") or "")
        yaml_temp = float(_mapping_get(s, "llm.temperature", "settings.yaml"))
        try:
            temperature = float(_env("LAVA_LLM_TEMPERATURE",
                                    str(yaml_temp)))
        except ValueError:
            temperature = yaml_temp
        thinking_raw = _env("LAVA_LLM_THINKING_BUDGET", None)
        if thinking_raw is None:
            try:                       # OPTIONAL key: an older or minimal
                thinking_raw = _mapping_get(   # settings.yaml lacks it
                    s, "llm.thinking_budget", "settings.yaml")
            except ValueError:
                thinking_raw = None
        thinking: int | None = None
        if thinking_raw not in (None, "", "none", "off"):
            try:
                thinking = max(0, int(float(str(thinking_raw))))
            except ValueError:
                thinking = None
        return Config(
            llm_models=_llm_chain(s, lookup),
            llm_vlm_models=_vlm_chain(s, lookup),
            llm_temperature=temperature,
            llm_thinking_budget=thinking,
            llm_api_key=key,
            llm_api_url=_env("LAVA_LLM_API_URL",
                             _mapping_get(s, "llm.api_url", "settings.yaml")),
            tavily_key=lookup("TAVILY_API_KEY"),
            search_weak_hosts=_weak_hosts(s),
            search_exclude_domains=_exclude_domains(s),
            tavily_url=_env("LAVA_TAVILY_URL",
                           _mapping_get(s, "search.tavily_url",
                                         "settings.yaml")),
            ddg_url=_env("LAVA_DDG_URL",
                         _mapping_get(s, "search.ddg_url", "settings.yaml")),
            news_url=_env("LAVA_NEWS_URL",
                          _mapping_get(s, "search.news_url", "settings.yaml")),
            bing_news_url=_env("LAVA_BING_NEWS_URL",
                               _mapping_get(s, "search.bing_news_url",
                                            "settings.yaml")),
            # the search identity: no env override, deliberately — the
            # swap-the-file tests (LAVA_CONFIG_DIR) are the proof that
            # these follow the FILE, the same way the triage vocabularies
            # and the stale window prove it (a value with no test need
            # gets no env surface to drift behind)
            search_user_agent=_mapping_get(s, "search.user_agent",
                                            "settings.yaml"),
            search_accept_language=_mapping_get(
                s, "search.accept_language", "settings.yaml"),
            search_ddg_kl=_mapping_get(s, "search.ddg_kl",
                                       "settings.yaml"),
            search_news_hl=_mapping_get(s, "search.news_hl",
                                        "settings.yaml"),
            search_news_gl=_mapping_get(s, "search.news_gl",
                                        "settings.yaml"),
            search_news_ceid=_mapping_get(s, "search.news_ceid",
                                          "settings.yaml"),
            agent_max_steps=_int_env("LAVA_AGENT_MAX_STEPS", 10),
            agent_budget_s=_float_env("LAVA_AGENT_BUDGET_S", 240.0),
            mcp_servers=_mcp_servers(dotenv),
        )

    # -- reporting ---------------------------------------------------- #

    def __post_init__(self) -> None:
        # THE CHAIN IS THE TRUTH: llm_primary/llm_fallback are just its
        # first two slots (legacy readers and summaries stay honest).
        # An explicitly built chain wins outright; without one, the
        # legacy pair IS the chain; without either, the shipped default.
        models = tuple(str(m).strip() for m in self.llm_models
                       if str(m).strip())
        if not models:
            models = tuple(m for m in (str(self.llm_primary).strip(),
                                       str(self.llm_fallback).strip()) if m)
        if not models:
            models = _DEFAULT_LLM_MODELS
        self.llm_models = models
        self.llm_primary = models[0]
        self.llm_fallback = models[1] if len(models) > 1 else models[0]
        # the vision chain rides the text chain when nothing vision-
        # specific is configured — no model name lives in this file for
        # vision that doesn't live here for text
        vlm = tuple(str(m).strip() for m in self.llm_vlm_models
                    if str(m).strip()) or models
        self.llm_vlm_models = vlm

    def llm_summary(self) -> dict:
        return {
            "models": list(self.llm_models),
            "vlm_models": list(self.llm_vlm_models),
            "primary": self.llm_primary,
            "fallback": self.llm_fallback,
            "temperature": self.llm_temperature,
            "configured": bool(self.llm_api_key),
        }

    def search_summary(self) -> dict:
        return {
            "provider": "tavily" if self.tavily_key else "duckduckgo",
            "news_dated": True,
        }

    def stack_summary(self) -> dict:
        """What hello / context_status report: the stack AS CONFIGURED —
        this is the intent, not a probe."""
        return {
            "llm": self.llm_summary(),
            "search": self.search_summary(),
        }
