"""The stack's values, resolved from files + environment.

WHAT the stack runs on no longer lives in code. Two files are the
source of truth — edit them, not Python:

    config/settings.yaml     the stack: LLM (models, temperature, api
                             url), search endpoints, the voice models
    config/prompts.yaml      every prompt the app sends an LLM

This module is the resolution, nothing more: read the files, lay the
environment over them (highest first: the real environment, then
.env lines, then settings.yaml), and hand every module one frozen
``Config`` — so the agent, the tools and the voice loop all agree on
what is wired, and ``context_status`` / the hello payload report it
without re-reading anything in six modules.

Keys never live in the files: GEMINI_API_KEY (the LLM planner AND
the Gemini ASR fallback), GROQ_API_KEY (the cloud ASR's first
choice), TAVILY_API_KEY (web search) and GITHUB_TOKEN go in ``.env``
— ``. ./.env`` in run.sh's shell, or this module's own reader for
python -m lava; real environment variables always win, and
``LAVA_DOTENV`` points at another file or is ``off``.

Host paths stay in the environment too (they are not values but
where the values live): ``LAVA_MODELS_DIR`` (default ``models/`` next
to the app) holds ``silero_vad.onnx`` and ``piper/<voice>-<quality>/``
or a flat ``piper/<voice>-<quality>.onnx`` pair; ``PIPER_BIN``,
``PIPER_DIR``, ``LAVA_VAD_ONNX`` override directly. And
``LAVA_CONFIG_DIR`` relocates this whole config/ folder.

Endpoint/binary overrides exist for the tests (LAVA_LLM_API_URL,
LAVA_TAVILY_URL, LAVA_DDG_URL, LAVA_NEWS_URL, LAVA_ASR_URL,
LAVA_ASR_GEMINI_URL, LAVA_LLM_PRIMARY_MODEL, ...) so the whole
stack is exercisable offline against fakes — the same code paths
the real endpoints drive.

Why a config.py at all, if the values live in yaml: something must
read the files, and five modules consume a typed ``Config`` — the
alternative is every module parsing dicts itself. This file holds no
values of its own.
"""

from __future__ import annotations

import os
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
    strings, block lists, block scalars). The subset is the contract:
    both readers agree on these files — the built-in one names the
    line that leaves it.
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
    quoted strings, block lists of scalars ("- item"), block scalars
    (| literal and > folded, with '-' chomping), trailing comments
    after plain scalars. Rejects flow style ({...} [...]) with a clear
    error instead of mis-parsing it.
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


def _yaml_scalar_inline(text: str, line_no: int):
    t = text.strip()
    if t[:1] in ("'", '"'):                  # quoted: verbatim, no comments
        quote = t[0]
        end = t.find(quote, 1)
        if end == -1:
            raise ValueError(f"yaml: unterminated quote "
                             f"(line {line_no}): {t!r}")
        return t[1:end]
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
    "search.tavily_url", "search.ddg_url", "search.news_url", "search.time_ranges",
    "voice.asr_provider", "voice.asr_model", "voice.asr_url",
    "voice.asr_gemini_model", "voice.asr_gemini_url",
    "voice.vad_model", "voice.piper_voice", "voice.piper_quality",
)

# every prompt the code sends — same contract as _SETTING_KEYS
PROMPT_KEYS = ("agentic_system", "llm_unavailable_answer",
               "view_image_prompt")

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
    extension must not brick the appliance."""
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
                       "gemini-3.8-flash")        # stable last resort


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
    llm_api_key: str = ""
    llm_api_url: str = _mapping_get(_S, "llm.api_url", "settings.yaml")

    tavily_key: str = ""
    tavily_url: str = _mapping_get(_S, "search.tavily_url", "settings.yaml")
    ddg_url: str = _mapping_get(_S, "search.ddg_url", "settings.yaml")
    news_url: str = _mapping_get(_S, "search.news_url", "settings.yaml")

    asr_provider: str = _mapping_get(_S, "voice.asr_provider", "settings.yaml")
    asr_model: str = _mapping_get(_S, "voice.asr_model", "settings.yaml")
    asr_url: str = _mapping_get(_S, "voice.asr_url", "settings.yaml")
    asr_gemini_model: str = _mapping_get(_S, "voice.asr_gemini_model",
                                         "settings.yaml")
    asr_gemini_url: str = _mapping_get(_S, "voice.asr_gemini_url",
                                       "settings.yaml")
    groq_key: str = ""              # the cloud ASR's first choice (.env)
    vad_model: str = _mapping_get(_S, "voice.vad_model", "settings.yaml")
    piper_bin: str = ""              # explicit piper binary (tests/hosts)
    piper_voice: str = _mapping_get(_S, "voice.piper_voice", "settings.yaml")
    piper_quality: str = _mapping_get(_S, "voice.piper_quality",
                                      "settings.yaml")
    piper_dir: str = ""              # where the .onnx voice lives
    models_dir: str = ""             # the audio models root (models/)
    vad_onnx: str = ""               # the Silero ONNX build's path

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

        models_dir = lookup("LAVA_MODELS_DIR", str(APP_ROOT / "models"))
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
        return Config(
            llm_models=_llm_chain(s, lookup),
            llm_vlm_models=_vlm_chain(s, lookup),
            llm_temperature=temperature,
            llm_api_key=key,
            llm_api_url=_env("LAVA_LLM_API_URL",
                             _mapping_get(s, "llm.api_url", "settings.yaml")),
            tavily_key=lookup("TAVILY_API_KEY"),
            tavily_url=_env("LAVA_TAVILY_URL",
                           _mapping_get(s, "search.tavily_url",
                                         "settings.yaml")),
            ddg_url=_env("LAVA_DDG_URL",
                         _mapping_get(s, "search.ddg_url", "settings.yaml")),
            news_url=_env("LAVA_NEWS_URL",
                          _mapping_get(s, "search.news_url", "settings.yaml")),
            asr_provider=_env("LAVA_ASR_PROVIDER",
                              _mapping_get(s, "voice.asr_provider",
                                           "settings.yaml")),
            asr_model=_env("LAVA_ASR_MODEL",
                           _mapping_get(s, "voice.asr_model",
                                        "settings.yaml")),
            asr_url=_env("LAVA_ASR_URL",
                         _mapping_get(s, "voice.asr_url", "settings.yaml")),
            asr_gemini_model=_env("LAVA_ASR_GEMINI_MODEL",
                                  _mapping_get(s, "voice.asr_gemini_model",
                                               "settings.yaml")),
            asr_gemini_url=_env("LAVA_ASR_GEMINI_URL",
                                _mapping_get(s, "voice.asr_gemini_url",
                                             "settings.yaml")),
            groq_key=(os.environ.get("GROQ_API_KEY")
                      or dotenv.get("GROQ_API_KEY")
                      or os.environ.get("LAVA_GROQ_KEY")
                      or dotenv.get("LAVA_GROQ_KEY") or ""),
            vad_model=_env("LAVA_VAD_MODEL",
                           _mapping_get(s, "voice.vad_model",
                                        "settings.yaml")),
            piper_bin=lookup("PIPER_BIN"),
            piper_voice=_env("PIPER_VOICE",
                             _mapping_get(s, "voice.piper_voice",
                                          "settings.yaml")),
            piper_quality=_env("PIPER_QUALITY",
                               _mapping_get(s, "voice.piper_quality",
                                            "settings.yaml")),
            piper_dir=lookup("PIPER_DIR", str(Path(models_dir) / "piper")),
            models_dir=models_dir,
            vad_onnx=lookup("LAVA_VAD_ONNX",
                            str(Path(models_dir) / "silero_vad.onnx")),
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
        availability is each component's own call (voice.py probes the
        host); this is the intent."""
        provider = (self.asr_provider
                    if self.asr_provider not in ("", "auto") else
                    ("groq" if self.groq_key
                     else "gemini" if self.llm_api_key else "cloud"))
        model = (self.asr_gemini_model if provider == "gemini"
                 else self.asr_model)
        return {
            "llm": self.llm_summary(),
            "search": self.search_summary(),
            "voice": {
                "asr": f"{provider} {model} (cloud)",
                "vad": "silero",
                "tts": f"piper {self.piper_voice}",
            },
        }
