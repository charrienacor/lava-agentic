"""markup.yaml — the chat's rich-text RULES as data: which delimiters
render as which emphasis. These tests prove the whole chain, the same
way test_about proves the author chain:

* the yaml subset reader (the no-PyYAML fallback) parses the shipped
  file EXACTLY like PyYAML does — and the two shapes markup.yaml
  added to the subset (block lists of mappings, flat flow lists) work
  for their own sake, with loud errors for the flow shapes still
  outside it;
* the loader validates every rule (slug name, allowlisted tag,
  pattern that compiles AND captures, style tokens) and names the
  rule in the error; the file is OPTIONAL (no file = no rules =
  plain text) and mtime-cached (an edit reloads on the next read);
* a DIFFERENT markup.yaml (LAVA_CONFIG_DIR pointed elsewhere) loads
  and serves DIFFERENT rules — the no-hardcode proof: the rendering
  follows the file, never a rule written in the code;
* /markup.json serves the loaded rules over real HTTP, degrades to
  {"rules": []} over the wire when the file is malformed (emphasis
  is cosmetic; the chat stays up), and follows the env too;
* the ENGINE (static/markup.js — the page's renderer) runs under
  node with the rules as data: the shipped shapes render, rules the
  shipped file does not ship render too, and unusable rules (unknown
  tag, non-slug name, no capture, no compile) are skipped, never
  fatal.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from lava.config import _MARKUP_TAGS, _read_yaml_subset, load_markup
from lava.web.events import EventBus
from lava.web.server import WebServer

_ROOT = Path(__file__).resolve().parents[1]

ALT_MARKUP = """\
# a deliberately different rule set — the no-hardcode proof
rules:
  - name: shout
    tag: u
    pattern: '@@(.+?)@@'
    styles: [underline]
  - name: whisper
    tag: em
    pattern: '~~(.+?)~~'
    styles: [italic]
"""


@contextmanager
def _with_config_dir(path: str):
    """Point LAVA_CONFIG_DIR at ``path`` for the block (restored after).
    The markup cache is keyed by the file's path, so a different dir
    is a different entry — no clearing needed."""
    old = os.environ.get("LAVA_CONFIG_DIR")
    os.environ["LAVA_CONFIG_DIR"] = str(path)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("LAVA_CONFIG_DIR", None)
        else:
            os.environ["LAVA_CONFIG_DIR"] = old


class YamlSubsetMarkupTest(unittest.TestCase):
    """The no-PyYAML reader, on the shapes markup.yaml lives in."""

    def test_both_readers_agree_on_the_shipped_file(self):
        try:
            import yaml                      # the reference reader
        except ImportError:
            self.skipTest("PyYAML not installed — the subset IS the reader")
        text = (_ROOT / "config" / "markup.yaml").read_text("utf-8")
        self.assertEqual(yaml.safe_load(text), _read_yaml_subset(text))

    def test_block_lists_of_mappings(self):
        got = _read_yaml_subset(
            "rules:\n"
            "  - name: one\n"
            "    tag: pre\n"
            "    styles: [mono, block]\n"
            "  - name: two\n"
            "    tag: em\n"
            "    styles: [bold]\n")
        self.assertEqual(got, {"rules": [
            {"name": "one", "tag": "pre", "styles": ["mono", "block"]},
            {"name": "two", "tag": "em", "styles": ["bold"]}]})

    def test_a_dash_item_may_carry_only_its_pair(self):
        self.assertEqual(_read_yaml_subset("a:\n  - k: v\n"),
                         {"a": [{"k": "v"}]})

    def test_flow_lists_of_scalars(self):
        self.assertEqual(_read_yaml_subset("k: [a, b, 'c d']\n"),
                         {"k": ["a", "b", "c d"]})
        self.assertEqual(_read_yaml_subset("k: []\n"), {"k": []})
        self.assertEqual(_read_yaml_subset("k: [a, b]  # note\n"),
                         {"k": ["a", "b"]})

    def test_a_comment_colon_is_not_a_pair_separator(self):
        # "- gemini-x  # cheap: the everyday turns" is a SCALAR with a
        # comment — the colon lives in the comment (settings.yaml's
        # llm.models looks exactly like this)
        got = _read_yaml_subset("models:\n"
                                "  - gemini-x     # cheap: the everyday\n"
                                "  - gemini-y     # strong: the rest\n")
        self.assertEqual(got, {"models": ["gemini-x", "gemini-y"]})

    def test_flow_outside_the_subset_is_loud(self):
        for text in ("k: [a, b\n",               # unterminated
                     "k: [a] junk\n",             # junk after the list
                     "k: [a, {b: c}]\n"):         # nested flow
            with self.assertRaises(ValueError, msg=repr(text)):
                _read_yaml_subset(text)


class MarkupShippedTest(unittest.TestCase):
    """The shipped config/markup.yaml, as the loader sees it."""

    def test_the_shipped_rules_load(self):
        rules = load_markup()["rules"]
        self.assertTrue(rules, "the packaging ships rules")
        names = [r["name"] for r in rules]
        # the classic shapes the user asked for, plus the etcetera
        for wanted in ("bold", "italic", "code", "codeblock",
                       "bolditalic", "strike", "highlight"):
            self.assertIn(wanted, names)
        self.assertEqual(len(names), len(set(names)), "names are unique")

    def test_every_rule_is_structurally_sound(self):
        # checked again HERE, independent of the loader: the shipped
        # file's own shapes are the engine's contract
        for rule in load_markup()["rules"]:
            self.assertIn(rule["tag"], _MARKUP_TAGS)
            self.assertRegex(rule["name"], r"^[A-Za-z0-9_-]{1,32}$")
            compiled = re.compile(rule["pattern"])   # compiles...
            self.assertGreaterEqual(compiled.groups, 1)  # ...and captures
            self.assertTrue(rule["styles"])

    def test_the_rules_follow_the_file_not_the_code(self):
        """THE no-hardcode proof: different markup.yaml, different
        rules — no rule is written in the loader."""
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "markup.yaml").write_text(ALT_MARKUP, "utf-8")
            with _with_config_dir(tmp):
                rules = load_markup()["rules"]
        self.assertEqual([r["name"] for r in rules], ["shout", "whisper"])
        self.assertEqual(rules[0]["pattern"], "@@(.+?)@@")
        self.assertNotIn("bold", {r["name"] for r in rules})

    def test_order_is_precedence_the_block_precedes_the_inline(self):
        # the fenced rule must sit before the inline backtick, or the
        # fence would be eaten as three inline codes
        names = [r["name"] for r in load_markup()["rules"]]
        self.assertLess(names.index("codeblock"), names.index("code"))
        self.assertLess(names.index("bolditalic"), names.index("bold"))
        self.assertLess(names.index("bold"), names.index("italic"))


class MarkupOptionalTest(unittest.TestCase):
    """The file is optional; a present one must be right."""

    def test_no_file_is_no_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            with _with_config_dir(tmp):
                self.assertEqual(load_markup(), {"rules": []})

    def test_empty_rules_is_no_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "markup.yaml").write_text("rules: []\n", "utf-8")
            with _with_config_dir(tmp):
                self.assertEqual(load_markup(), {"rules": []})

    def test_a_malformed_rule_is_a_loud_error_naming_it(self):
        cases = {
            "tag outside the allowlist":
                "rules:\n  - name: x\n    tag: script\n"
                "    pattern: '(a)'\n    styles: [bold]\n",
            "name is not a slug":
                "rules:\n  - name: a b\n    tag: em\n"
                "    pattern: '(a)'\n    styles: [bold]\n",
            "duplicate name":
                "rules:\n  - name: x\n    tag: em\n"
                "    pattern: '(a)'\n    styles: [bold]\n"
                "  - name: x\n    tag: em\n"
                "    pattern: '(a)'\n    styles: [bold]\n",
            "pattern does not compile":
                "rules:\n  - name: x\n    tag: em\n"
                "    pattern: '*('\n    styles: [bold]\n",
            "pattern without a capture":
                "rules:\n  - name: x\n    tag: em\n"
                "    pattern: 'a+'\n    styles: [bold]\n",
            "styles not a list":
                "rules:\n  - name: x\n    tag: em\n"
                "    pattern: '(a)'\n    styles: bold\n",
            "styles empty":
                "rules:\n  - name: x\n    tag: em\n"
                "    pattern: '(a)'\n    styles: []\n",
            "missing key":
                "rules:\n  - name: x\n    tag: em\n"
                "    pattern: '(a)'\n",
            "rules not a list":
                "rules:\n  name: x\n",
            "missing rules key":
                "something: else\n",
        }
        for what, text in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                Path(tmp, "markup.yaml").write_text(text, "utf-8")
                with _with_config_dir(tmp):
                    with self.assertRaises(RuntimeError, msg=what) as ctx:
                        load_markup()
            self.assertIn("markup.yaml", str(ctx.exception), what)


class MarkupCacheTest(unittest.TestCase):
    """(path, mtime) caching: same file, same object; edit, re-read."""

    def _write(self, tmp: str, text: str, when: tuple[float, float] | None):
        path = Path(tmp, "markup.yaml")
        path.write_text(text, "utf-8")
        if when:
            os.utime(path, when)
        return path

    def test_same_mtime_returns_the_cached_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, "rules:\n  - name: x\n    tag: em\n"
                             "    pattern: '(a)'\n    styles: [bold]\n",
                        (1_000_000, 1_000_000))
            with _with_config_dir(tmp):
                first = load_markup()
                again = load_markup()
            self.assertIs(first, again)

    def test_an_edit_reloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, "rules:\n  - name: one\n    tag: em\n"
                             "    pattern: '(a)'\n    styles: [bold]\n",
                        (1_000_000, 1_000_000))
            with _with_config_dir(tmp):
                first = load_markup()
                self._write(tmp, "rules:\n  - name: two\n    tag: u\n"
                                 "    pattern: '(a)'\n"
                                 "    styles: [underline]\n",
                            (2_000_000, 2_000_000))
                second = load_markup()
            self.assertEqual(first["rules"][0]["name"], "one")
            self.assertEqual(second["rules"][0]["name"], "two")


class MarkupEndpointTest(unittest.TestCase):
    """GET /markup.json over real HTTP — the data the page renders."""

    @classmethod
    def setUpClass(cls):
        cls.server = WebServer(EventBus(), host="127.0.0.1", port=0,
                               hello=lambda: {},
                               interrupt=lambda: None,
                               ask=lambda q, chat_id=None, cancel=None: {})
        cls.port = cls.server.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def _get(self) -> dict:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/markup.json",
                timeout=5) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(r.headers.get("Content-Type"),
                             "application/json")
            return json.loads(r.read().decode("utf-8"))

    def test_the_endpoint_serves_the_loaded_rules(self):
        served = self._get()
        self.assertEqual(served, load_markup())
        self.assertTrue(any(r["tag"] == "strong"
                            for r in served["rules"]))

    def test_the_endpoint_follows_the_config_dir(self):
        """Swap the dir, the WIRE follows — no restart, no code."""
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "markup.yaml").write_text(ALT_MARKUP, "utf-8")
            with _with_config_dir(tmp):
                served = self._get()
        self.assertEqual([r["name"] for r in served["rules"]],
                         ["shout", "whisper"])

    def test_a_malformed_file_degrades_to_plain_text_over_the_wire(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "markup.yaml").write_text(
                "rules:\n  - name: x\n    tag: script\n"
                "    pattern: '(a)'\n    styles: [bold]\n", "utf-8")
            with _with_config_dir(tmp):
                self.assertEqual(self._get(), {"rules": []})

    def test_no_file_degrades_to_plain_text_over_the_wire(self):
        with tempfile.TemporaryDirectory() as tmp:
            with _with_config_dir(tmp):
                self.assertEqual(self._get(), {"rules": []})


class MarkupEngineTest(unittest.TestCase):
    """static/markup.js under node — the page's renderer, rules in,
    html out. The shipped rules ride argv as JSON (the same payload
    /markup.json serves)."""

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def _engine(self, rules) -> str:
        proc = subprocess.run(
            ["node", str(_ROOT / "tests" / "markup_engine_test.js"),
             json.dumps(rules)],
            capture_output=True, text=True, timeout=60, cwd=str(_ROOT))
        self.assertEqual(proc.returncode, 0,
                         proc.stderr or proc.stdout)
        return proc.stdout.strip()

    def test_the_shipped_rules_render(self):
        out = self._engine(load_markup()["rules"])
        self.assertRegex(out, r"^ok \d+ engine tests$")

    def test_the_engine_runs_on_rules_we_do_not_ship(self):
        # the data-driven proof, from the python side: feed it rules
        # that exist nowhere in the repo and the engine still runs
        out = self._engine([{"name": "zap", "tag": "ins",
                             "pattern": "!!(.+?)!!",
                             "styles": ["underline"]}])
        self.assertRegex(out, r"^ok \d+ engine tests$")


if __name__ == "__main__":
    unittest.main()
