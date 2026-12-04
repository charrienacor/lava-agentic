"""Spoken answers: markup and math are for the eye, words are for the ear.

The chat's formatting rules are DATA (config/markup.yaml, the same file
/markup.json serves). These tests pin the two halves of the contract:

* speech follows whatever rules the file defines — not a delimiter list
  hardcoded in Python (the ALT_MARKUP block is that proof);
* equations become words (fractions, roots, sums, scripts, Greek), and
  currency / prose dollars stay untouched;
* the browser twin (static/speech.js, run under node) makes the same
  choices, so the browser's system voice never says "asterisk".
"""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from lava.answer.speech import math_to_speech, speakable_text, strip_markup

_ROOT = Path(__file__).resolve().parents[1]

ALT_MARKUP = """\
rules:
  - name: shout
    tag: u
    pattern: '@@(.+?)@@'
    styles: [underline]
  - name: aside
    tag: em
    pattern: '%%(.+?)%%'
    styles: [italic]
"""


@contextmanager
def _with_config_dir(path: str):
    """Point LAVA_CONFIG_DIR at ``path`` for the block (restored after)."""
    old = os.environ.get("LAVA_CONFIG_DIR")
    os.environ["LAVA_CONFIG_DIR"] = str(path)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("LAVA_CONFIG_DIR", None)
        else:
            os.environ["LAVA_CONFIG_DIR"] = old


class MarkupSpeechTest(unittest.TestCase):
    """The rendered text, not the delimiters that made it."""

    def test_shipped_rules_are_stripped(self):
        cases = [
            ("**bold**", "bold"),
            ("*italic*", "italic"),
            ("***both***", "both"),
            ("~~gone~~", "gone"),
            ("==marked==", "marked"),
            ("`code`", "code"),
            ("```\nfenced\n```", "fenced"),
        ]
        for raw, want in cases:
            with self.subTest(raw=raw):
                self.assertEqual(strip_markup(raw), want)

    def test_speech_follows_a_different_markup_file(self):
        """THE no-hardcode proof: rules that exist nowhere in the code."""
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "markup.yaml").write_text(ALT_MARKUP, "utf-8")
            with _with_config_dir(tmp):
                self.assertEqual(speakable_text("@@loud@@"),
                                 "loud")
                self.assertEqual(speakable_text("%%quiet%%"),
                                 "quiet")
                # the shipped delimiters are not special in this config
                self.assertEqual(speakable_text("**bold**"), "**bold**")

    def test_no_markup_file_degrades_to_plain_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            with _with_config_dir(tmp):
                self.assertEqual(speakable_text("**plain**"), "**plain**")

    def test_code_content_is_not_emphasis(self):
        self.assertEqual(speakable_text("```py\nx = **kwargs\n```\nDone."),
                         "x = **kwargs. Done.")

    def test_citations_are_not_spoken(self):
        self.assertEqual(speakable_text("Revenue rose [1]."),
                         "Revenue rose.")

    def test_structural_markdown_loses_its_markers(self):
        text = ("## Heading\n"
                "- first **item**\n"
                "- second [link](https://example.com)\n"
                "\n"
                "> quoted")
        self.assertEqual(speakable_text(text),
                         "Heading. first item. second link. quoted")


class MathSpeechTest(unittest.TestCase):
    """A generic LaTeX reader, not a table of known equations."""

    def test_inline_equation_becomes_words(self):
        spoken = speakable_text(r"\(E = mc^2\)")
        self.assertIn("E", spoken)
        self.assertIn("equals", spoken)
        self.assertIn("squared", spoken)
        self.assertNotIn("\\", spoken)
        self.assertNotIn("^", spoken)

    def test_fraction_and_root(self):
        self.assertEqual(math_to_speech(r"\frac{a+b}{c}"),
                         "a plus b over c")
        self.assertEqual(math_to_speech(r"\sqrt{x^2 + y^2}"),
                         "square root of x squared plus y squared")

    def test_sum_with_limits_reads_naturally(self):
        spoken = speakable_text(
            r"\[SST = \sum_{i=1}^{n} (y_i - \bar{y})^2\]")
        self.assertIn("the sum from i equals 1 to n of", spoken)
        self.assertIn("y sub i", spoken)
        self.assertIn("y bar", spoken)
        self.assertIn("squared", spoken)

    def test_greek_and_operators(self):
        self.assertEqual(
            math_to_speech(r"\alpha \leq \beta \times 2"),
            "alpha less than or equal to beta times 2")

    def test_dollars_that_are_prices_stay_dollars(self):
        self.assertEqual(speakable_text("It costs $5 to $10."),
                         "It costs $5 to $10.")
        self.assertEqual(speakable_text("The total is $1,000."),
                         "The total is $1,000.")

    def test_math_alone_on_its_line_survives_display_delimiters(self):
        spoken = speakable_text(r"\[x^3 + 1\]")
        self.assertIn("x cubed plus 1", spoken)
        self.assertNotIn("\\[", spoken)
        self.assertNotIn("\\]", spoken)

    def test_unknown_commands_never_become_backslashes(self):
        spoken = math_to_speech(r"\wibble{x}")
        self.assertNotIn("\\", spoken)
        self.assertNotIn("wibble", spoken)


class SpeechEngineTest(unittest.TestCase):
    """static/speech.js under node — the browser speech's sanitizer."""

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def _run(self, rules) -> str:
        proc = subprocess.run(
            ["node", str(_ROOT / "tests" / "speech_engine_test.js"),
             json.dumps(rules)],
            capture_output=True, text=True, timeout=60, cwd=str(_ROOT))
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        return proc.stdout.strip()

    def test_the_shipped_rules_and_math(self):
        from lava.config import load_markup
        out = self._run(load_markup()["rules"])
        self.assertRegex(out, r"^ok \d+ speech tests$")

    def test_the_engine_runs_on_rules_we_do_not_ship(self):
        out = self._run([{"name": "zap", "tag": "ins",
                          "pattern": "!!(.+?)!!",
                          "styles": ["underline"]}])
        self.assertRegex(out, r"^ok \d+ speech tests$")


class PageWiringTest(unittest.TestCase):
    def test_the_page_loads_the_speech_engine_before_lava(self):
        page = (_ROOT / "src" / "lava" / "web" / "static" /
                "index.html").read_text("utf-8")
        self.assertIn('<script src="speech.js"></script>', page)
        self.assertLess(page.index('src="speech.js"'),
                        page.index('src="lava.js"'))


if __name__ == "__main__":
    unittest.main()
