"""The two YAML readers — PyYAML and the built-in subset — agree.

The $0 story runs on a host that may have no PyYAML, so
lava.config carries its own reader for the subset the shipped files
use, and that reader's CONTRACT is that both parsers produce the same
tree for those files. This suite pins it three ways:

* PARITY on the shipped files — settings.yaml, prompts.yaml and
  markup.yaml parse to exactly what PyYAML parses them to, and a
  synthetic file exercising the whole subset (block scalars, lists of
  mappings, flow lists, quotes, comments) parses the same way too.
  The bug this file exists for: the subset reader once stopped at the
  FIRST quote inside a single-quoted scalar, so every shipped prompt
  line with a doubled apostrophe (``primary''s`` among them) silently
  loaded TRUNCATED on a PyYAML-less host — the words the model and
  the user hear cut mid-sentence, with the non-empty boot check none
  the wiser, and nothing anywhere failed;
* the QUOTE rules YAML actually gives — a doubled quote folds to one
  literal, junk after a closing quote is a loud error naming the line
  (the old reader dropped it silently), and an unterminated quote is
  loud too;
* the subset's LOUD refusals — a flow map or nested flow is an error
  that names the line, never a silent mis-parse.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from lava.config import APP_ROOT, _read_yaml_subset

try:
    import yaml as _yaml                # the parity proof needs BOTH
    HAVE_YAML = True
except ImportError:                       # pragma: no cover - CI matrix
    HAVE_YAML = False


def _subset(text: str):
    """The built-in reader's parse, with the line numbers the errors
    carry made predictable (every snippet is one line or starts there)."""
    return _read_yaml_subset(text)


def _pyyaml(text: str):
    """The reference reader's parse of the same text."""
    return _yaml.safe_load(text)


class ReadersAgreeOnShippedFilesTest(unittest.TestCase):
    """Every shipped config file parses IDENTICALLY under both readers
    — the contract that makes the PyYAML-less host safe."""

    @unittest.skipUnless(HAVE_YAML, "the parity proof needs PyYAML")
    def test_the_shipped_files_parse_identically_both_ways(self):
        for name in ("settings.yaml", "prompts.yaml", "markup.yaml"):
            path = APP_ROOT / "config" / name
            text = path.read_text(encoding="utf-8")
            self.assertEqual(_subset(text), _pyyaml(text), msg=name)

    @unittest.skipUnless(HAVE_YAML, "the parity proof needs PyYAML")
    def test_the_whole_subset_parses_identically_both_ways(self):
        """One synthetic file holding every shape the subset allows —
        nested maps, a block list of scalars, a block list of
        mappings, a flat flow list, single- and double-quoted strings
        (with the doubled-quote fold), a | block scalar, a > folded
        one, numbers, bools, null, and comments everywhere."""
        text = "\n".join([
            "llm:                       # a comment on the map",
            "  models:",
            "    - one",
            "    - 'two'",
            "  temperature: 0.02",
            "  empty: ~",
            "  flag: true",
            "  words: 'it''s'          # the doubled apostrophe",
            "  quoted: \"a plain double-quoted scalar\"",
            "  list: [a, 'b c', 3]",
            "search:",
            "  time_ranges:",
            "    - day",
            "    - week",
            "  servers:",
            "    - name: first",
            "      command: run one",
            "    - name: second",
            "      command: run two",
            "  block: |",
            "    first line of the block",
            "    second line of the block",
            "  folded: >",
            "    folds",
            "    together",
        ]) + "\n"
        self.assertEqual(_subset(text), _pyyaml(text))


class QuoteRulesTest(unittest.TestCase):
    """The rules YAML gives quoted scalars — the doubled-quote fold
    and the loud errors at the edges, in the reader that once got the
    fold wrong."""

    def test_doubled_single_quotes_fold_to_one_literal(self):
        self.assertEqual(_subset("k: 'it''s here'")["k"], "it's here")
        self.assertEqual(_subset("k: 'a''b''c'")["k"], "a'b'c")
        # the shape the shipped prompts actually use
        self.assertEqual(_subset("k: 'the primary''s own'")["k"],
                         "the primary's own")

    def test_doubled_double_quotes_are_junk_not_an_escape(self):
        """Doubling is the SINGLE quote's escape, not the double's:
        a bare quote in a double-quoted scalar TERMINATES, so a
        doubled one leaves junk after the close — a loud error, the
        spec's own answer, never a silently accepted fold."""
        with self.assertRaises(ValueError) as caught:
            _subset('k: "say ""hi"""')
        self.assertIn("junk after the closing quote",
                     str(caught.exception))

    def test_a_trailing_comment_after_a_quoted_scalar_is_fine(self):
        self.assertEqual(_subset("k: 'v' # the comment")["k"], "v")
        self.assertEqual(_subset('k: "v"   # another')["k"], "v")

    def test_junk_after_the_closing_quote_is_a_loud_error(self):
        """The old reader returned the truncated scalar and silently
        dropped the junk; the contract is a clear error naming the
        line — a mis-typed value must never half-load."""
        with self.assertRaises(ValueError) as caught:
            _subset("k: 'truncated' junk")
        self.assertIn("line 1", str(caught.exception))
        self.assertIn("junk", str(caught.exception))

    def test_an_unterminated_quote_is_a_loud_error(self):
        with self.assertRaises(ValueError) as caught:
            _subset("k: 'never closed")
        self.assertIn("unterminated", str(caught.exception))

    def test_a_quoted_scalar_ends_only_at_its_own_quote(self):
        # a double quote inside a single-quoted scalar is data, not a
        # terminator — and vice versa
        self.assertEqual(_subset("""k: 'say "hi"'""")["k"], 'say "hi"')
        self.assertEqual(_subset('k: "it\'s here"')["k"], "it's here")


class LoudRefusalsTest(unittest.TestCase):
    """Outside the subset is an ERROR naming the line, never a silent
    mis-parse the shipped files would have to be lucky about."""

    def test_flow_maps_are_refused(self):
        with self.assertRaises(ValueError) as caught:
            _subset("k: {a: 1, b: 2}")
        self.assertIn("line 1", str(caught.exception))

    def test_nested_flow_lists_are_refused(self):
        with self.assertRaises(ValueError):
            _subset("k: [a, [b, c]]")

    def test_a_flow_map_at_block_level_is_refused(self):
        with self.assertRaises(ValueError):
            _subset("{a: 1}")

    def test_unparsed_content_is_named_with_its_line(self):
        with self.assertRaises(ValueError) as caught:
            _subset("k: v\n\njunk that is not yaml")
        self.assertIn("line 3", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
