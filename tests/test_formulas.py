"""format_answer's bare-LaTeX pass: formulas the model wrote with NO
delimiters reach the screen as raw ``\\frac{a}{b}`` text unless this
pass wraps them. The contract:

* a delimiter-less formula (a command with a brace argument, or a
  no-arg symbol/function) becomes \\(...\\); alone on its line it
  becomes \\[...\\] (display);
* the island grows over math glue — operators, balanced groups, single
  letter variables, math environments (& and \\\\ included) — never
  over prose, sentence punctuation, tables, blockquotes;
* code fences, inline code, URLs, already-delimited math and dollar
  amounts are opaque; doubled-backslash escape confusion (\\\\frac)
  collapses only before KNOWN LaTeX commands.
"""

from __future__ import annotations

import unittest

from lava.answer.formulas import format_answer


class BareLatexTest(unittest.TestCase):
    def test_bare_frac_in_prose_is_wrapped(self):
        self.assertEqual(
            format_answer("The fraction \\frac{a}{b} of the total."),
            "The fraction \\(\\frac{a}{b}\\) of the total.")

    def test_island_grows_over_glue_and_single_letters(self):
        self.assertEqual(
            format_answer("The area is A = \\pi r^2 and grows fast."),
            "The area is \\(A = \\pi r^2\\) and grows fast.")

    def test_sum_with_scripts_and_variable(self):
        self.assertEqual(
            format_answer("The term \\sum_{i=1}^{n} x_i matters."),
            "The term \\(\\sum_{i=1}^{n} x_i\\) matters.")

    def test_lone_symbol_is_wrapped(self):
        self.assertEqual(
            format_answer("the value of \\pi in geometry"),
            "the value of \\(\\pi\\) in geometry")

    def test_sentence_punctuation_stays_outside(self):
        self.assertEqual(
            format_answer("It equals \\frac{1}{2}."),
            "It equals \\(\\frac{1}{2}\\).")

    def test_two_islands_around_prose(self):
        self.assertEqual(
            format_answer("Ratio \\frac{x}{y}, and also \\frac{p}{q}."),
            "Ratio \\(\\frac{x}{y}\\), and also \\(\\frac{p}{q}\\).")

    def test_whole_line_is_display_math(self):
        self.assertEqual(
            format_answer("\\frac{TP}{TP + FP} = \\frac{7}{10}"),
            "\\[\\frac{TP}{TP + FP} = \\frac{7}{10}\\]")

    def test_math_environment_stays_whole(self):
        line = ("x = \\begin{cases} 1 & x > 0 \\\\ 0 & "
                "\\text{else} \\end{cases} holds.")
        self.assertEqual(
            format_answer(line),
            "\\(x = \\begin{cases} 1 & x > 0 \\\\ 0 & "
            "\\text{else} \\end{cases}\\) holds.")

    def test_prose_environment_is_untouched(self):
        line = "\\begin{itemize} \\item raw \\end{itemize}"
        self.assertEqual(format_answer(line), line)

    def test_delimited_math_is_untouched(self):
        line = "The area is \\(A = \\pi r^2\\) per the page."
        self.assertEqual(format_answer(line), line)

    def test_currency_is_untouched(self):
        self.assertEqual(
            format_answer("It costs $5 to $10 and \\frac{a}{b} is math."),
            "It costs $5 to $10 and \\(\\frac{a}{b}\\) is math.")

    def test_code_span_is_opaque(self):
        self.assertEqual(
            format_answer("Use `\\frac{a}{b}` literally."),
            "Use `\\frac{a}{b}` literally.")

    def test_url_is_opaque(self):
        self.assertEqual(
            format_answer("See https://x.test/\\frac{a}{b} page."),
            "See https://x.test/\\frac{a}{b} page.")

    def test_table_row_keeps_its_pipes(self):
        self.assertEqual(
            format_answer("| a | \\frac{a}{b} |"),
            "| a | \\(\\frac{a}{b}\\) |")

    def test_blockquote_keeps_its_marker(self):
        self.assertEqual(
            format_answer("> quoted \\frac{a}{b}"),
            "> quoted \\(\\frac{a}{b}\\)")

    def test_doubled_backslash_confusion_is_normalized(self):
        self.assertEqual(
            format_answer("The value \\\\frac{a}{b} is half."),
            "The value \\(\\frac{a}{b}\\) is half.")

    def test_windows_path_is_not_mangled(self):
        self.assertEqual(
            format_answer("The file lives at C:\\\\Users\\\\name here."),
            "The file lives at C:\\\\Users\\\\name here.")

    def test_markdown_escape_is_untouched(self):
        self.assertEqual(
            format_answer("This \\* stays and \\frac{1}{3} renders."),
            "This \\* stays and \\(\\frac{1}{3}\\) renders.")

    def test_plain_prose_is_unchanged(self):
        self.assertEqual(format_answer("no math here at all"),
                         "no math here at all")

    def test_dollar_math_still_wins(self):
        self.assertEqual(
            format_answer("The share is $\\frac{TP}{TP+FP}$ of all."),
            "The share is \\(\\frac{TP}{TP+FP}\\) of all.")


if __name__ == "__main__":
    unittest.main()
