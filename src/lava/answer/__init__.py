"""Answer shaping shared by the text and voice paths.

``formulas`` is the one place that turns a model's ``$...$`` math into
the delimiters the browser typesets; ``citations`` is the one that
keeps an answer's reference list to the sources its markers actually
cite.
"""

from lava.answer.formulas import format_answer

__all__ = ["format_answer"]
