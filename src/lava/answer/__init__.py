"""Answer shaping, shared.

``formulas`` is the one place that turns a model's ``$...$`` math into
the delimiters the browser typesets; ``citations`` is the one that
keeps an answer's reference list to the sources its markers actually
cite; ``speech`` is the same answer as the browser's spoken fallback
reads it — the markup rules applied backwards and math read as words
(the python twin of static/speech.js, pinned by the speech tests).
"""

from lava.answer.formulas import format_answer

__all__ = ["format_answer"]
