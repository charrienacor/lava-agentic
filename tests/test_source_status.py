"""The Sources panel's truth for an image: ready, not "unreadable".

An image is deliberately a placeholder in the text index — the vision
model reads the file on demand (readers.extract_sections returns the
"not text-extractable" note). The panel's old failure heuristic treated
that placeholder as a corrupt document and painted an X over a
successfully processed image. ``file_summary`` now carries ``kind`` so
the page can tell an image placeholder (a success) from an unreadable
document (the real X).
"""

import tempfile
import unittest
from pathlib import Path

from lava.corpus import CorpusManager

# 1x1 PNG — enough for the corpus pipeline, which never decodes it (the
# vision path opens the original file later, on demand)
PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
       b"\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
       b"\x00\x00\x00\rIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01"
       b"\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82")


class SourceSummaryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "data"
        self.inbox = self.data / "inbox" / "c1"
        self.inbox.mkdir(parents=True)
        self.corpus = CorpusManager(self.data)

    def tearDown(self):
        self.tmp.cleanup()

    def _ingest(self, name: str):
        event = self.corpus.ingest(name, "c1")
        self.assertEqual(event["type"], "ingest_done", event)
        return next(row for row in self.corpus.sources("c1")
                    if row["file"] == name)

    def test_an_image_reports_its_kind_with_its_placeholder(self):
        (self.inbox / "chart.png").write_bytes(PNG)
        row = self._ingest("chart.png")
        self.assertEqual(row["kind"], "png")
        self.assertEqual(row["placeholders"], 1)
        self.assertEqual(row["chunks"], 0)

    def test_a_text_file_still_reports_its_own_kind(self):
        (self.inbox / "notes.md").write_text("# notes\n\nhello",
                                             encoding="utf-8")
        row = self._ingest("notes.md")
        self.assertEqual(row["kind"], "md")
        self.assertEqual(row["placeholders"], 0)


if __name__ == "__main__":
    unittest.main()
