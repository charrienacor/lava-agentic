"""Index publication and snapshot tests.

The failure these pin down: an ask arrived while an ingest was
rewriting the index. ``manifest.json`` was published before
``chunks.json``, so a reader could see the new manifest with a missing
or truncated payload, treat the index as empty, and answer "nothing in
this chat's 11 indexed file(s) covers that." The next ask was correct
because the write had finished.

The fix is generic: payloads are written atomically first, the
manifest is the LAST file published, readers and writers share a
per-index lock, and an incomplete index is never cached. The composer
also reports the file count from the snapshot the search actually saw,
not a fresh read that may have crossed the ingest.
"""

import json
import tempfile
import threading
import unittest
from pathlib import Path

from lava.agent import compose_answer
from lava.corpus import CorpusManager
from lava.tools import build_registry, indexer
from lava.tools.registry import ToolContext, ToolResult


def _chunk(name: str, text: str) -> dict:
    return {"file": name, "anchor": "p.1", "page": 1, "text": text}


class IndexPublicationTest(unittest.TestCase):
    def test_manifest_is_published_last(self):
        with tempfile.TemporaryDirectory() as td:
            index_dir = Path(td) / "index"
            calls: list[str] = []
            original = indexer._write_json_atomic

            def record(path, payload):
                calls.append(path.name)
                original(path, payload)

            indexer._write_json_atomic = record
            try:
                indexer.Index.write(
                    index_dir,
                    [{"file": "a.txt", "chunks": 1}],
                    [_chunk("a.txt", "hello")],
                    [[0.0]],
                )
            finally:
                indexer._write_json_atomic = original

            self.assertEqual(calls[-1], "manifest.json")
            self.assertEqual(calls[:-1], [
                "chunks.json", "vectors.json", "bm25.json"])

    def test_reader_waits_for_an_inflight_write(self):
        with tempfile.TemporaryDirectory() as td:
            index_dir = Path(td) / "index"
            indexer.Index.write(
                index_dir,
                [{"file": "old.txt", "chunks": 1}],
                [_chunk("old.txt", "old")],
                [[0.0]],
            )

            original = indexer._write_json_atomic
            paused = threading.Event()
            release = threading.Event()

            def slow(path, payload):
                original(path, payload)
                if path.name == "chunks.json":
                    paused.set()
                    release.wait(5)

            indexer._write_json_atomic = slow
            writer = threading.Thread(
                target=indexer.Index.write,
                args=(index_dir,
                      [{"file": "new.txt", "chunks": 1}],
                      [_chunk("new.txt", "new")],
                      [[0.0]]),
            )
            seen: dict = {}
            errors: list[BaseException] = []
            reader_started = threading.Event()
            reader_done = threading.Event()

            def read():
                reader_started.set()
                try:
                    seen["idx"] = indexer.load_index(index_dir)
                except BaseException as exc:       # pragma: no cover - fail loud
                    errors.append(exc)
                finally:
                    reader_done.set()

            reader = threading.Thread(target=read)
            try:
                writer.start()
                self.assertTrue(paused.wait(2), "writer never paused")
                reader.start()
                self.assertTrue(reader_started.wait(2))
                # The writer holds the per-index lock: the reader must
                # not see the old manifest with the new chunks.
                self.assertFalse(reader_done.wait(0.2))
            finally:
                release.set()
                writer.join(5)
                reader.join(5)
                indexer._write_json_atomic = original

            self.assertFalse(writer.is_alive())
            self.assertFalse(reader.is_alive())
            self.assertEqual(errors, [])
            idx = seen["idx"]
            self.assertTrue(idx.complete)
            self.assertEqual([c["text"] for c in idx.chunks], ["new"])
            self.assertEqual([f["file"] for f in idx.manifest["files"]],
                             ["new.txt"])


class IncompleteIndexTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.corpus = CorpusManager(self.root / "data")
        self.ctx = ToolContext(workspace=self.root, chat_id="c1",
                               corpus=self.corpus)
        self.registry = build_registry()
        self.index_dir = self.corpus.index_dir_for("c1")
        self.index_dir.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_manifest(self):
        (self.index_dir / "manifest.json").write_text(json.dumps({
            "files": [{"file": "a.txt", "chunks": 1, "placeholders": 0}],
            "mtime": 1.0,
        }), "utf-8")

    def _write_payload(self):
        (self.index_dir / "chunks.json").write_text(json.dumps([
            _chunk("a.txt", "hello world")]), "utf-8")
        (self.index_dir / "vectors.json").write_text(
            json.dumps([[0.0]]), "utf-8")
        (self.index_dir / "bm25.json").write_text(json.dumps({
            "inverted": {"hello": [[0, 1]], "world": [[0, 1]]},
            "doc_lens": [2],
            "avg_len": 2.0,
        }), "utf-8")

    def test_incomplete_index_is_not_cached(self):
        self._write_manifest()
        first = indexer.load_index(self.index_dir)
        self.assertTrue(first.present)
        self.assertFalse(first.complete)

        # The payload lands without touching the manifest (the crash /
        # out-of-process-writer shape). The next load must retry, not
        # serve the cached empty index.
        self._write_payload()
        second = indexer.load_index(self.index_dir)
        self.assertTrue(second.complete)
        self.assertEqual([c["text"] for c in second.chunks],
                         ["hello world"])

    def test_search_reports_incomplete_instead_of_no_sources(self):
        self._write_manifest()
        res = self.registry.run(
            "local_search", {"query": "hello", "limit": 3}, self.ctx)
        self.assertFalse(res.ok)
        self.assertEqual(res.data["query"], "hello")
        self.assertIn("incomplete", res.data["error"])
        self.assertEqual(res.data["index_files"], 1)

    def test_empty_index_search_names_the_query(self):
        # No manifest at all is a real empty corpus, not a broken index.
        res = self.registry.run(
            "local_search", {"query": "total sum of squares", "limit": 3},
            self.ctx)
        self.assertTrue(res.ok)
        self.assertEqual(res.data["query"], "total sum of squares")
        self.assertEqual(res.data["hits"], [])
        self.assertEqual(res.data["index_files"], 0)

    def test_stats_keep_the_manifest_count_when_payload_is_missing(self):
        self._write_manifest()
        stats = self.corpus.stats("c1")
        self.assertEqual(stats["files"], 1)
        self.assertEqual(stats["chunks"], 0)
        self.assertFalse(stats["complete"])


class GapSnapshotTest(unittest.TestCase):
    def test_gap_uses_the_index_snapshot_the_search_saw(self):
        class FakeCorpus:
            def stats(self, chat_id):
                return {"files": 11, "chunks": 110, "placeholders": 0}

        ctx = ToolContext(workspace=Path("."), chat_id="c1",
                          corpus=FakeCorpus())
        result = ToolResult("local_search", True, {
            "query": "formula total sum squares",
            "hits": [],
            "files": [],
            "index_files": 4,
            "index_chunks": 40,
            "index_placeholders": 0,
        }, "0 hit(s)")

        answer = compose_answer(
            "formula for total sum of squares", ctx, [], None,
            {"local_search#1": result})

        self.assertEqual(answer["verdict"], "UNSUPPORTED")
        self.assertIn("4 indexed file(s)", answer["text"])
        self.assertIn("formula total sum squares", answer["text"])
        self.assertNotIn("11 indexed", answer["text"])

    def test_incomplete_index_is_not_reported_as_a_corpus_miss(self):
        class FakeCorpus:
            def stats(self, chat_id):
                return {"files": 11, "chunks": 0, "placeholders": 0,
                        "complete": False}

        ctx = ToolContext(workspace=Path("."), chat_id="c1",
                          corpus=FakeCorpus())
        result = ToolResult("local_search", False, {
            "query": "total sum of squares",
            "hits": [],
            "index_files": 11,
            "index_chunks": 0,
            "index_placeholders": 0,
            "error": "the index is incomplete — reindex this chat and try again",
        }, "index incomplete")

        answer = compose_answer(
            "formula for total sum of squares", ctx, [], None,
            {"local_search#1": result})

        self.assertIn("still being rebuilt or is incomplete", answer["text"])
        self.assertNotIn("Nothing in this chat", answer["text"])


if __name__ == "__main__":
    unittest.main()
