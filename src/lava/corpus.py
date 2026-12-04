"""Chat-scoped corpora: the server callbacks' backing store.

The web UI's contract (see lava/web/server.py): every conversation owns
an isolated corpus — per-chat ``corpus/ + index/ + inbox/`` dirs under
``data/chats/<chat_id>/`` — and ``flush_chat`` deletes the whole subtree
when the client removes a conversation. Messages without a chat_id use
the shared default scope (the CLI demo path).

This module maps those callbacks onto the toolkit's indexer
(``lava.tools.indexer.build_index``) and the format router:

* ``ingest(name, chat_id)`` — the uploaded file (already streamed to
  the chat's inbox by POST /upload) becomes corpus content: a zip
  EXPLODES into its readable members, a document lands as itself; then
  one full reindex (an ingest replaces the corpus for its files — see
  the UI's add-sources semantics).
* ``delete_source(name, chat_id)`` — one file out of the corpus dir and
  its index rows with it (the engine hot-reloads: the index cache is
  mtime-keyed).
* ``flush_chat(chat_id)`` — the whole subtree plus that chat's notes.
* ``sources(chat_id)`` — the Sources panel's truth: file summaries with
  chunk and placeholder counts.

Returned dicts are the bus events the server publishes verbatim
(``ingest_done`` / ``sources_removed`` / ``chat_flushed`` with exactly
the keys lava.js renders).
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from lava.tools import indexer
from lava.tools.readers import INDEXABLE_EXTS, explode_zip
from lava.utils import get_logger

log = get_logger("lava.corpus")


class CorpusManager:
    """Per-chat corpora + indexes under one data root.

    ``upload_root`` is the web server's upload_dir (uploads land at
    ``upload_root/<chat_id>/<file>`` — see WebServer._upload — while
    corpus content + indexes live under ``data/chats/<chat_id>/``); the
    ingest callback looks for the uploaded file exactly where the
    server put it.
    """

    def __init__(self, data_dir: Path, notes=None,
                 upload_root: Path | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.notes = notes
        self.upload_root = Path(upload_root) if upload_root \
            else self.data_dir / "inbox"

    # ------------------------------------------------------------------ #
    # path layout                                                         #
    # ------------------------------------------------------------------ #

    def root_for(self, chat_id: str | None) -> Path:
        return self.data_dir / "chats" / chat_id if chat_id else self.data_dir

    def inbox_dir_for(self, chat_id: str | None) -> Path:
        """Where the web server streamed this chat's uploads
        (``upload_dir/<chat>`` — the same place, by construction)."""
        return self.upload_root / chat_id if chat_id else self.upload_root

    def corpus_dir_for(self, chat_id: str | None) -> Path:
        return self.root_for(chat_id) / "corpus"

    def index_dir_for(self, chat_id: str | None) -> Path:
        return self.root_for(chat_id) / "index"

    # ------------------------------------------------------------------ #
    # the web server callbacks                                            #
    # ------------------------------------------------------------------ #

    def ingest(self, name: str, chat_id: str | None) -> dict:
        """One uploaded file -> corpus content -> a whole-corpus reindex.

        The upload already sits in the chat's inbox (the web server
        streams it there). A zip explodes into its readable members; a
        single document is copied in AS ITSELF (a pdf stays notes.pdf —
        never a renamed .zip wrapper; that is the add-sources dialog's
        own contract). Then the index is rebuilt over EVERYTHING in the
        chat's corpus dir — sources accumulate per chat (the Sources
        panel lists them, delete_source removes them one by one), and
        re-ingesting a file replaces just its own rows (a fresh build
        drops nothing that is still on disk). Unreadable members still
        land: as placeholder rows the panel counts and can delete.
        """
        t0 = time.monotonic()
        inbox = self.inbox_dir_for(chat_id)
        uploaded = inbox / name
        if not uploaded.is_file():
            # the CLI demo path may point at a file the operator staged
            # directly in the corpus dir or the data root
            for candidate in (self.data_dir / name,
                              self.corpus_dir_for(chat_id) / name):
                if candidate.is_file():
                    uploaded = candidate
                    break
            else:
                return {"type": "ingest_error", "file": name,
                        "message": f"uploaded file not found: {name}",
                        "chat_id": chat_id}
        corpus = self.corpus_dir_for(chat_id)
        corpus.mkdir(parents=True, exist_ok=True)
        if uploaded.suffix.lower() == ".zip":
            members = explode_zip(uploaded, corpus)
        else:
            dest = corpus / uploaded.name
            if dest.exists():                      # never overwrite
                n = 2
                while dest.exists():
                    dest = corpus / f"{uploaded.stem}-{n}{uploaded.suffix}"
                    n += 1
            shutil.copy2(uploaded, dest)
        # the whole corpus reindexes: every file still on disk keeps its
        # rows, the freshly added ones gain theirs
        files = [(p.name, p) for p in sorted(corpus.iterdir())
                 if p.is_file() and not p.name.startswith(".")
                 and p.suffix.lower() in INDEXABLE_EXTS]
        if not files:
            return {"type": "ingest_error", "file": name,
                    "message": "nothing readable in the archive "
                               "(pdf, docx, xlsx, pptx, csv, md, txt, epub, "
                               "html are indexable)",
                    "chat_id": chat_id}
        try:
            rows, chunks, vectors, stats = indexer.build_index(files, corpus)
        except InterruptedError:
            return {"type": "ingest_error", "file": name,
                    "message": "ingest interrupted", "chat_id": chat_id}
        mtime = indexer.Index.write(self.index_dir_for(chat_id), rows, chunks,
                                    vectors)
        stats["duration_s"] = round(time.monotonic() - t0, 1)
        event = {
            "type": "ingest_done",
            "file": name,
            "chunks": stats["chunks"],
            "files_ok": stats["files_ok"],
            "files_placeholder": stats["files_placeholder"],
            "duration_s": stats["duration_s"],
            # real member names: the UI replaces the provisional zip
            # entry with exactly these (see rememberUpload in lava.js)
            "sources": [r["file"] for r in rows],
            "chat_id": chat_id,
        }
        log.info("ingest %s: %d chunks from %d files (%.1fs)", name,
                 stats["chunks"], stats["files_ok"], stats["duration_s"])
        return event

    def delete_source(self, name: str, chat_id: str | None) -> dict:
        """One file out of THIS chat's corpus + index (hot-reload: the
        index cache keys on the manifest mtime, which remove_file bumps)."""
        corpus = self.corpus_dir_for(chat_id)
        target = corpus / name
        existed = target.is_file()
        if existed:
            target.unlink()
        removed = 0
        idx = indexer.load_index(self.index_dir_for(chat_id))
        if idx.chunks:
            removed = idx.remove_file(name)
        if not existed and not removed:
            return {"type": "source_delete_error", "file": name,
                    "message": f"not in this chat's corpus: {name}",
                    "chat_id": chat_id}
        log.info("source removed: %s (%d chunks)", name, removed)
        return {"type": "sources_removed", "file": name, "chunks": removed,
                "chat_id": chat_id}

    def flush_chat(self, chat_id: str) -> dict:
        """A deleted chat's whole footprint: corpus, index, uploads, notes."""
        root = self.root_for(chat_id)
        chunks = files = 0
        try:
            summary = indexer.load_index(self.index_dir_for(chat_id))
            files = len(summary.manifest.get("files", []))
            chunks = len(summary.chunks)
        except Exception:
            pass
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(self.inbox_dir_for(chat_id), ignore_errors=True)
        if self.notes is not None:
            self.notes.drop(chat_id)
        log.info("chat flushed: %s (%d files, %d chunks)", chat_id, files,
                 chunks)
        return {"type": "chat_flushed", "chat_id": chat_id, "chunks": chunks,
                "files": files}

    def sources(self, chat_id: str | None = None) -> list[dict]:
        """The Sources panel's truth for one chat's scope."""
        idx = indexer.load_index(self.index_dir_for(chat_id))
        return idx.file_summary()

    # ------------------------------------------------------------------ #
    # hello / status extras                                               #
    # ------------------------------------------------------------------ #

    def stats(self, chat_id: str | None = None) -> dict:
        idx = indexer.load_index(self.index_dir_for(chat_id))
        return idx.stats()
