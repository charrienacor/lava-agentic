"""Internal documents: index_documents and local_search.

The workhorse pair: index_documents ingests/reindexes local files into
the search index; local_search is BM25 + dense retrieval over the
in-house corpus. One index per chat scope (the web UI's chat-scoped corpora, see
lava/web/server.py), persisted under ``index/``:

    manifest.json    files, per-file chunk/placeholder counts, mtimes
    chunks.json      every chunk: {id, file, anchor, text, page}
    bm25.json        inverted index + corpus stats
    vectors.json     chunk vectors (the "dense" side)

The dense side, without an embedding API: deterministic hashed
embeddings — tokens and character bigrams hash into a fixed 512-dim
vector with sign hashing, TF-weighted and L2-normalised, cosine-scored
at query time. It is not a transformer, and it does not pretend to be:
same vocabulary, stemming-light normalisation, and it runs offline on a
Pi with zero dependencies. Hybrid fusion is reciprocal-rank fusion
(k=60) — the standard rank-level merge that neither BM25 nor cosine
dominates.

REINDEX semantics ("ingest/reindex"): one ingest REPLACES the corpus's
content for its files — index_documents(path=None) rebuilds everything
under the corpus dir; a single file reindex prunes its stale chunks
first. Placeholders (unreadable members) index as a one-line note chunk
so they are findable and deletable, counted separately (the events the
UI renders carry files_placeholder).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from pathlib import Path

from lava.defaults import MAX_FILE_CHARS
from lava.tools.registry import Param, Tool, ToolContext, ToolResult
from lava.tools import readers
from lava.utils import get_logger

log = get_logger("lava.tools.index")

_CHUNK_CHARS = 900          # ~a few paragraphs: enough context, many anchors
_CHUNK_OVERLAP = 120
_BM25_K1 = 1.5
_BM25_B = 0.75
_VOCAB_DIM = 512
_RRF_K = 60
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# index caches, per corpus dir: mtime-checked so an ingest elsewhere
# invalidates (multiple chats share the process, each with its own dir)
_LOCK = threading.Lock()
_CACHES: dict[str, tuple[float, "Index"]] = {}
# one I/O lock per index dir: a reader must never observe the manifest
# from one build with the chunks/vectors from another (or a half-written
# payload). Re-entrant because load_index holds it while Index._read runs.
_INDEX_LOCKS: dict[str, threading.RLock] = {}


def _index_key(index_dir: Path) -> str:
    """Stable cache/lock key: the same dir under a relative and an
    absolute spelling must not get two caches or two locks."""
    return str(Path(index_dir).absolute())


def _index_lock(index_dir: Path) -> threading.RLock:
    key = _index_key(index_dir)
    with _LOCK:
        lock = _INDEX_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _INDEX_LOCKS[key] = lock
        return lock


def _write_json_atomic(path: Path, payload) -> None:
    """Write JSON beside the target, then rename it into place.

    ``os.replace`` is atomic, so a concurrent reader sees either the old
    file or the new one — never a truncated JSON document. The temp name
    is per-process/per-thread so two writers can never share it.
    """
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


# --------------------------------------------------------------------------- #
# tokenising + hashed embeddings                                              #
# --------------------------------------------------------------------------- #

def _tokens(text: str) -> list[str]:
    """Lowercase word tokens + light stemming (plural 's' and 'ing'/
    'ed' tails), so 'shipping' matches 'ship' without a stemmer dep."""
    out: list[str] = []
    for tok in _TOKEN_RE.findall((text or "").lower()):
        out.append(tok)
        for tail in ("ing", "ies", "es", "s"):
            if len(tok) > len(tail) + 2 and tok.endswith(tail):
                out.append(tok[: -len(tail)])
                break
    return out


def _hash_dim(token: str) -> tuple[int, int]:
    """Stable (bucket, sign) for a token: blake2b digest — deterministic
    across processes and restarts, unlike Python's salted hash()."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % _VOCAB_DIM, 1 if value >> 63 & 1 else -1


def embed(text: str) -> list[float]:
    """A unit-length bag-of-features vector: tokens + character bigrams
    hashed into _VOCAB_DIM with sign, TF-weighted 1+log(tf)."""
    vec = [0.0] * _VOCAB_DIM
    feats = _tokens(text)
    feats += [w[i:i + 2] for w in _TOKEN_RE.findall((text or "").lower())
              for i in range(len(w) - 1)]
    counts: dict[str, int] = {}
    for f in feats:
        counts[f] = counts.get(f, 0) + 1
    for feat, tf in counts.items():
        bucket, sign = _hash_dim(feat)
        vec[bucket] += sign * (1.0 + math.log(tf))
    norm = math.sqrt(sum(v * v for v in vec))
    if norm:
        vec = [v / norm for v in vec]
    return vec


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# --------------------------------------------------------------------------- #
# chunking                                                                     #
# --------------------------------------------------------------------------- #

def chunk_text(text: str, chunk_chars: int = _CHUNK_CHARS,
               overlap: int = _CHUNK_OVERLAP) -> list[str]:
    """Paragraph-boundary chunks with overlap; a hard cut when a single
    paragraph overruns (a wall of text still chunks, mid-word never)."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        window = text[start:start + chunk_chars]
        if start + chunk_chars < len(text):
            cut = window.rfind("\n\n")
            if cut < chunk_chars // 2:
                cut = window.rfind("\n")
            if cut < chunk_chars // 2:
                cut = window.rfind(". ")
            if cut < chunk_chars // 2:
                cut = chunk_chars - 1
            window = window[:cut + 1]
        chunk = window.strip()
        if chunk:
            chunks.append(chunk)
        start += max(1, len(window) - overlap)
    return chunks


# --------------------------------------------------------------------------- #
# the index                                                                    #
# --------------------------------------------------------------------------- #

class Index:
    """One chat scope's corpus: files, chunks, BM25 stats, vectors.

    ``load(dir, mtime)`` re-reads from disk only when the manifest moved
    (the ingest that wrote it bumped the mtime); search keeps working
    while another chat's ingest runs, per-chat dir + lock on write.
    """

    def __init__(self, chunk_dir: Path) -> None:
        self.dir = chunk_dir
        self.manifest: dict = {"files": [], "mtime": 0.0}
        self.chunks: list[dict] = []
        self.inverted: dict[str, list[int]] = {}
        self.doc_lens: list[int] = []
        self.avg_len: float = 1.0
        self.n_docs: int = 0
        self.vectors: list[list[float]] = []
        # present: manifest.json exists; complete: its payload is there
        # too and consistent. A missing manifest is a valid empty index;
        # a present-but-incomplete one must not masquerade as empty.
        self.present = False
        self.complete = True
        self._read()

    def _reset(self, *, present: bool = False, complete: bool = True) -> None:
        self.manifest = {"files": [], "mtime": 0.0}
        self._reset_payload(present=present, complete=complete)

    def _reset_payload(self, *, present: bool, complete: bool) -> None:
        self.chunks = []
        self.inverted = {}
        self.doc_lens = []
        self.avg_len = 1.0
        self.n_docs = 0
        self.vectors = []
        self.present = present
        self.complete = complete

    def _read(self) -> None:
        with _index_lock(self.dir):
            try:
                manifest_text = (self.dir / "manifest.json").read_text("utf-8")
            except FileNotFoundError:
                self._reset()
                return
            except OSError:
                self._reset(present=True, complete=False)
                return
            try:
                manifest = json.loads(manifest_text)
            except ValueError:
                self._reset(present=True, complete=False)
                return
            if not isinstance(manifest, dict) or \
                    not isinstance(manifest.get("files"), list) or \
                    any(not isinstance(f, dict) or "file" not in f
                        for f in manifest["files"]):
                self._reset(present=True, complete=False)
                return
            try:
                chunks = json.loads(
                    (self.dir / "chunks.json").read_text("utf-8"))
                vectors = json.loads(
                    (self.dir / "vectors.json").read_text("utf-8"))
                bm25 = json.loads(
                    (self.dir / "bm25.json").read_text("utf-8"))
                inverted = bm25["inverted"]
                doc_lens = bm25["doc_lens"]
                avg_len = bm25.get("avg_len", 1.0)
            except (OSError, ValueError, KeyError, TypeError):
                # keep the manifest's file count: "the index is being
                # rebuilt" is honest; "there are no sources" is not.
                self.manifest = manifest
                self._reset_payload(present=True, complete=False)
                return
            if not isinstance(chunks, list) or not isinstance(vectors, list) \
                    or not isinstance(doc_lens, list) \
                    or not isinstance(inverted, dict) \
                    or not isinstance(avg_len, (int, float)) \
                    or len(vectors) != len(chunks) \
                    or len(doc_lens) != len(chunks) \
                    or any(not isinstance(v, list) for v in vectors) \
                    or any(not isinstance(n, (int, float)) for n in doc_lens) \
                    or any(not isinstance(c, dict) or "file" not in c
                           or "text" not in c for c in chunks):
                self.manifest = manifest
                self._reset_payload(present=True, complete=False)
                return
            self.manifest = manifest
            self.chunks = chunks
            self.vectors = vectors
            self.inverted = inverted
            self.doc_lens = doc_lens
            self.avg_len = float(avg_len)
            self.n_docs = len(doc_lens)
            self.present = True
            self.complete = True

    @staticmethod
    def write(dir_path: Path, files: list[dict], chunks: list[dict],
              vectors: list[list[float]]) -> float:
        """Persist an index; returns the manifest mtime the cache keys on.
        Postings carry per-chunk term frequency ([i, tf] pairs) — BM25's
        tf side needs the DOCUMENT's counts, not the query's.

        Publication order matters: payloads first, manifest LAST. The
        manifest is the commit marker the reader/cache keys on, so a
        reader either sees the previous complete build or the new one —
        never a manifest pointing at missing/truncated chunks."""
        inverted: dict[str, list[list[int]]] = {}
        doc_lens: list[int] = []
        for i, chunk in enumerate(chunks):
            toks = _tokens(chunk["text"])
            doc_lens.append(len(toks))
            counts: dict[str, int] = {}
            for tok in toks:
                counts[tok] = counts.get(tok, 0) + 1
            for tok, tf in counts.items():
                inverted.setdefault(tok, []).append([i, tf])
        avg_len = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
        with _index_lock(dir_path):
            dir_path.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(dir_path / "chunks.json", chunks)
            _write_json_atomic(dir_path / "vectors.json", vectors)
            _write_json_atomic(dir_path / "bm25.json", {
                "inverted": inverted, "doc_lens": doc_lens,
                "avg_len": avg_len})
            mtime = time.time()
            _write_json_atomic(
                dir_path / "manifest.json", {"files": files, "mtime": mtime})
            # The mtime usually invalidates the cache; dropping the entry
            # also covers coarse filesystem timestamps and keeps a reader
            # from pinning the previous build after a same-tick write.
            with _LOCK:
                _CACHES.pop(_index_key(dir_path), None)
        return mtime

    # -- retrieval ----------------------------------------------------- #

    def file_summary(self) -> list[dict]:
        # `kind` rides along: the Sources panel keys the row's icon and
        # its ready/failed state off the FORMAT (an image indexes as a
        # deliberate placeholder — the vision model reads it on demand —
        # so "placeholders=1" is not a failure for it, unlike a corrupt
        # document)
        return [{"file": f["file"], "chunks": f.get("chunks", 0),
                 "placeholders": f.get("placeholders", 0),
                 "kind": f.get("kind", "")}
                for f in self.manifest.get("files", [])]

    def stats(self) -> dict:
        files = self.manifest.get("files", [])
        return {
            "files": len(files),
            "chunks": len(self.chunks),
            "placeholders": sum(int(f.get("placeholders") or 0)
                                for f in files),
            "chars": sum(len(c.get("text", "")) for c in self.chunks),
            # false means the manifest exists but its payload is missing
            # or inconsistent: a reader must not call that "no sources"
            "complete": self.complete,
        }

    def bm25_search(self, query: str, limit: int) -> list[tuple[int, float]]:
        """Standard Okapi BM25 over the postings (per-chunk tf inside)."""
        q_tokens = _tokens(query)
        scores: dict[int, float] = {}
        for tok in set(q_tokens):
            postings = self.inverted.get(tok)
            if not postings:
                continue
            idf = math.log(1 + (self.n_docs - len(postings) + 0.5) /
                           (len(postings) + 0.5)) if self.n_docs else 0.0
            for i, tf in postings:
                if i >= self.n_docs:
                    continue
                dl = self.doc_lens[i]
                denom = tf + _BM25_K1 * (1 - _BM25_B +
                                         _BM25_B * dl / (self.avg_len or 1.0))
                scores[i] = scores.get(i, 0.0) + \
                    idf * (tf * (_BM25_K1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:limit]
        return ranked

    def dense_search(self, query: str, limit: int) -> list[tuple[int, float]]:
        if not self.vectors:
            return []
        qv = embed(query)
        scored = [(i, _cosine(qv, v)) for i, v in enumerate(self.vectors)]
        scored = [(i, s) for i, s in scored if s > 0.0]
        scored.sort(key=lambda t: -t[1])
        return scored[:limit]

    def hybrid_search(self, query: str, limit: int = 6) -> list[dict]:
        """BM25 + dense, fused by reciprocal rank — the plan's "hybrid
        (BM25 + embeddings) retrieval"."""
        bm = self.bm25_search(query, limit * 3)
        dn = self.dense_search(query, limit * 3)
        rrf: dict[int, float] = {}
        for rank, (i, _s) in enumerate(bm):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (_RRF_K + rank + 1)
        for rank, (i, _s) in enumerate(dn):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (_RRF_K + rank + 1)
        top = sorted(rrf.items(), key=lambda kv: -kv[1])[:limit]
        bm_score = dict(bm)
        dn_score = dict(dn)
        hits: list[dict] = []
        for i, fused in top:
            if i >= len(self.chunks):
                continue
            chunk = self.chunks[i]
            hits.append({
                "chunk_id": i,
                "file": chunk["file"],
                "anchor": chunk.get("anchor", ""),
                "citation": _citation(chunk),
                "score": round(fused, 4),
                "bm25": round(bm_score.get(i, 0.0), 3),
                "dense": round(dn_score.get(i, 0.0), 3),
                "text": chunk["text"],
            })
        return hits

    def remove_file(self, name: str) -> int:
        """Drop one file's chunks + manifest row; returns removed count."""
        keep_chunks = [c for c in self.chunks if c["file"] != name]
        removed = len(self.chunks) - len(keep_chunks)
        kept_files = [f for f in self.manifest.get("files", [])
                      if f["file"] != name]
        vectors = [self.vectors[i] for i, c in enumerate(self.chunks)
                   if c["file"] != name] if self.vectors else []
        mtime = Index.write(self.dir, kept_files, keep_chunks, vectors)
        self._read()
        return removed


def _citation(chunk: dict) -> str:
    """What the answer's citation list renders: file + page/anchor."""
    file = chunk.get("file", "")
    anchor = (chunk.get("anchor") or "").strip()
    if not anchor:
        return file
    return f"{file} {anchor}"


def load_index(index_dir: Path) -> Index:
    """Index for one index dir, cached until its manifest moves
    (an ingest/delete bumps the mtime: hot-reload by cache miss).

    The per-dir lock spans the manifest stat, the cache check and the
    read, so a writer cannot publish between them. An incomplete index
    is returned but NEVER cached: the next call retries, which is what
    lets a reader recover from a crash or a writer outside this process.
    """
    with _index_lock(index_dir):
        try:
            mtime = (index_dir / "manifest.json").stat().st_mtime
        except OSError:
            mtime = -1.0
        key = _index_key(index_dir)
        with _LOCK:
            cached = _CACHES.get(key)
            if cached and cached[0] == mtime:
                return cached[1]
        idx = Index(index_dir)
        with _LOCK:
            if idx.complete:
                _CACHES[key] = (mtime, idx)
            else:
                _CACHES.pop(key, None)
        return idx


# The old private spelling is kept for callers/tests that imported it;
# new code should use load_index.
_load_index = load_index


def corpus_vocabulary(ctx) -> set[str]:
    """Titles and headings, tokenized — question decomposer's anchor
    signal (lava.decompose.anchor_terms).

    A question word that appears in a document's title or heading is
    the corpus's own sense of it — the strongest disambiguation signal
    a $0 assistant has (no embeddings API, no semantics: exact forms).
    Degrades to an empty set (nothing indexed, index unreadable, no
    corpus wired): anchoring keeps the question's own words then.
    """
    try:
        _corpus_dir, idx_dir = _corpus_dirs(ctx)
        idx = load_index(idx_dir)
        vocab: set[str] = set()
        for row in idx.manifest.get("files", []):
            vocab.update(_tokens(str(row.get("file", ""))))
        for chunk in idx.chunks:
            vocab.update(_tokens(str(chunk.get("file", ""))))
            vocab.update(_tokens(str(chunk.get("anchor") or "")))
        return vocab
    except Exception:
        return set()


def corpus_terms(ctx) -> set[str]:
    """Every term the chat's index actually contains — the inverted
    index's own keys, the triage signal for "is this ask about the
    in-house corpus at all" (lava.agent's Gate 1: internal facts stay
    in the corpus, web markers or not). Broader than
    ``corpus_vocabulary`` on purpose: anchoring wants the corpus's own
    FORMS (titles and headings), triage wants the corpus's SUBJECTS
    (the whole body text). Degrades to an empty set (nothing indexed,
    no corpus wired): nothing is internal then."""
    try:
        _corpus_dir, idx_dir = _corpus_dirs(ctx)
        return set(load_index(idx_dir).inverted)
    except Exception:
        return set()


# --------------------------------------------------------------------------- #
# the ingest engine (shared by the tool and the corpus manager)                 #
# --------------------------------------------------------------------------- #

def build_index(files: list[tuple[str, Path]], corpus_dir: Path,
                *, cancel=None) -> tuple[list[dict], list[dict], list[list[float]], dict]:
    """Extract + chunk + embed files -> (manifest rows, chunks, vectors,
    stats). One unreadable file lands as a placeholder row — never a
    failed ingest (the UI's files_placeholder count comes from here)."""
    rows: list[dict] = []
    chunks: list[dict] = []
    vectors: list[list[float]] = []
    files_ok = files_placeholder = 0
    for name, path in sorted(files, key=lambda t: t[0]):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("ingest interrupted")
        ext = Path(path).suffix.lower()
        sections = readers.extract_sections(path)
        if sections.placeholder:
            files_placeholder += 1
            note = (f"{name}: {sections.placeholder}")
            chunks.append({"file": name, "anchor": "", "page": None,
                           "text": note})
            vectors.append(embed(note))
            rows.append({"file": name, "chunks": 0, "placeholders": 1,
                         "kind": ext.lstrip(".") or "unknown"})
            continue
        files_ok += 1
        file_chunk_count = 0
        for anchor, text in sections.sections:
            for i, piece in enumerate(chunk_text(text)):
                chunks.append({
                    "file": name, "anchor": anchor,
                    "page": int(anchor[2:]) if re.fullmatch(r"p\.\d+", anchor)
                    else None,
                    "text": piece,
                })
                vectors.append(embed(piece))
                file_chunk_count += 1
        rows.append({"file": name, "chunks": file_chunk_count,
                     "placeholders": 0, "kind": sections.kind or "text"})
    stats = {"files_ok": files_ok, "files_placeholder": files_placeholder,
             "chunks": len(chunks), "duration_s": 0.0}
    return rows, chunks, vectors, stats


# --------------------------------------------------------------------------- #
# tools                                                                        #
# --------------------------------------------------------------------------- #

def _corpus_dirs(ctx: ToolContext) -> tuple[Path, Path]:
    """(corpus, index) dir for THIS turn's chat scope — the corpus
    manager owns the layout (chats/<id>/corpus + chats/<id>/index), the
    tools just ask; never trust client input for a path."""
    corpus = getattr(ctx, "corpus", None)
    if corpus is not None and hasattr(corpus, "corpus_dir_for"):
        scope = ctx.chat_id or None
        return corpus.corpus_dir_for(scope), corpus.index_dir_for(scope)
    raise ValueError("no corpus wired on this instance")


def _run_index_documents(args: dict, ctx: ToolContext) -> ToolResult:
    """index_documents(path=None) -> reindex everything under the chat's
    corpus dir, or just the named file(s) it names."""
    corpus_dir, idx_dir = _corpus_dirs(ctx)
    if not corpus_dir.exists():
        return ToolResult("index_documents", True,
                          {"files": 0, "chunks": 0, "files_placeholder": 0,
                           "note": "no corpus yet — add sources first"},
                          summary="nothing indexed yet")
    t0 = time.monotonic()
    target = args["path"]
    if target:
        files: list[tuple[str, Path]] = []
        for name in [n.strip() for n in target.split(",") if n.strip()]:
            p = Path(name)
            if not p.is_absolute():
                p = corpus_dir / p.name
            if not p.is_file():
                return ToolResult("index_documents", False,
                                  {"error": f"not in corpus: {name}"},
                                  f"not in corpus: {name}")
            files.append((p.name, p))
    else:
        files = [(p.name, p) for p in sorted(corpus_dir.iterdir())
                 if p.is_file() and not p.name.startswith(".")]
    try:
        rows, chunks, vectors, stats = build_index(files, corpus_dir,
                                                    cancel=ctx.cancel)
    except InterruptedError:
        return ToolResult("index_documents", False,
                          {"error": "interrupted"}, "interrupted")
    _purge_missing(idx_dir, rows)
    stats["duration_s"] = round(time.monotonic() - t0, 2)
    stats["sources"] = [r["file"] for r in rows]
    stats["manifest"] = rows
    return ToolResult("index_documents", True, stats,
                      summary=f"indexed {stats['files_ok']} file(s), "
                              f"{stats['chunks']} chunks")


def _purge_missing(idx_dir: Path, rows: list[dict]) -> None:
    """A reindex that dropped files must also drop their stale index
    rows (an ingest REPLACES the corpus — see web/server.py)."""
    try:
        old = json.loads((idx_dir / "manifest.json").read_text("utf-8"))
    except (OSError, ValueError):
        return
    live = {r["file"] for r in rows}
    dropped = [f["file"] for f in old.get("files", []) if f["file"] not in live]
    if not dropped:
        return
    idx = Index(idx_dir)
    for name in dropped:
        idx.remove_file(name)


def _run_local_search(args: dict, ctx: ToolContext) -> ToolResult:
    _corpus_dir, idx_dir = _corpus_dirs(ctx)
    query = str(args["query"]).strip()
    if not query:
        return ToolResult("local_search", False, {"error": "empty query"},
                          "empty query")
    idx = load_index(idx_dir)
    manifest_files = idx.manifest.get("files", [])
    index_stats = {
        "index_files": len(manifest_files),
        "index_chunks": len(idx.chunks),
        "index_placeholders": sum(int(f.get("placeholders") or 0)
                                  for f in manifest_files),
    }
    if idx.present and not idx.complete:
        # The manifest is there but its payload is not. Never report
        # this as "no sources" — that is a false negative about the
        # corpus, not a real empty result.
        return ToolResult("local_search", False,
                          {"query": query, **index_stats,
                           "error": "the index is incomplete — reindex "
                                    "this chat and try again"},
                          summary="index incomplete")
    if not idx.chunks:
        note = ("no indexed sources in this chat yet — add sources first"
                if not manifest_files
                else "the index has no searchable chunks yet — reindex "
                     "the sources")
        return ToolResult("local_search", True,
                          {"query": query, "hits": [], "files": [],
                           **index_stats, "note": note},
                          summary="no indexed sources yet")
    hits = idx.hybrid_search(query, limit=int(args["limit"]))
    file_filter = args["file"]
    if file_filter:
        hits = [h for h in hits if h["file"] == file_filter]
    # the hit's text goes out WHOLE: chunks are ~900 chars by
    # construction (chunk_text), and a hard 400-char cut truncated the
    # sentence carrying the answer mid-word — the composer composes
    # from these, so a cut hit is a specific answer made vague. The
    # observation render caps itself (result_read pages the rest).
    out = [dict(h) for h in hits]
    return ToolResult("local_search", True,
                      {"query": query, "hits": out,
                       "files": sorted({h["file"] for h in hits}),
                       **index_stats},
                      summary=f"{len(out)} hit(s) across "
                              f"{len({h['file'] for h in out})} file(s)")


def register(registry) -> None:
    registry.register(Tool(
        "index_documents", "ingest/reindex local files into the chat's "
        "search index (pdf, md, txt, csv, docx, xlsx, pptx, epub, html)", [
            Param("path", "string", False, None,
                  "file name(s) to reindex (default: everything)"),
        ], _run_index_documents, group="documents"))
    registry.register(Tool(
        "local_search", "BM25 + dense (hashed-embedding) hybrid retrieval "
        "over the indexed corpus", [
            Param("query", "string", True, None, "what to look for"),
            Param("limit", "integer", False, 6, "max hits"),
            Param("file", "string", False, None,
                  "restrict to one source file"),
        ], _run_local_search, group="documents"))
