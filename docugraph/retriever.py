"""Hybrid retriever for DocuGraph: SQLite FTS5 (BM25) + TF-IDF cosine, fused with RRF.

* **Index**: chunks live in SQLite. An FTS5 virtual table (porter stemming) gives
  BM25 lexical ranking; a scikit-learn TF-IDF matrix (rebuilt lazily after any
  change) gives cosine-similarity ranking over identifier-aware tokens.
* **Incremental re-indexing**: files are skipped when their SHA-256 is unchanged;
  for changed files only chunks whose ``chunk_id`` changed are deleted/inserted;
  files that disappeared from disk are removed.
* **Fusion**: Reciprocal Rank Fusion, ``score = sum(1 / (k + rank))``, so the two
  scorers never need to be calibrated against each other.

One index covers one root directory (paths are stored relative to it).
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from docugraph.chunker import Chunk, ChunkKind, chunk_file, file_sha256, iter_files

RRF_K = 60
CANDIDATES = 50  # how many results each scorer contributes to fusion

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = ENGLISH_STOP_WORDS | {"does", "did", "doing"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id TEXT NOT NULL UNIQUE,
    path TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title, headings, body, tokenize = 'porter unicode61'
);
"""


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class IndexReport(BaseModel):
    files_added: int = 0
    files_updated: int = 0
    files_unchanged: int = 0
    files_removed: int = 0
    chunks_added: int = 0
    chunks_removed: int = 0
    chunks_kept: int = 0


class SearchHit(BaseModel):
    chunk: Chunk
    score: float  # fused RRF score
    bm25_rank: int | None = None  # 1-based; None = not in the lexical candidates
    tfidf_rank: int | None = None
    bm25_score: float | None = None  # higher = better (negated SQLite bm25())
    tfidf_score: float | None = None  # cosine similarity in [0, 1]


# --------------------------------------------------------------------------- #
# Text analysis & fusion
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; splits snake_case and camelCase; drops stop words."""
    text = _CAMEL_RE.sub(r"\1 \2", text).lower()
    return [t for t in _WORD_RE.findall(text) if t not in _STOP_WORDS and len(t) > 1]


_SUFFIXES = ("ing", "edly", "ed", "es", "s", "ly")


def stem(token: str) -> str:
    """Very light suffix stripping so 'installing' and 'installs' both become 'install'."""
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def terms(text: str) -> list[str]:
    """Stemmed content terms, used to match queries against individual sentences."""
    return [stem(t) for t in tokenize(text)]


def fts_query(query: str) -> str | None:
    """Turn free text into a safe FTS5 query: quoted tokens joined with OR."""
    tokens = list(dict.fromkeys(tokenize(query)))
    return " OR ".join(f'"{t}"' for t in tokens) if tokens else None


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion over ranked id lists (best first). Ties break by id."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def _search_text(title: str, headings: str, body: str) -> str:
    return f"{title} {title} {headings} {body}"  # title counts double


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #
class RootMismatchError(ValueError):
    """The index was built for a different root directory."""


class DocuGraphIndex:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: Any = None
        self._ids: list[int] = []
        self._stem_idf: dict[str, float] = {}
        self._max_idf = 1.0

    def close(self) -> None:
        self.db.close()

    # ---- writing ---------------------------------------------------------- #
    def index_directory(self, root: str | Path) -> IndexReport:
        root = Path(root).resolve()
        previous = self.root
        if previous is not None and previous != root.as_posix():
            raise RootMismatchError(
                f"index was built for '{previous}'; call reset() to index '{root.as_posix()}'")
        report = IndexReport()
        stored = {r["path"]: r["sha256"] for r in self.db.execute("SELECT path, sha256 FROM files")}
        seen: set[str] = set()

        with self.db:  # one transaction: all or nothing
            self.db.execute("INSERT INTO meta(key, value) VALUES('root', ?) "
                            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (root.as_posix(),))
            for path in iter_files(root):
                rel = path.relative_to(root).as_posix()
                seen.add(rel)
                digest = file_sha256(path)
                if stored.get(rel) == digest:
                    report.files_unchanged += 1
                    report.chunks_kept += self._count_chunks(rel)
                    continue
                self._sync_file(rel, digest, chunk_file(path, root=root), rel in stored, report)

            for rel in stored.keys() - seen:
                report.chunks_removed += self._delete_file(rel)
                report.files_removed += 1

        if report.files_added or report.files_updated or report.files_removed:
            self._vectorizer = None  # TF-IDF is rebuilt lazily on the next search
        return report

    @property
    def root(self) -> str | None:
        """The directory this index was built from (POSIX path), or None if never indexed."""
        row = self.db.execute("SELECT value FROM meta WHERE key='root'").fetchone()
        return row["value"] if row else None

    def reset(self) -> None:
        """Delete everything so the index can be rebuilt from a different root."""
        with self.db:
            for table in ("chunks_fts", "chunks", "files", "meta"):
                self.db.execute(f"DELETE FROM {table}")
        self._vectorizer = None

    def idf(self, term: str) -> float:
        """Corpus IDF of a stemmed term; terms the corpus never saw get the maximum IDF."""
        self._ensure_tfidf()
        return self._stem_idf.get(term, self._max_idf)

    def _count_chunks(self, path: str) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM chunks WHERE path=?", (path,)).fetchone()[0])

    def _sync_file(
        self, rel: str, digest: str, chunks: list[Chunk], existed: bool, report: IndexReport
    ) -> None:
        old = {r["chunk_id"]: r["id"] for r in
               self.db.execute("SELECT id, chunk_id FROM chunks WHERE path=?", (rel,))}
        new = {c.chunk_id: c for c in chunks}

        for chunk_id, row_id in old.items():
            if chunk_id not in new:
                self._delete_chunk(row_id)
                report.chunks_removed += 1
        for chunk_id, chunk in new.items():
            if chunk_id in old:
                report.chunks_kept += 1
            else:
                self._insert_chunk(chunk)
                report.chunks_added += 1

        self.db.execute("INSERT INTO files(path, sha256) VALUES(?, ?) "
                        "ON CONFLICT(path) DO UPDATE SET sha256=excluded.sha256", (rel, digest))
        if existed:
            report.files_updated += 1
        else:
            report.files_added += 1

    def _insert_chunk(self, c: Chunk) -> None:
        cur = self.db.execute(
            "INSERT INTO chunks(chunk_id, path, kind, title, heading_path, start_line, end_line,"
            " content_hash, text) VALUES(?,?,?,?,?,?,?,?,?)",
            (c.chunk_id, c.path, c.kind.value, c.title, json.dumps(c.heading_path),
             c.start_line, c.end_line, c.content_hash, c.text),
        )
        self.db.execute(
            "INSERT INTO chunks_fts(rowid, title, headings, body) VALUES(?,?,?,?)",
            (cur.lastrowid, c.title, " ".join(c.heading_path), c.text),
        )

    def _delete_chunk(self, row_id: int) -> None:
        self.db.execute("DELETE FROM chunks_fts WHERE rowid=?", (row_id,))
        self.db.execute("DELETE FROM chunks WHERE id=?", (row_id,))

    def _delete_file(self, rel: str) -> int:
        ids = [r["id"] for r in self.db.execute("SELECT id FROM chunks WHERE path=?", (rel,))]
        for row_id in ids:
            self._delete_chunk(row_id)
        self.db.execute("DELETE FROM files WHERE path=?", (rel,))
        return len(ids)

    # ---- reading ---------------------------------------------------------- #
    @staticmethod
    def _row_to_chunk(r: sqlite3.Row) -> Chunk:
        return Chunk(path=r["path"], kind=ChunkKind(r["kind"]), title=r["title"],
                     heading_path=json.loads(r["heading_path"]),
                     start_line=r["start_line"], end_line=r["end_line"], text=r["text"])

    def get_chunks(self, ids: list[int]) -> dict[int, Chunk]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self.db.execute(f"SELECT * FROM chunks WHERE id IN ({marks})", ids)
        return {r["id"]: self._row_to_chunk(r) for r in rows}

    # ---- rankers ---------------------------------------------------------- #
    def bm25_search(self, query: str, limit: int = CANDIDATES) -> list[tuple[int, float]]:
        """FTS5 BM25 ranking (column weights: title 4, headings 2, body 1)."""
        match = fts_query(query)
        if match is None:
            return []
        rows = self.db.execute(
            "SELECT rowid, bm25(chunks_fts, 4.0, 2.0, 1.0) AS s FROM chunks_fts "
            "WHERE chunks_fts MATCH ? ORDER BY s LIMIT ?", (match, limit))
        return [(r["rowid"], -float(r["s"])) for r in rows]  # negate: higher = better

    def _ensure_tfidf(self) -> None:
        if self._vectorizer is not None:
            return
        rows = self.db.execute("SELECT id, title, heading_path, text FROM chunks ORDER BY id").fetchall()
        self._ids = [r["id"] for r in rows]
        self._stem_idf, self._max_idf = {}, 1.0
        if not rows:
            self._vectorizer, self._matrix = TfidfVectorizer(), None
            return
        docs = [_search_text(r["title"], " ".join(json.loads(r["heading_path"])), r["text"])
                for r in rows]
        self._vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False,
                                           token_pattern=None, sublinear_tf=True)
        try:
            self._matrix = self._vectorizer.fit_transform(docs)
        except ValueError:  # every document is empty after tokenizing
            self._matrix = None
            return
        idf = self._vectorizer.idf_
        for token, i in self._vectorizer.vocabulary_.items():
            key = stem(token)
            self._stem_idf[key] = max(self._stem_idf.get(key, 0.0), float(idf[i]))
        self._max_idf = float(idf.max())

    def tfidf_search(self, query: str, limit: int = CANDIDATES) -> list[tuple[int, float]]:
        """TF-IDF cosine-similarity ranking (vectors are L2-normalised)."""
        self._ensure_tfidf()
        if self._matrix is None or not tokenize(query):
            return []
        sims = (self._matrix @ self._vectorizer.transform([query]).T).toarray().ravel()  # type: ignore[union-attr]
        order = np.argsort(-sims, kind="stable")[:limit]
        return [(self._ids[i], float(sims[i])) for i in order if sims[i] > 0]

    # ---- hybrid ----------------------------------------------------------- #
    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        bm25 = self.bm25_search(query)
        tfidf = self.tfidf_search(query)
        bm25_info = {cid: (rank, s) for rank, (cid, s) in enumerate(bm25, 1)}
        tfidf_info = {cid: (rank, s) for rank, (cid, s) in enumerate(tfidf, 1)}

        fused = rrf_fuse([[cid for cid, _ in bm25], [cid for cid, _ in tfidf]])[:top_k]
        chunks = self.get_chunks([cid for cid, _ in fused])
        hits: list[SearchHit] = []
        for cid, score in fused:
            b, t = bm25_info.get(cid), tfidf_info.get(cid)
            hits.append(SearchHit(
                chunk=chunks[cid], score=score,
                bm25_rank=b[0] if b else None, bm25_score=b[1] if b else None,
                tfidf_rank=t[0] if t else None, tfidf_score=t[1] if t else None,
            ))
        return hits

    # ---- stats ------------------------------------------------------------ #
    def stats(self) -> dict[str, Any]:
        df = pd.read_sql_query(
            "SELECT path, kind, (end_line - start_line + 1) AS n_lines, length(text) AS n_chars "
            "FROM chunks", self.db)
        if df.empty:
            return {"files": 0, "chunks": 0, "by_kind": {}, "by_extension": {},
                    "avg_chunk_lines": 0.0, "total_lines": 0, "vocabulary": 0}
        self._ensure_tfidf()
        vocab = len(self._vectorizer.vocabulary_) if self._matrix is not None else 0  # type: ignore[union-attr]
        df["ext"] = df["path"].str.rsplit(".", n=1).str[-1]
        return {
            "files": int(df["path"].nunique()),
            "chunks": int(len(df)),
            "by_kind": {k: int(v) for k, v in df["kind"].value_counts().items()},
            "by_extension": {k: int(v) for k, v in df["ext"].value_counts().items()},
            "avg_chunk_lines": round(float(df["n_lines"].mean()), 2),
            "total_lines": int(df["n_lines"].sum()),
            "vocabulary": int(vocab),
        }
