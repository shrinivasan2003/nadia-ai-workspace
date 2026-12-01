"""Local knowledge base for Nadia AI (RAG).

Documents are split into overlapping chunks and stored in SQLite:
  * an FTS5 index gives fast keyword (BM25) search with zero extra models;
  * if an Ollama embedding model is installed (e.g. nomic-embed-text), chunks are also embedded
    in a background worker and searched by cosine similarity.
Results from both are merged with reciprocal-rank fusion (hybrid search).
"""

from __future__ import annotations

import queue
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
import ollama

CHUNK_CHARS = 1000
CHUNK_OVERLAP = 150
EMBED_BATCH = 32
RRF_K = 60
# Semantic-only matches below this cosine similarity are treated as unrelated (measured with
# nomic-embed-text: relevant questions score ~0.7-0.8, off-topic ones ~0.45-0.59).
MIN_SIMILARITY = 0.62
# Keyword matches are kept only if they are at least loosely related in meaning.
MIN_KEYWORD_SIMILARITY = 0.55

_WORD_RE = re.compile(r"[\w]+", re.UNICODE)
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were", "be",
    "what", "which", "who", "how", "why", "when", "where", "does", "do", "did", "this", "that",
    "with", "as", "at", "by", "it", "its", "from", "about", "me", "my", "you", "your", "can",
    "please", "tell", "give", "show", "explain", "summarize", "summarise", "i", "we", "our",
}


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split on paragraph/sentence boundaries into ~size-char chunks with overlap."""
    text = re.sub(r"[ \t]+", " ", text or "").strip()
    if not text:
        return []
    pieces = re.split(r"(?<=[.!?])\s+|\n{2,}|\n", text)
    chunks: List[str] = []
    current = ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        while len(piece) > size:  # very long run without punctuation
            head, piece = piece[:size], piece[size - overlap:]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if len(current) + len(piece) + 1 <= size:
            current = f"{current} {piece}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if current else ""
            current = f"{tail} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def _fts_query(query: str) -> str:
    words = [w.lower() for w in _WORD_RE.findall(query)]
    terms = [w for w in words if w not in _STOPWORDS and len(w) > 1] or words
    # Quote every term so user text can never be interpreted as FTS syntax.
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(terms))


def _prefixes(model: str) -> tuple[str, str]:
    # nomic-embed-text is trained with task prefixes; they noticeably improve retrieval.
    if "nomic" in model:
        return "search_document: ", "search_query: "
    return "", ""


class KnowledgeBase:
    def __init__(self, db_path: Path, embed_model_getter: Callable[[], Optional[str]],
                 logger: Callable[[str], None] = print) -> None:
        self.db_path = db_path
        self.get_embed_model = embed_model_getter
        self.log = logger
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()
        self._matrix_cache: Dict[str, Any] = {}
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._worker = threading.Thread(target=self._embed_worker, daemon=True, name="nadia-embedder")
        self._worker.start()

    # ------------------------------------------------------------------ schema
    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS docs (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    type TEXT NOT NULL,
                    text TEXT NOT NULL,
                    chars INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    embed_model TEXT,
                    embed_status TEXT NOT NULL DEFAULT 'pending'
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
                    ord INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB
                );
                CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    text, content='chunks', content_rowid='id', tokenize='porter unicode61'
                );
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
                END;
                """
            )

    # --------------------------------------------------------------- documents
    def add_document(self, doc_id: str, title: str, doc_type: str, text: str) -> int:
        """Insert or replace a document. Keyword search works immediately; embeddings follow."""
        chunks = chunk_text(text)
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self._conn.execute("DELETE FROM docs WHERE id=?", (doc_id,))
            self._conn.execute(
                "INSERT INTO docs(id,title,type,text,chars,created_at,embed_status) VALUES (?,?,?,?,?,?,?)",
                (doc_id, title, doc_type, text, len(text), time.time(), "pending" if chunks else "empty"),
            )
            self._conn.executemany(
                "INSERT INTO chunks(doc_id, ord, text) VALUES (?,?,?)",
                [(doc_id, i, c) for i, c in enumerate(chunks)],
            )
        self._matrix_cache.clear()
        if chunks:
            self._queue.put(doc_id)
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self._conn.execute("DELETE FROM docs WHERE id=?", (doc_id,))
        self._matrix_cache.clear()

    def get_documents(self, doc_ids: Iterable[str]) -> List[Dict[str, Any]]:
        ids = list(doc_ids)
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id,title,type,text,chars FROM docs WHERE id IN ({marks})", ids
            ).fetchall()
        return [dict(r) for r in rows]

    def doc_status(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT d.id, d.chars, d.embed_status, d.embed_model, COUNT(c.id) AS chunks "
                "FROM docs d LEFT JOIN chunks c ON c.doc_id=d.id GROUP BY d.id"
            ).fetchall()
        return {r["id"]: dict(r) for r in rows}

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            docs = self._conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            embedded = self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL"
            ).fetchone()[0]
        return {
            "documents": docs,
            "chunks": chunks,
            "embedded_chunks": embedded,
            "embed_model": self.get_embed_model(),
            "pending": self._queue.qsize(),
        }

    def reembed_all(self) -> int:
        with self._lock, self._conn:
            self._conn.execute("UPDATE chunks SET embedding=NULL")
            self._conn.execute("UPDATE docs SET embed_status='pending', embed_model=NULL")
            ids = [r[0] for r in self._conn.execute("SELECT id FROM docs").fetchall()]
        self._matrix_cache.clear()
        for i in ids:
            self._queue.put(i)
        return len(ids)

    def queue_missing(self) -> None:
        """Queue documents whose embeddings are missing or were made with another model."""
        model = self.get_embed_model()
        if not model:
            return
        with self._lock:
            ids = [r[0] for r in self._conn.execute(
                "SELECT id FROM docs WHERE embed_status!='empty' AND (embed_model IS NULL OR embed_model!=?)",
                (model,),
            ).fetchall()]
        for i in ids:
            self._queue.put(i)

    # -------------------------------------------------------------- embeddings
    def _embed(self, model: str, texts: List[str]) -> np.ndarray:
        resp = ollama.embed(model=model, input=texts, keep_alive="10m")
        vecs = np.asarray(getattr(resp, "embeddings", None) or resp["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    def _embed_worker(self) -> None:
        while True:
            doc_id = self._queue.get()
            model = self.get_embed_model()
            if not model:
                continue
            try:
                with self._lock:
                    rows = self._conn.execute(
                        "SELECT id, text FROM chunks WHERE doc_id=? ORDER BY ord", (doc_id,)
                    ).fetchall()
                if not rows:
                    continue
                doc_prefix, _ = _prefixes(model)
                for start in range(0, len(rows), EMBED_BATCH):
                    batch = rows[start:start + EMBED_BATCH]
                    vecs = self._embed(model, [doc_prefix + r["text"] for r in batch])
                    with self._lock, self._conn:
                        self._conn.executemany(
                            "UPDATE chunks SET embedding=? WHERE id=?",
                            [(vecs[i].tobytes(), batch[i]["id"]) for i in range(len(batch))],
                        )
                with self._lock, self._conn:
                    self._conn.execute(
                        "UPDATE docs SET embed_status='ready', embed_model=? WHERE id=?", (model, doc_id)
                    )
                self._matrix_cache.clear()
            except Exception as exc:
                self.log(f"Embedding failed for {doc_id}: {exc}")
                with self._lock, self._conn:
                    self._conn.execute("UPDATE docs SET embed_status='error' WHERE id=?", (doc_id,))

    def _vector_matrix(self, model: str):
        cached = self._matrix_cache.get(model)
        if cached is not None:
            return cached
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id, c.doc_id, c.embedding FROM chunks c JOIN docs d ON d.id=c.doc_id "
                "WHERE c.embedding IS NOT NULL AND d.embed_model=?", (model,)
            ).fetchall()
        if not rows:
            result = (np.zeros((0, 1), dtype=np.float32), [], [])
        else:
            result = (
                np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]),
                [r["id"] for r in rows],
                [r["doc_id"] for r in rows],
            )
        self._matrix_cache[model] = result
        return result

    # ------------------------------------------------------------------ search
    def search(self, query: str, doc_ids: Optional[List[str]] = None, k: int = 6) -> List[Dict[str, Any]]:
        t0 = time.perf_counter()
        scope = set(doc_ids) if doc_ids else None
        ranked: Dict[int, float] = {}
        method = []

        # 1) Keyword / BM25
        fts = _fts_query(query)
        if fts:
            sql = (
                "SELECT c.id FROM chunks_fts f JOIN chunks c ON c.id=f.rowid "
                "WHERE chunks_fts MATCH ? "
            )
            params: List[Any] = [fts]
            if scope:
                sql += f"AND c.doc_id IN ({','.join('?' * len(scope))}) "
                params += list(scope)
            sql += "ORDER BY bm25(chunks_fts) LIMIT 30"
            try:
                with self._lock:
                    ids = [r[0] for r in self._conn.execute(sql, params).fetchall()]
                for rank, cid in enumerate(ids):
                    ranked[cid] = ranked.get(cid, 0.0) + 1.0 / (RRF_K + rank)
                method.append("keyword")
            except sqlite3.OperationalError:
                pass

        # 2) Semantic
        model = self.get_embed_model()
        if model:
            matrix, ids, owners = self._vector_matrix(model)
            if len(ids):
                try:
                    _, q_prefix = _prefixes(model)
                    qv = self._embed(model, [q_prefix + query])[0]
                    sims = matrix @ qv
                    sim_by_chunk = {ids[i]: float(sims[i]) for i in range(len(ids))}
                    for cid in [c for c in ranked if sim_by_chunk.get(c, 1.0) < MIN_KEYWORD_SIMILARITY]:
                        ranked.pop(cid)
                    order = np.argsort(-sims)
                    rank = 0
                    for idx in order:
                        if sims[idx] < MIN_SIMILARITY:
                            break
                        if scope and owners[idx] not in scope:
                            continue
                        cid = ids[idx]
                        ranked[cid] = ranked.get(cid, 0.0) + 1.0 / (RRF_K + rank)
                        rank += 1
                        if rank >= 30:
                            break
                    method.append("semantic")
                except Exception as exc:
                    self.log(f"Semantic search skipped: {exc}")

        top = sorted(ranked.items(), key=lambda kv: kv[1], reverse=True)[:k]
        if not top:
            return []
        marks = ",".join("?" * len(top))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT c.id, c.doc_id, c.ord, c.text, d.title, d.type FROM chunks c "
                f"JOIN docs d ON d.id=c.doc_id WHERE c.id IN ({marks})",
                [cid for cid, _ in top],
            ).fetchall()
        by_id = {r["id"]: dict(r) for r in rows}
        elapsed = (time.perf_counter() - t0) * 1000
        results = []
        for cid, score in top:
            if cid in by_id:
                item = by_id[cid]
                item["score"] = round(score, 5)
                item["method"] = "+".join(method)
                item["search_ms"] = round(elapsed, 1)
                results.append(item)
        return results
