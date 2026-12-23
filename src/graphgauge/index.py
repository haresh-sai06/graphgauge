"""On-disk index: chunks and full-text search in SQLite, vectors as .npy files."""

import re
import sqlite3
from pathlib import Path

import numpy as np

from .config import Config
from .graph import Graph, extract_triples
from .ingest import Chunk, load_folder
from .llm import LLM


def build_index(llm: LLM, cfg: Config, folder: str | Path, out: str | Path, log=print) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    chunks = load_folder(folder, cfg.chunk_words)
    log(f"{len(chunks)} chunks from {folder}")

    vectors = np.stack([llm.embed(c.text)[0] for c in chunks])
    triples = []
    for i, chunk in enumerate(chunks, 1):
        triples += [(*t, chunk.id) for t in extract_triples(llm, chunk)]
        if i % 25 == 0 or i == len(chunks):
            log(f"graph: {i}/{len(chunks)} chunks, {len(triples)} triples")
    entities = sorted({t[0] for t in triples} | {t[2] for t in triples})
    entity_vectors = np.stack([llm.embed(e)[0] for e in entities]) if entities else np.zeros((0, vectors.shape[1]))

    (out / "index.db").unlink(missing_ok=True)
    db = sqlite3.connect(out / "index.db")
    with db:
        db.execute("CREATE TABLE meta (key TEXT, value TEXT)")
        db.execute("CREATE TABLE chunks (id TEXT PRIMARY KEY, doc TEXT, text TEXT)")
        db.execute("CREATE VIRTUAL TABLE fts USING fts5(id UNINDEXED, text)")
        db.execute("CREATE TABLE triples (subject TEXT, relation TEXT, object TEXT, chunk_id TEXT)")
        db.execute("INSERT INTO meta VALUES ('embed_model', ?)", (cfg.embed_model,))
        db.executemany("INSERT INTO chunks VALUES (?, ?, ?)", [(c.id, c.doc, c.text) for c in chunks])
        db.executemany("INSERT INTO fts VALUES (?, ?)", [(c.id, c.text) for c in chunks])
        db.executemany("INSERT INTO triples VALUES (?, ?, ?, ?)", triples)
    db.close()
    np.save(out / "chunks.npy", vectors)
    np.save(out / "entities.npy", entity_vectors)


class Index:
    def __init__(self, cfg: Config, path: str | Path):
        path = Path(path)
        if not (path / "index.db").is_file():
            raise FileNotFoundError(f"no index at {path}; run the index command first")
        self.db = sqlite3.connect(path / "index.db")
        built_with = self.db.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()[0]
        if built_with != cfg.embed_model:
            raise ValueError(f"index was built with {built_with}, config uses {cfg.embed_model}; rebuild it")
        rows = self.db.execute("SELECT id, doc, text FROM chunks ORDER BY rowid").fetchall()
        self.chunks = {r[0]: Chunk(id=r[0], doc=r[1], text=r[2]) for r in rows}
        self.ids = list(self.chunks)
        self.vectors = np.load(path / "chunks.npy")
        self.entity_vectors = np.load(path / "entities.npy")
        triples = self.db.execute("SELECT * FROM triples ORDER BY rowid").fetchall()
        self.graph = Graph(triples, self.ids, hub_penalty=cfg.hub_penalty)

    def vector_search(self, query_vector: np.ndarray, n: int) -> list[tuple[str, float]]:
        scores = self.vectors @ query_vector
        return [(self.ids[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:n]]

    def bm25_search(self, query: str, n: int) -> list[str]:
        # Quote each word so user text is never parsed as FTS5 query syntax.
        words = re.findall(r"\w+", query)
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)
        rows = self.db.execute("SELECT id FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?", (match, n))
        return [r[0] for r in rows]
