"""Incremental hybrid index: BM25 (inverted index) + dense vectors, kept in sync with the store.

Postings change daily, so everything here is incremental:
  * `sync()` diffs content hashes -> only new/changed jobs are re-embedded (embeddings are cached
    in SQLite and survive restarts); expired jobs are removed from both indexes.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .embeddings import Embedder
from .models import Job
from .store import Store
from .text import tokenize


class BM25:
    def __init__(self, k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.doc_len: dict[str, int] = {}
        self.doc_terms: dict[str, list[str]] = {}

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self.doc_len:
            self.remove(doc_id)
        toks = tokenize(text)
        self.doc_len[doc_id] = len(toks)
        counts: dict[str, int] = defaultdict(int)
        for t in toks:
            counts[t] += 1
        for t, c in counts.items():
            self.postings[t][doc_id] = c
        self.doc_terms[doc_id] = list(counts)

    def remove(self, doc_id: str) -> None:
        for t in self.doc_terms.pop(doc_id, []):
            self.postings[t].pop(doc_id, None)
            if not self.postings[t]:
                del self.postings[t]
        self.doc_len.pop(doc_id, None)

    def search(self, query: str, k: int = 50, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        n = len(self.doc_len)
        if n == 0:
            return []
        avg = sum(self.doc_len.values()) / n
        scores: dict[str, float] = defaultdict(float)
        for t in set(tokenize(query)):
            post = self.postings.get(t)
            if not post:
                continue
            idf = math.log(1 + (n - len(post) + 0.5) / (len(post) + 0.5))
            for d, tf in post.items():
                if allowed is not None and d not in allowed:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[d] / avg)
                scores[d] += idf * tf * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: -x[1])[:k]


class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.vecs: dict[str, np.ndarray] = {}
        self._ids: list[str] = []
        self._mat: np.ndarray | None = None

    def upsert(self, doc_id: str, vec: np.ndarray) -> None:
        self.vecs[doc_id] = vec
        self._mat = None

    def remove(self, doc_id: str) -> None:
        if self.vecs.pop(doc_id, None) is not None:
            self._mat = None

    def _build(self) -> None:
        self._ids = list(self.vecs)
        self._mat = np.vstack([self.vecs[i] for i in self._ids]) if self._ids else np.zeros((0, self.dim), np.float32)

    def search(self, qvec: np.ndarray, k: int = 50, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if self._mat is None:
            self._build()
        if not self._ids:
            return []
        sims = self._mat @ qvec
        order = np.argsort(-sims)
        out = []
        for i in order:
            if allowed is not None and self._ids[i] not in allowed:
                continue
            out.append((self._ids[i], float(sims[i])))
            if len(out) >= k:
                break
        return out


class HybridIndex:
    def __init__(self, store: Store, embedder: Embedder):
        self.store, self.embedder = store, embedder
        self.bm25 = BM25()
        self.vec = VectorIndex(embedder.dim)
        self.jobs: dict[str, Job] = {}
        self._hashes: dict[str, str] = {}

    def sync(self) -> dict[str, int]:
        """Bring the in-memory indexes in line with the store. Returns what changed."""
        current = self.store.job_hashes()
        cached = self.store.get_embeddings(self.embedder.name)
        stats = {"added": 0, "updated": 0, "removed": 0, "embedded": 0, "from_cache": 0}

        for jid in set(self._hashes) - set(current):
            self.bm25.remove(jid); self.vec.remove(jid); self.jobs.pop(jid, None); self._hashes.pop(jid)
            stats["removed"] += 1

        todo = [jid for jid, h in current.items() if self._hashes.get(jid) != h]
        if todo:
            by_id = {j.id: j for j in self.store.active_jobs() if j.id in set(todo)}
            need_embed = [jid for jid in todo if jid not in cached or cached[jid][0] != current[jid]]
            if need_embed:
                vecs = self.embedder.embed([by_id[j].text() for j in need_embed])
                for jid, v in zip(need_embed, vecs):
                    self.store.put_embedding(jid, current[jid], self.embedder.name, v)
                    cached[jid] = (current[jid], v)
                stats["embedded"] = len(need_embed)
            stats["from_cache"] = len(todo) - len(need_embed)
            for jid in todo:
                job = by_id[jid]
                stats["updated" if jid in self._hashes else "added"] += 1
                self.bm25.add(jid, job.text())
                self.vec.upsert(jid, cached[jid][1])
                self.jobs[jid] = job
                self._hashes[jid] = current[jid]
        return stats

    def __len__(self) -> int:
        return len(self.jobs)
