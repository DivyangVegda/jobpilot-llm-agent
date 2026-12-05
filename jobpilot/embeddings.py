"""Embedding providers.

`HashEmbedder` is an offline, dependency-free stand-in (feature hashing of unigrams, bigrams,
char-trigrams and a few hand-written concept clusters). It lets the whole system run and be
evaluated with no network. For real semantic quality swap in `SentenceTransformerEmbedder`
(JOBPILOT_EMBEDDER=st) or any hosted embedding API behind the same two-method interface.
"""
from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

from .text import tokenize

CONCEPTS = {
    "c_ml": {"machine", "learning", "pytorch", "tensorflow", "scikit-learn", "model", "models",
             "training", "deep", "neural", "ml", "inference", "mlops"},
    "c_llm": {"llm", "rag", "prompt", "prompting", "agents", "agent", "gpt", "claude", "retrieval",
              "generative", "language", "evals", "evaluation", "embedding", "embeddings"},
    "c_search": {"search", "ranking", "retrieval", "relevance", "recommendation", "recommender",
                 "vector", "opensearch", "personalisation", "personalization", "matching"},
    "c_backend": {"backend", "api", "apis", "server", "microservices", "fastapi", "django", "flask",
                  "node.js", "postgresql", "redis", "kafka", "rest", "graphql", "services"},
    "c_frontend": {"frontend", "react", "ui", "css", "javascript", "typescript", "web", "browser"},
    "c_data": {"data", "pipelines", "etl", "spark", "airflow", "dbt", "warehouse", "analytics",
               "sql", "tableau", "dashboards"},
    "c_devops": {"devops", "kubernetes", "docker", "terraform", "aws", "ci/cd", "infrastructure",
                 "deployment", "sre", "reliability", "monitoring", "linux"},
    "c_design": {"design", "figma", "prototyping", "user", "research", "ux", "usability", "visual"},
    "c_mobile": {"mobile", "ios", "android", "swift", "kotlin", "react-native", "app"},
    "c_qa": {"qa", "testing", "test", "selenium", "pytest", "quality", "automation"},
    "c_product": {"product", "roadmap", "roadmapping", "stakeholder", "strategy", "prioritisation"},
}
_TOKEN_TO_CONCEPTS: dict[str, list[str]] = {}
for _c, _ts in CONCEPTS.items():
    for _t in _ts:
        _TOKEN_TO_CONCEPTS.setdefault(_t, []).append(_c)


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _h(s: str, dim: int) -> tuple[int, float]:
    v = zlib.crc32(s.encode())
    return v % dim, 1.0 if (v >> 31) & 1 else -1.0


class HashEmbedder:
    name = "hash-v1"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats: list[tuple[str, float]] = []
        for i, t in enumerate(toks):
            feats.append(("u:" + t, 1.0))
            if i + 1 < len(toks):
                feats.append(("b:" + t + "_" + toks[i + 1], 0.7))
            for c in _TOKEN_TO_CONCEPTS.get(t, []):
                feats.append((c, 1.5))
            if len(t) > 4:
                for j in range(len(t) - 2):
                    feats.append(("c:" + t[j : j + 3], 0.15))
        for f, w in feats:
            idx, sign = _h(f, self.dim)
            vec[idx] += sign * w
        vec = np.sign(vec) * np.log1p(np.abs(vec))  # sublinear tf
        n = np.linalg.norm(vec)
        return vec / n if n else vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._one(t) for t in texts])


class SentenceTransformerEmbedder:  # pragma: no cover - optional dependency
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self._m = SentenceTransformer(model)
        self.dim = self._m.get_sentence_embedding_dimension()
        self.name = f"st:{model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._m.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(kind: str = "hash") -> Embedder:
    if kind == "st":
        return SentenceTransformerEmbedder()
    return HashEmbedder()
