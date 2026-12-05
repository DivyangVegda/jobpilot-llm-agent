"""Hybrid retrieval: BM25 + dense, fused with Reciprocal Rank Fusion, with hard filters."""
from __future__ import annotations

from typing import Literal, Optional

from .index import HybridIndex
from .models import Filters

Mode = Literal["bm25", "dense", "hybrid"]
RRF_K = 60


def allowed_ids(index: HybridIndex, f: Optional[Filters]) -> Optional[set[str]]:
    if f is None or not (f.remote_only or f.location or f.min_salary):
        return None
    out = set()
    for jid, j in index.jobs.items():
        if f.remote_only and not j.remote:
            continue
        if f.location and not (j.remote or f.location.lower() in j.location.lower()):
            continue
        if f.min_salary and (j.salary_max or 0) < f.min_salary:
            continue
        out.add(jid)
    return out


def retrieve(index: HybridIndex, query: str, filters: Optional[Filters] = None, k: int = 50,
             mode: Mode = "hybrid") -> list[tuple[str, float, dict]]:
    """Returns [(job_id, score in [0,1], debug)] best first."""
    allowed = allowed_ids(index, filters)
    pool = max(k * 3, 100)
    bm = index.bm25.search(query, pool, allowed) if mode in ("bm25", "hybrid") else []
    qv = index.embedder.embed([query])[0]
    dn = index.vec.search(qv, pool, allowed) if mode in ("dense", "hybrid") else []

    fused: dict[str, float] = {}
    dbg: dict[str, dict] = {}
    for name, lst in (("bm25", bm), ("dense", dn)):
        for rank, (jid, s) in enumerate(lst, start=1):
            fused[jid] = fused.get(jid, 0.0) + 1.0 / (RRF_K + rank)
            dbg.setdefault(jid, {})[name + "_rank"] = rank
    n_lists = sum(1 for l in (bm, dn) if l) or 1
    top = n_lists / (RRF_K + 1)
    ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
    return [(jid, s / top, dbg[jid]) for jid, s in ranked]
