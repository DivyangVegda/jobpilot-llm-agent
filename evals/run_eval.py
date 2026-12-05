"""Run offline retrieval ablations + agent behaviour checks.

    python -m evals.run_eval            # tables
    python -m evals.run_eval --json out.json
    python -m evals.run_eval --n 2000   # bigger corpus
"""
from __future__ import annotations

import argparse
import json
import statistics as st

from jobpilot.agent import Agent
from jobpilot.config import Settings
from jobpilot.llm import MockLLM
from jobpilot.profile_extract import heuristic_profile
from jobpilot.service import JobSearchService
from jobpilot.store import Store
from jobpilot.synth import generate_jobs

from .dataset import AGENT_SCENARIOS, QUERIES
from .judge import check_reply
from .metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k

CONFIGS = {
    "bm25 only": dict(mode="bm25", rerank=False, use_profile_in_query=False),
    "dense only": dict(mode="dense", rerank=False, use_profile_in_query=False),
    "hybrid (RRF)": dict(mode="hybrid", rerank=False, use_profile_in_query=False),
    "hybrid + rerank": dict(mode="hybrid", rerank=True, use_profile_in_query=False),
}


def retrieval_eval(service: JobSearchService, jobs) -> dict[str, dict[str, float]]:
    results = {}
    for name, cfg in CONFIGS.items():
        rows = []
        for q in QUERIES:
            all_grades = [q.grade(j) for j in jobs]
            profile = heuristic_profile(q.text)  # what update_profile would infer from the same words
            ranked = service.search(q.text, profile if cfg["rerank"] else None, None, k=10, **cfg)
            grades = [q.grade(r.job) for r in ranked]
            rows.append((ndcg_at_k(grades, all_grades, 10), mrr(grades), precision_at_k(grades, 5),
                         recall_at_k(grades, sum(1 for g in all_grades if g > 0), 10)))
        results[name] = {m: round(st.mean(r[i] for r in rows), 3) for i, m in enumerate(["nDCG@10", "MRR", "P@5", "R@10"])}
    return results


def agent_eval(service: JobSearchService, store: Store) -> dict:
    agent = Agent(MockLLM(), service, store, Settings())
    per, totals = [], {}
    for i, sc in enumerate(AGENT_SCENARIOS):
        reply = agent.chat(f"eval-user-{i}", sc["msg"])
        checks = check_reply(reply, sc, store)
        per.append({"msg": sc["msg"], "checks": checks, "steps": reply.steps})
        for k, v in checks.items():
            totals.setdefault(k, []).append(v)
    return {"pass_rate": {k: round(sum(v) / len(v), 2) for k, v in totals.items()}, "scenarios": per}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--json")
    a = ap.parse_args()
    store = Store(":memory:")
    jobs = generate_jobs(a.n)
    store.upsert_jobs(jobs)
    service = JobSearchService(store)

    ret = retrieval_eval(service, jobs)
    print(f"\nRetrieval ablation ({a.n} jobs, {len(QUERIES)} queries, embedder={service.embedder.name})")
    print(f"{'config':<18}" + "".join(f"{m:>9}" for m in next(iter(ret.values()))))
    for name, m in ret.items():
        print(f"{name:<18}" + "".join(f"{v:>9.3f}" for v in m.values()))

    ag = agent_eval(service, store)
    print("\nAgent behaviour checks (MockLLM, deterministic):")
    for k, v in ag["pass_rate"].items():
        print(f"  {k:<16} {v:.0%}")
    if a.json:
        json.dump({"retrieval": ret, "agent": ag}, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
