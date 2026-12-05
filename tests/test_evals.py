from evals.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k
from evals.run_eval import agent_eval, retrieval_eval
from jobpilot.synth import generate_jobs


def test_metrics_known_values():
    assert ndcg_at_k([2, 1, 0], [2, 1, 0]) == 1.0
    assert ndcg_at_k([0, 1, 2], [2, 1, 0]) < 1.0
    assert mrr([0, 0, 1]) == 1 / 3 and precision_at_k([1, 0, 1, 0, 0], 5) == 0.4
    assert recall_at_k([1, 0, 1], 4, 10) == 0.5


def test_eval_quality_gate(service, store):
    """Regression gate: fails CI if retrieval or agent quality drops."""
    r = retrieval_eval(service, store.active_jobs())
    assert r["hybrid + rerank"]["nDCG@10"] >= 0.9
    a = agent_eval(service, store)
    assert all(v == 1.0 for v in a["pass_rate"].values())
