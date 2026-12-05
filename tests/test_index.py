from jobpilot.index import BM25
from jobpilot.service import JobSearchService
from jobpilot.store import Store
from jobpilot.synth import generate_jobs, simulate_day


def test_bm25_ranks_matching_doc_first_and_remove_works():
    b = BM25()
    b.add("a", "python fastapi backend"); b.add("b", "figma design research"); b.add("c", "python data")
    assert b.search("fastapi python")[0][0] == "a"
    b.remove("a")
    assert "a" not in dict(b.search("fastapi python"))


def test_upsert_is_idempotent_and_detects_changes(store):
    job = generate_jobs(1, seed=3)[0]
    assert store.upsert_job(job) == "unchanged"
    job.description += " new text"
    assert store.upsert_job(job) == "updated"


def test_incremental_sync_only_embeds_changes(store):
    svc = JobSearchService(store)
    assert svc.refresh() == {"added": 0, "updated": 0, "removed": 0, "embedded": 0, "from_cache": 0}
    stats = simulate_day(store, 1, churn=0.1)
    s = svc.refresh()
    assert s["removed"] == stats["expired"]
    assert s["embedded"] == stats["new"] + stats["edited"]  # untouched jobs are never re-embedded
    assert len(svc.index) == store.count_jobs("active")


def test_embedding_cache_survives_restart(tmp_path):
    db = str(tmp_path / "x.db")
    s1 = Store(db); s1.upsert_jobs(generate_jobs(50)); JobSearchService(s1)
    svc2 = JobSearchService(Store(db))
    assert len(svc2.index) == 50
    assert svc2.index.sync()["embedded"] == 0


def test_expired_jobs_never_returned(store, service):
    top = service.search("python backend engineer", k=3)[0].job.id
    store.expire_job(top); service.refresh()
    assert top not in [r.job.id for r in service.search("python backend engineer", k=20)]
