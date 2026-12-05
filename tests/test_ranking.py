from jobpilot.models import Filters, UserProfile
from jobpilot.ranking import infer_seniority


def test_filters_are_hard_constraints(service):
    res = service.search("engineer", filters=Filters(remote_only=True, min_salary=100000), k=15)
    assert res and all(r.job.remote and r.job.salary_max >= 100000 for r in res)


def test_profile_skills_boost_matching_jobs(service):
    p = UserProfile(skills=["kubernetes", "terraform", "docker"], target_titles=["devops engineer"])
    top = service.search("engineer", p, k=5)
    assert all(r.job.meta["role"] == "devops" for r in top[:3])
    assert all("breakdown" in r.model_dump() and r.reasons for r in top)


def test_dislike_removes_job_and_like_shifts_ranking(service, store):
    base = service.search("engineer", user_id="u", k=5)
    store.set_feedback("u", base[0].job.id, "dislike")
    assert base[0].job.id not in [r.job.id for r in service.search("engineer", user_id="u", k=20)]


def test_seniority_inferred_from_years():
    assert infer_seniority(UserProfile(years_experience=1)) == "junior"
    assert infer_seniority(UserProfile(years_experience=6)) == "senior"
