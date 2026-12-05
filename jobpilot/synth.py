"""Synthetic job-postings generator + daily churn simulator (no real data / scraping needed)."""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

from .models import Job
from .store import Store

COMPANIES = ["Acme", "Globex", "Initech", "Umbrella", "Hooli", "Stark Labs", "Wayne Tech", "Cyberdyne", "Soylent",
             "Wonka", "Vandelay", "Pied Piper", "Dunder Tech", "Oscorp", "Tyrell", "Nimbus", "Orbit", "Lumen",
             "Quanta", "Helix", "Zenith", "Aperture", "Massive Dynamic", "Gringotts Fintech"]
CITIES = ["Bangalore", "Mumbai", "Delhi", "Hyderabad", "Pune", "London", "Berlin", "New York", "San Francisco",
          "Toronto", "Singapore", "Austin"]

ROLES = {
    "backend": dict(titles=["Backend Engineer", "Software Engineer, Backend", "API Engineer"],
                    core=["python", "fastapi", "postgresql", "rest apis", "microservices"],
                    extra=["redis", "docker", "kafka", "aws", "go", "django", "graphql", "ci/cd"],
                    blurb=["design and ship reliable backend services and APIs", "own services serving millions of requests",
                           "improve latency and reliability of our core platform"]),
    "frontend": dict(titles=["Frontend Engineer", "React Developer", "Web Engineer"],
                     core=["react", "typescript", "javascript"], extra=["graphql", "node.js", "git", "figma"],
                     blurb=["build fast accessible web interfaces", "own the design system and web app UX"]),
    "ml": dict(titles=["Machine Learning Engineer", "Applied Scientist", "ML Engineer"],
               core=["python", "machine learning", "pytorch", "deep learning"],
               extra=["scikit-learn", "tensorflow", "pandas", "numpy", "docker", "aws", "statistics"],
               blurb=["train and deploy models to production", "run experiments and improve model quality"]),
    "llm": dict(titles=["LLM Engineer", "AI Engineer", "Generative AI Engineer", "Applied AI Engineer"],
                core=["python", "llm", "prompt engineering", "rag"],
                extra=["vector search", "fastapi", "natural language processing", "pytest", "docker", "opensearch"],
                blurb=["build LLM-powered agents with tool use and memory", "evaluate and improve LLM output quality",
                       "ship retrieval-augmented generation features to real users"]),
    "search": dict(titles=["Search Engineer", "Relevance Engineer", "Recommendation Engineer"],
                   core=["python", "vector search", "opensearch", "machine learning"],
                   extra=["sql", "kafka", "spark", "natural language processing", "redis"],
                   blurb=["improve ranking, retrieval and personalisation over millions of documents",
                          "run semantic search over fast-changing content"]),
    "data": dict(titles=["Data Engineer", "Analytics Engineer", "Data Platform Engineer"],
                 core=["sql", "python", "airflow", "spark"], extra=["dbt", "kafka", "aws", "postgresql", "docker"],
                 blurb=["build data pipelines and warehouses", "own batch and streaming ETL"]),
    "devops": dict(titles=["DevOps Engineer", "Site Reliability Engineer", "Platform Engineer"],
                   core=["kubernetes", "docker", "terraform", "aws"], extra=["linux", "ci/cd", "python", "go", "git"],
                   blurb=["run infrastructure and deployment pipelines", "improve monitoring and reliability"]),
    "analyst": dict(titles=["Data Analyst", "Business Analyst"], core=["sql", "excel", "tableau"],
                    extra=["python", "statistics", "a/b testing", "pandas"],
                    blurb=["turn data into dashboards and decisions", "run A/B test analysis"]),
    "mobile": dict(titles=["iOS Developer", "Android Developer", "Mobile Engineer"],
                   core=["swift", "kotlin", "react native"], extra=["git", "rest apis", "ci/cd"],
                   blurb=["ship polished mobile apps", "own app performance and releases"]),
    "qa": dict(titles=["QA Engineer", "Test Automation Engineer"], core=["selenium", "pytest", "python"],
               extra=["ci/cd", "git", "rest apis", "docker"], blurb=["build test automation", "own release quality"]),
    "design": dict(titles=["Product Designer", "UX Designer", "UI Designer"], core=["figma", "user research", "prototyping"],
                   extra=["ui design", "a/b testing"], blurb=["design intuitive product experiences", "run user research"]),
    "product": dict(titles=["Product Manager", "Associate Product Manager"],
                    core=["roadmapping", "stakeholder management", "a/b testing"], extra=["sql", "user research", "excel"],
                    blurb=["own the product roadmap", "prioritise with data and customer insight"]),
}
SENIORITY_SALARY = {"intern": (15, 35), "junior": (40, 70), "mid": (70, 110), "senior": (110, 160), "lead": (150, 210)}
SENIORITY_WORD = {"intern": "Intern", "junior": "Junior", "mid": "", "senior": "Senior", "lead": "Lead"}


def make_job(rng: random.Random, n: int, now: datetime) -> Job:
    role = rng.choice(list(ROLES))
    r = ROLES[role]
    sen = rng.choices(["intern", "junior", "mid", "senior", "lead"], [10, 25, 30, 25, 10])[0]
    skills = list(dict.fromkeys(r["core"][: rng.randint(2, len(r["core"]))] + rng.sample(r["extra"], rng.randint(1, min(3, len(r["extra"]))))))
    lo, hi = SENIORITY_SALARY[sen]
    base = rng.randint(lo, hi - 10) * 1000
    remote = rng.random() < 0.45
    title = (SENIORITY_WORD[sen] + " " + rng.choice(r["titles"])).strip()
    if sen == "intern":
        title = rng.choice(r["titles"]) + " Intern"
    desc = (f"We are looking for a {title} to {rng.choice(r['blurb'])}. You will work with {', '.join(skills[:4])}. "
            f"{'Fully remote team.' if remote else 'Hybrid office culture.'} "
            f"{'Mentorship from senior engineers.' if sen in ('intern', 'junior') else 'You will mentor others.'}")
    return Job(id=f"job-{n:04d}", title=title, company=rng.choice(COMPANIES), location=rng.choice(CITIES), remote=remote,
               salary_min=base, salary_max=base + 10_000 + rng.randint(0, 20) * 1000, seniority=sen, skills=skills,
               description=desc, posted_at=now - timedelta(days=rng.randint(0, 45)), meta={"role": role})


def generate_jobs(n: int = 600, seed: int = 7, start: int = 1) -> list[Job]:
    rng, now = random.Random(seed), datetime.now(timezone.utc)
    return [make_job(rng, start + i, now) for i in range(n)]


def simulate_day(store: Store, day: int, seed: int = 0, churn: float = 0.05) -> dict[str, int]:
    """One day of churn: some postings expire, new ones appear, some get edited."""
    rng = random.Random(seed * 1000 + day)
    active = store.active_jobs()
    k = max(1, int(len(active) * churn))
    expired = rng.sample(active, k)
    for j in expired:
        store.expire_job(j.id)
    edited = 0
    for j in rng.sample([a for a in active if a not in expired], k // 2):
        j.description += " Update: we now offer a learning budget."
        store.upsert_job(j)
        edited += 1
    total = store.count_jobs("active") + store.count_jobs("expired")
    new = [make_job(rng, total + i + 1, datetime.now(timezone.utc)) for i in range(k)]
    store.upsert_jobs(new)
    return {"expired": k, "edited": edited, "new": len(new)}
