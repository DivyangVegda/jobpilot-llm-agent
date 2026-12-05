"""Feature-based reranker + personalisation. Every score is explainable (per-feature breakdown)."""
from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

from .config import Settings
from .models import Job, ScoredJob, UserProfile
from .text import tokenize

LEVELS = {"intern": 0, "junior": 1, "mid": 2, "senior": 3, "lead": 4}
NEUTRAL = 0.5


def infer_seniority(p: UserProfile) -> str | None:
    if p.seniority:
        return p.seniority
    y = p.years_experience
    if y is None:
        return None
    return "intern" if y < 0.5 else "junior" if y < 2 else "mid" if y < 5 else "senior" if y < 8 else "lead"


def skill_score(job: Job, p: UserProfile) -> tuple[float, list[str]]:
    if not p.skills or not job.skills:
        return NEUTRAL, []
    have = set(p.skills)
    hit = [s for s in job.skills if s in have]
    return len(hit) / len(job.skills), hit


def title_score(job: Job, p: UserProfile) -> float:
    if not p.target_titles:
        return NEUTRAL
    jt = set(tokenize(job.title))
    best = 0.0
    for t in p.target_titles:
        tt = set(tokenize(t))
        if tt:
            best = max(best, len(tt & jt) / len(tt))
    return best


def seniority_score(job: Job, p: UserProfile) -> float:
    s = infer_seniority(p)
    if s is None:
        return NEUTRAL
    return max(0.0, 1 - abs(LEVELS[s] - LEVELS[job.seniority]) / 3)


def location_score(job: Job, p: UserProfile) -> float:
    if p.remote_only:
        return 1.0 if job.remote else 0.0
    if not p.locations:
        return NEUTRAL
    if any(l in job.location.lower() for l in p.locations):
        return 1.0
    return 0.7 if job.remote else 0.2


def salary_score(job: Job, p: UserProfile) -> float:
    if not p.min_salary or not job.salary_max:
        return NEUTRAL
    return 1.0 if job.salary_max >= p.min_salary else max(0.0, job.salary_max / p.min_salary - 0.2)


def recency_score(job: Job, now: datetime) -> float:
    posted = job.posted_at if job.posted_at.tzinfo else job.posted_at.replace(tzinfo=timezone.utc)
    days = max(0.0, (now - posted).total_seconds() / 86400)
    return math.exp(-days / 30)


def preference_vector(liked: list[np.ndarray], disliked: list[np.ndarray]) -> np.ndarray | None:
    if not liked and not disliked:
        return None
    dim = (liked or disliked)[0].shape[0]
    v = np.zeros(dim, dtype=np.float32)
    if liked:
        v += np.mean(liked, axis=0)
    if disliked:
        v -= 0.5 * np.mean(disliked, axis=0)
    n = np.linalg.norm(v)
    return v / n if n else None


class Ranker:
    def __init__(self, settings: Settings | None = None):
        self.w = (settings or Settings()).weights

    def rank(self, candidates: list[tuple[Job, float]], profile: UserProfile,
             job_vecs: dict[str, np.ndarray] | None = None, pref_vec: np.ndarray | None = None,
             disliked_companies: set[str] | None = None, now: datetime | None = None) -> list[ScoredJob]:
        now = now or datetime.now(timezone.utc)
        disliked_companies = disliked_companies or set()
        out: list[ScoredJob] = []
        for job, retr in candidates:
            sk, hit = skill_score(job, profile)
            if pref_vec is not None and job_vecs and job.id in job_vecs:
                personal = (float(job_vecs[job.id] @ pref_vec) + 1) / 2
            else:
                personal = NEUTRAL
            feats = {
                "retrieval": retr, "skills": sk, "title": title_score(job, profile),
                "seniority": seniority_score(job, profile), "location": location_score(job, profile),
                "salary": salary_score(job, profile), "recency": recency_score(job, now), "personal": personal,
            }
            score = sum(self.w[k] * v for k, v in feats.items())
            if job.company in disliked_companies:
                score -= 0.1
            out.append(ScoredJob(job=job, score=round(score, 4),
                                 breakdown={k: round(v, 3) for k, v in feats.items()},
                                 reasons=self._reasons(job, profile, hit, feats)))
        return sorted(out, key=lambda s: -s.score)

    @staticmethod
    def _reasons(job: Job, p: UserProfile, hit: list[str], f: dict[str, float]) -> list[str]:
        r = []
        if hit:
            r.append(f"matches your skills: {', '.join(hit)}")
        if job.remote:
            r.append("remote friendly")
        elif f["location"] >= 1.0:
            r.append(f"located in {job.location}")
        if p.min_salary and job.salary_max and job.salary_max >= p.min_salary:
            r.append(f"pay up to {job.salary_max:,} meets your {p.min_salary:,} minimum")
        if f["seniority"] >= 0.99:
            r.append(f"{job.seniority}-level fits your experience")
        if f["personal"] > 0.6:
            r.append("similar to jobs you liked")
        return r or ["relevant to your query"]
