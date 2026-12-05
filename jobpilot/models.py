from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Seniority = Literal["intern", "junior", "mid", "senior", "lead"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Job(BaseModel):
    id: str
    title: str
    company: str
    location: str
    remote: bool = False
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    seniority: Seniority = "mid"
    skills: list[str] = Field(default_factory=list)
    description: str = ""
    posted_at: datetime = Field(default_factory=utcnow)
    status: Literal["active", "expired"] = "active"
    meta: dict = Field(default_factory=dict)  # e.g. synthetic ground-truth role for evals

    def text(self) -> str:
        """The text that gets embedded / BM25-indexed."""
        return f"{self.title}. {self.company}. {' '.join(self.skills)}. {self.description}"


class UserProfile(BaseModel):
    """Structured profile the agent builds up over a conversation."""

    target_titles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    years_experience: Optional[float] = Field(default=None, ge=0, le=60)
    seniority: Optional[Seniority] = None
    locations: list[str] = Field(default_factory=list)
    remote_only: Optional[bool] = None
    min_salary: Optional[int] = Field(default=None, ge=0)
    summary: str = ""

    @field_validator("skills", "target_titles", "locations")
    @classmethod
    def _dedupe(cls, v: list[str]) -> list[str]:
        seen, out = set(), []
        for x in v:
            k = x.strip().lower()
            if k and k not in seen:
                seen.add(k)
                out.append(k)
        return out

    def merge(self, new: "UserProfile") -> "UserProfile":
        """Non-destructive merge: lists union, scalars overwritten only when provided."""
        data = self.model_dump()
        for k, v in new.model_dump().items():
            if isinstance(v, list):
                data[k] = list(dict.fromkeys(data[k] + v))
            elif v not in (None, ""):
                data[k] = v
        return UserProfile(**data)


class Filters(BaseModel):
    remote_only: bool = False
    location: Optional[str] = None
    min_salary: Optional[int] = None


class ScoredJob(BaseModel):
    job: Job
    score: float
    breakdown: dict[str, float] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)
