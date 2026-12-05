"""Tool registry. Each tool = name + description + pydantic arg model (-> JSON schema) + function.

Arguments are validated before execution; validation errors are returned to the model as a tool error
so it can self-correct instead of the whole request failing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Literal, Optional, Type

from pydantic import BaseModel, Field, ValidationError

from .memory import Memory
from .llm import LLM
from .models import Filters, UserProfile
from .ranking import Ranker
from .service import JobSearchService
from .store import Store
from .structured import extract_structured

PROFILE_INSTRUCTION = ("Extract the job seeker's profile from the text. Only include what is stated. "
                       "Skills should be lowercase canonical names (e.g. 'python', 'kubernetes').")


@dataclass
class ToolContext:
    user_id: str
    store: Store
    service: JobSearchService
    memory: Memory
    llm: LLM


class SearchArgs(BaseModel):
    query: str = Field(description="Free-text description of the desired job, in the user's words")
    limit: int = Field(default=5, ge=1, le=10)
    remote_only: Optional[bool] = Field(default=None, description="Only remote jobs")
    location: Optional[str] = Field(default=None, description="City or region")
    min_salary: Optional[int] = Field(default=None, ge=0, description="Minimum yearly salary (USD)")


class UpdateProfileArgs(BaseModel):
    text: str = Field(description="The user's message containing background/preferences")


class RememberArgs(BaseModel):
    fact: str = Field(min_length=3, description="A durable fact or preference about the user")


class FeedbackArgs(BaseModel):
    job_id: str
    label: Literal["like", "dislike"]


class JobIdArgs(BaseModel):
    job_id: str


def _summ(sj) -> dict:
    j = sj.job
    sal = f"{j.salary_min:,}-{j.salary_max:,}" if j.salary_min and j.salary_max else None
    return {"job_id": j.id, "title": j.title, "company": j.company, "location": j.location, "remote": j.remote,
            "salary_range": sal, "seniority": j.seniority, "score": sj.score, "reasons": sj.reasons}


def search_jobs(a: SearchArgs, c: ToolContext) -> dict:
    profile = c.store.get_profile(c.user_id)
    f = Filters(remote_only=bool(a.remote_only) or bool(profile.remote_only), location=a.location,
                min_salary=a.min_salary or profile.min_salary)
    res = c.service.search(a.query, profile, f, user_id=c.user_id, k=a.limit)
    return {"ok": True, "count": len(res), "results": [_summ(r) for r in res]}


def update_profile(a: UpdateProfileArgs, c: ToolContext) -> dict:
    new = extract_structured(c.llm, UserProfile, a.text, PROFILE_INSTRUCTION)
    merged = c.store.get_profile(c.user_id).merge(new)
    c.store.save_profile(c.user_id, merged)
    return {"ok": True, "profile": json.loads(merged.model_dump_json())}


def remember(a: RememberArgs, c: ToolContext) -> dict:
    c.memory.remember(c.user_id, a.fact)
    return {"ok": True}


def record_feedback(a: FeedbackArgs, c: ToolContext) -> dict:
    if c.store.get_job(a.job_id) is None:
        return {"ok": False, "error": f"unknown job_id {a.job_id}"}
    c.store.set_feedback(c.user_id, a.job_id, a.label)
    return {"ok": True, "job_id": a.job_id, "label": a.label}


def get_job(a: JobIdArgs, c: ToolContext) -> dict:
    j = c.store.get_job(a.job_id)
    if j is None:
        return {"ok": False, "error": f"unknown job_id {a.job_id}"}
    return {"ok": True, "job": json.loads(j.model_dump_json(exclude={"meta"}))}


def explain_match(a: JobIdArgs, c: ToolContext) -> dict:
    j = c.store.get_job(a.job_id)
    if j is None:
        return {"ok": False, "error": f"unknown job_id {a.job_id}"}
    profile = c.store.get_profile(c.user_id)
    sj = c.service.ranker.rank([(j, 0.5)], profile)[0]
    return {"ok": True, "job_id": j.id, "title": j.title, "reasons": sj.reasons, "breakdown": sj.breakdown}


@dataclass
class Tool:
    name: str
    description: str
    args: Type[BaseModel]
    fn: Callable


TOOLS = [
    Tool("search_jobs", "Semantic + keyword search over live job postings, personalised to the user's profile.", SearchArgs, search_jobs),
    Tool("update_profile", "Extract and save the user's skills, experience, location and salary needs from their message.", UpdateProfileArgs, update_profile),
    Tool("remember", "Store a durable fact or preference for future conversations.", RememberArgs, remember),
    Tool("record_feedback", "Record that the user liked or disliked a job; improves future ranking.", FeedbackArgs, record_feedback),
    Tool("get_job", "Fetch the full description of a job by id.", JobIdArgs, get_job),
    Tool("explain_match", "Explain why a job does or does not fit this user's profile.", JobIdArgs, explain_match),
]


class ToolRegistry:
    def __init__(self, tools: list[Tool] = TOOLS):
        self.tools = {t.name: t for t in tools}

    def specs(self) -> list[dict]:
        return [{"name": t.name, "description": t.description, "input_schema": t.args.model_json_schema()}
                for t in self.tools.values()]

    def call(self, name: str, args: dict, ctx: ToolContext) -> tuple[str, bool]:
        """Returns (json_string, is_error). Never raises: errors go back to the model."""
        tool = self.tools.get(name)
        if tool is None:
            return json.dumps({"ok": False, "error": f"unknown tool {name}", "available": list(self.tools)}), True
        try:
            parsed = tool.args.model_validate(args)
        except ValidationError as e:
            return json.dumps({"ok": False, "error": "invalid arguments", "details": json.loads(e.json())}), True
        try:
            out = tool.fn(parsed, ctx)
        except Exception as e:  # tool bug / downstream failure: surface, don't crash the turn
            return json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}), True
        return json.dumps(out, default=str), not out.get("ok", True)
