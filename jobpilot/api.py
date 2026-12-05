"""FastAPI backend. `uvicorn jobpilot.api:app`  ->  http://localhost:8000/docs"""
from __future__ import annotations

import time
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .factory import build
from .models import Filters, Job, UserProfile


class ChatIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=4000)


class FeedbackIn(BaseModel):
    user_id: str
    job_id: str
    label: Literal["like", "dislike"]


def create_app(settings: Optional[Settings] = None, llm=None) -> FastAPI:
    app = FastAPI(title="JobPilot", version="0.1.0")
    agent, service, store = build(settings, llm)
    app.state.agent, app.state.service, app.state.store = agent, service, store
    app.state.started = time.time()

    @app.get("/health")
    def health():
        return {"status": "ok", "active_jobs": store.count_jobs("active"), "indexed": len(service.index),
                "uptime_s": round(time.time() - app.state.started, 1)}

    @app.post("/chat")
    def chat(body: ChatIn):
        r = agent.chat(body.user_id, body.message)
        return {"reply": r.text, "trace": r.trace, "job_ids": r.shown_job_ids, "usage": r.usage,
                "prompt_version": r.prompt_version}

    @app.get("/search")
    def search(q: str, k: int = 10, remote_only: bool = False, location: Optional[str] = None,
               min_salary: Optional[int] = None, mode: Literal["bm25", "dense", "hybrid"] = "hybrid",
               user_id: Optional[str] = None):
        profile = store.get_profile(user_id) if user_id else UserProfile()
        res = service.search(q, profile, Filters(remote_only=remote_only, location=location, min_salary=min_salary),
                             user_id=user_id, k=min(k, 50), mode=mode)
        return [{"job": r.job.model_dump(mode="json", exclude={"meta"}), "score": r.score,
                 "breakdown": r.breakdown, "reasons": r.reasons} for r in res]

    @app.post("/jobs/ingest")
    def ingest(jobs: list[Job]):
        """Bulk upsert (e.g. nightly crawl). Only changed postings are re-embedded."""
        counts = store.upsert_jobs(jobs)
        return {"upserted": counts, "index": service.refresh()}

    @app.post("/jobs/{job_id}/expire")
    def expire(job_id: str):
        if not store.expire_job(job_id):
            raise HTTPException(404, "unknown job")
        return {"index": service.refresh()}

    @app.post("/feedback")
    def feedback(body: FeedbackIn):
        if store.get_job(body.job_id) is None:
            raise HTTPException(404, "unknown job")
        store.set_feedback(body.user_id, body.job_id, body.label)
        return {"ok": True}

    @app.get("/users/{user_id}/profile")
    def profile(user_id: str):
        return store.get_profile(user_id)

    return app


app = create_app()
