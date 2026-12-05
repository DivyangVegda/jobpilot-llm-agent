from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    db_path: str = field(default_factory=lambda: os.getenv("JOBPILOT_DB", "jobpilot.db"))
    embedder: str = field(default_factory=lambda: os.getenv("JOBPILOT_EMBEDDER", "hash"))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    anthropic_model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"))
    max_agent_steps: int = 6
    short_term_window: int = 12  # messages kept verbatim before compaction

    # reranker weights (see ranking.py). Tuned against evals/run_eval.py.
    weights: dict = field(
        default_factory=lambda: {
            "retrieval": 0.40,
            "skills": 0.25,
            "title": 0.10,
            "seniority": 0.08,
            "location": 0.07,
            "salary": 0.04,
            "recency": 0.03,
            "personal": 0.03,
        }
    )
