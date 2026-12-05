"""Golden queries with graded relevance derived from the synthetic jobs' hidden `role` label."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from jobpilot.models import Job


@dataclass
class EvalQuery:
    text: str
    roles: set[str]
    related: set[str] = field(default_factory=set)
    remote: Optional[bool] = None
    seniority: Optional[set[str]] = None

    def grade(self, job: Job) -> int:
        role = job.meta.get("role")
        g = 2 if role in self.roles else 1 if role in self.related else 0
        if g and self.remote and not job.remote:
            g -= 1
        if g and self.seniority and job.seniority not in self.seniority:
            g -= 1
        return max(g, 0)


QUERIES = [
    EvalQuery("python backend engineer building apis and microservices", {"backend"}),
    EvalQuery("build LLM powered agents with tool use and memory", {"llm"}, {"ml", "search"}),
    EvalQuery("retrieval augmented generation and prompt engineering", {"llm"}, {"search"}),
    EvalQuery("semantic search ranking and personalisation over millions of documents", {"search"}, {"llm", "ml"}),
    EvalQuery("k8s terraform infrastructure and deployment", {"devops"}),
    EvalQuery("react typescript frontend developer", {"frontend"}),
    EvalQuery("train deep learning models with pytorch", {"ml"}, {"llm"}),
    EvalQuery("etl pipelines with spark and airflow", {"data"}),
    EvalQuery("dashboards sql tableau business analyst", {"analyst"}, {"data"}),
    EvalQuery("ios android mobile app developer", {"mobile"}),
    EvalQuery("test automation selenium quality engineer", {"qa"}),
    EvalQuery("figma user research product designer", {"design"}),
    EvalQuery("product roadmap and stakeholder management", {"product"}),
    EvalQuery("fully remote LLM engineer", {"llm"}, {"ml", "search"}, remote=True),
    EvalQuery("junior python backend developer", {"backend"}, seniority={"junior", "intern"}),
    EvalQuery("evaluate and improve LLM output quality, evals, rag", {"llm"}, {"search"}),
    EvalQuery("ml engineer deploy models to production", {"ml"}, {"llm"}),
    EvalQuery("data platform engineer kafka warehouse", {"data"}, {"backend"}),
    EvalQuery("site reliability engineer monitoring aws", {"devops"}),
    EvalQuery("intern working on search and relevance", {"search"}, {"llm", "ml"}, seniority={"intern", "junior"}),
]

# Agent scenarios: (user message, tools that must be called, constraint checks)
AGENT_SCENARIOS = [
    {"msg": "I know python, fastapi and rag, 1 year experience, looking for remote LLM engineer roles",
     "expect_tools": ["update_profile", "search_jobs"], "remote": True},
    {"msg": "senior devops engineer with kubernetes and terraform, minimum salary 120k",
     "expect_tools": ["update_profile", "search_jobs"], "min_salary": 120000},
    {"msg": "show me react frontend jobs in london", "expect_tools": ["search_jobs"]},
    {"msg": "tell me about job-9999", "expect_tools": ["explain_match"], "expect_error_handled": True},
]
