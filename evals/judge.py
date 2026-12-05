"""Output-quality checks for agent replies.

Deterministic checks (always run, CI-safe):
  * groundedness     - every job id cited in the reply was actually returned by a tool this turn
  * tool_correctness - the expected tools were invoked
  * constraints      - returned jobs honour remote / min-salary constraints
  * error_handling   - tool errors are reported, not hidden or fabricated over
Optional LLM-as-judge (when ANTHROPIC_API_KEY is set): rubric score with structured output.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from jobpilot.agent import AgentReply
from jobpilot.llm import LLM
from jobpilot.store import Store
from jobpilot.structured import extract_structured


def cited_ids(text: str) -> set[str]:
    return set(re.findall(r"job-\d+", text))


def check_reply(reply: AgentReply, scenario: dict, store: Store) -> dict[str, bool]:
    out: dict[str, bool] = {}
    cited = cited_ids(reply.text)
    out["grounded"] = cited <= (set(reply.shown_job_ids) | cited_ids(str(reply.trace)))
    called = {t["tool"] for t in reply.trace}
    out["tools"] = set(scenario.get("expect_tools", [])) <= called
    shown = [store.get_job(j) for j in reply.shown_job_ids]
    shown = [j for j in shown if j]
    if scenario.get("remote"):
        out["remote_ok"] = all(j.remote for j in shown)
    if scenario.get("min_salary"):
        out["salary_ok"] = all((j.salary_max or 0) >= scenario["min_salary"] for j in shown)
    if scenario.get("expect_error_handled"):
        out["error_reported"] = any(t["error"] for t in reply.trace) and bool(
            re.search(r"couldn't|unknown|error|not found", reply.text.lower()))
    out["non_empty"] = bool(reply.text.strip())
    return out


class Verdict(BaseModel):
    helpfulness: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5, description="5 = every claim supported by the tool results")
    reasoning: str


JUDGE_PROMPT = ("You are a strict evaluator of a job-matching assistant. Score the ANSWER for helpfulness and "
                "groundedness against the TOOL RESULTS. Penalise any job, salary or company not in the tool results.")


def llm_judge(llm: LLM, user_msg: str, reply: AgentReply) -> Verdict:
    ctx = f"USER: {user_msg}\n\nTOOL TRACE: {reply.trace}\n\nANSWER: {reply.text}"
    return extract_structured(llm, Verdict, ctx, JUDGE_PROMPT)
