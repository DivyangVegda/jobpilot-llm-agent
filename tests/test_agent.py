import json

from evals.judge import check_reply
from jobpilot.agent import Agent
from jobpilot.config import Settings
from jobpilot.llm import LLMResponse, ToolCall
from jobpilot.tools import ToolContext, ToolRegistry


def test_agent_uses_tools_and_persists_profile(agent, store):
    r = agent.chat("u1", "I know python, fastapi and rag, 1 year experience, want fully remote LLM engineer roles")
    assert [t["tool"] for t in r.trace] == ["update_profile", "search_jobs"]
    p = store.get_profile("u1")
    assert {"python", "fastapi", "rag"} <= set(p.skills) and p.remote_only is True and p.years_experience == 1
    assert r.shown_job_ids and all(store.get_job(j).remote for j in r.shown_job_ids)
    assert check_reply(r, {"expect_tools": ["search_jobs"], "remote": True}, store)["grounded"]


def test_memory_across_turns_and_feedback(agent, store):
    r = agent.chat("u2", "python backend engineer")
    liked = r.shown_job_ids[0]
    agent.chat("u2", f"I like {liked}")
    assert store.feedback("u2") == {liked: "like"}
    agent.chat("u2", f"not interested in {r.shown_job_ids[1]}")
    again = agent.chat("u2", "python backend engineer")
    assert r.shown_job_ids[1] not in again.shown_job_ids


def test_long_term_memory_recall(agent):
    agent.chat("u3", "remember that I cannot relocate outside Pune")
    assert any("Pune" in m for m in agent.memory.recall("u3", "relocate Pune"))


def test_conversation_compaction(service, store):
    ag = Agent(__import__("jobpilot.llm", fromlist=["MockLLM"]).MockLLM(), service, store, Settings(short_term_window=6))
    for i in range(6):
        ag.chat("u4", f"python backend engineer {i}")
    assert len(store.messages("u4")) <= 6 + 2
    assert store.get_summary("u4").startswith("Summary of earlier conversation")


def test_unknown_job_error_is_reported_not_hidden(agent, store):
    r = agent.chat("u5", "tell me about job-9999")
    assert r.trace[0]["error"] is True and "couldn't" in r.text.lower()


def test_tool_registry_validates_args_and_never_raises(agent, store, service):
    ctx = ToolContext("u", store, service, agent.memory, agent.llm)
    reg = ToolRegistry()
    out, err = reg.call("search_jobs", {"limit": 99}, ctx)
    assert err and "invalid arguments" in out
    out, err = reg.call("nope", {}, ctx)
    assert err and "available" in json.loads(out)


class Looper:
    """Model that never stops calling tools -> step budget must trigger."""
    def __init__(self): self.n = 0
    def complete(self, system, messages, tools=None, tool_choice=None, max_tokens=0):
        self.n += 1
        if tools:
            return LLMResponse(tool_calls=[ToolCall(f"c{self.n}", "search_jobs", {"query": "x"})])
        return LLMResponse(text="best effort answer")


def test_step_budget_stops_runaway_loops(service, store):
    ag = Agent(Looper(), service, store, Settings(max_agent_steps=3))
    r = ag.chat("u6", "hi")
    assert r.steps == 3 and r.text == "best effort answer"
