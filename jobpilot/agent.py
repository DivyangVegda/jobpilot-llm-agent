"""The agent loop: LLM <-> tools with memory, step budget, tracing and groundedness bookkeeping."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .config import Settings
from .llm import LLM
from .memory import Memory
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT
from .service import JobSearchService
from .store import Store
from .tools import ToolContext, ToolRegistry


@dataclass
class AgentReply:
    text: str
    trace: list[dict] = field(default_factory=list)
    shown_job_ids: list[str] = field(default_factory=list)  # ids returned by tools this turn (for evals)
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    steps: int = 0
    prompt_version: str = PROMPT_VERSION


class Agent:
    def __init__(self, llm: LLM, service: JobSearchService, store: Store, settings: Settings | None = None,
                 registry: ToolRegistry | None = None):
        self.llm, self.service, self.store = llm, service, store
        self.settings = settings or Settings()
        self.registry = registry or ToolRegistry()
        self.memory = Memory(store, service.embedder, llm, self.settings)

    def _system(self, user_id: str, message: str) -> str:
        profile = self.store.get_profile(user_id)
        mems = self.memory.recall(user_id, message)
        return SYSTEM_PROMPT.format(
            profile=profile.model_dump_json(exclude_defaults=True) or "{}",
            memories="\n".join(f"- {m}" for m in mems) or "(none)",
            summary=self.store.get_summary(user_id) or "(none)")

    def chat(self, user_id: str, message: str) -> AgentReply:
        ctx = ToolContext(user_id, self.store, self.service, self.memory, self.llm)
        system = self._system(user_id, message)
        messages = self.memory.history(user_id) + [{"role": "user", "content": message}]
        reply = AgentReply(text="")
        specs = self.registry.specs()

        for step in range(1, self.settings.max_agent_steps + 1):
            resp = self.llm.complete(system, messages, tools=specs)
            reply.usage["input_tokens"] += resp.usage.get("input_tokens", 0)
            reply.usage["output_tokens"] += resp.usage.get("output_tokens", 0)
            reply.steps = step
            if not resp.tool_calls:
                reply.text = resp.text.strip()
                break
            messages.append({"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls})
            for tc in resp.tool_calls:
                t0 = time.perf_counter()
                out, is_err = self.registry.call(tc.name, tc.args, ctx)
                reply.trace.append({"step": step, "tool": tc.name, "args": tc.args, "error": is_err,
                                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
                if tc.name == "search_jobs" and not is_err:
                    reply.shown_job_ids += [r["job_id"] for r in json.loads(out)["results"]]
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": out,
                                 "is_error": is_err})
        else:  # step budget exhausted: force a final answer with no tools
            messages.append({"role": "user", "content": "Step budget reached. Answer now using only results so far."})
            reply.text = self.llm.complete(system, messages).text.strip() or "Sorry, I couldn't finish that request."

        self.memory.add_turn(user_id, message, reply.text)
        return reply
