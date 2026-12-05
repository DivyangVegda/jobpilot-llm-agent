"""Provider-agnostic LLM interface.

* `AnthropicLLM`  - real model via the Anthropic Messages API (tool use, forced tool choice).
* `MockLLM`       - deterministic rule-based stand-in so the agent loop, tests and CI run offline.

Internal message format (provider-neutral):
  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [ToolCall, ...]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str, "is_error": bool}
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional, Protocol

from .profile_extract import heuristic_profile
from .skills import extract_skills


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})


class LLM(Protocol):
    def complete(self, system: str, messages: list[dict], tools: Optional[list[dict]] = None,
                 tool_choice: Optional[str] = None, max_tokens: int = 1024) -> LLMResponse: ...


# --------------------------------------------------------------------------- Anthropic
class AnthropicLLM:
    def __init__(self, api_key: str, model: str):
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key, max_retries=3, timeout=60.0)

    @staticmethod
    def _convert(messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls", []):
                    blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.args})
                out.append({"role": "assistant", "content": blocks or m["content"]})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"],
                         "is_error": bool(m.get("is_error"))}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)  # parallel tool results share one user turn
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    def complete(self, system, messages, tools=None, tool_choice=None, max_tokens=1024) -> LLMResponse:
        kwargs: dict = dict(model=self.model, system=system, messages=self._convert(messages), max_tokens=max_tokens)
        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = {"type": "tool", "name": tool_choice}
        r = self.client.messages.create(**kwargs)
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in r.content if b.type == "tool_use"]
        return LLMResponse(text, calls, {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens})


# --------------------------------------------------------------------------- Mock
JOB_ID = r"job-\d+"


class MockLLM:
    """Deterministic policy: decide tools from keywords, then summarise tool results. Not smart - testable."""

    def __init__(self):
        self.calls = 0

    def complete(self, system, messages, tools=None, tool_choice=None, max_tokens=1024) -> LLMResponse:
        self.calls += 1
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=0)
        user_text = messages[last_user]["content"] if messages else ""
        tool_msgs = [m for m in messages[last_user + 1:] if m["role"] == "tool"]

        if tool_choice and tool_choice.startswith("emit_userprofile"):
            return LLMResponse(tool_calls=[ToolCall(f"mock_{self.calls}", tool_choice,
                                                    json.loads(heuristic_profile(user_text).model_dump_json()))])
        if not tools:  # summarisation / plain text
            return LLMResponse(text=("Summary of earlier conversation: " + user_text)[:600])
        if tool_msgs:
            return LLMResponse(text=self._answer(tool_msgs))
        return LLMResponse(tool_calls=self._plan(user_text))

    def _plan(self, text: str) -> list[ToolCall]:
        low, calls = text.lower(), []

        def add(name, args):
            calls.append(ToolCall(f"mock_{self.calls}_{len(calls)}", name, args))

        for m in re.finditer(rf"(?:not interested in|dislike|hide|pass on)\s+({JOB_ID})", low):
            add("record_feedback", {"job_id": m.group(1), "label": "dislike"})
        for m in re.finditer(rf"(?:\blike|love|save|interested in)\s+({JOB_ID})", low):
            if not any(c.args.get("job_id") == m.group(1) for c in calls):
                add("record_feedback", {"job_id": m.group(1), "label": "like"})
        if calls:
            return calls
        m = re.search(rf"(?:tell me about|details (?:on|for)|explain|why)\D*({JOB_ID})", low)
        if m:
            add("explain_match", {"job_id": m.group(1)})
            return calls
        if re.search(r"\bremember\b", low):
            add("remember", {"fact": text})
        if extract_skills(text) or re.search(r"\b(i am|i'm|i have|years|my background)\b", low):
            add("update_profile", {"text": text})
        add("search_jobs", {"query": text, "limit": 5})
        return calls

    @staticmethod
    def _answer(tool_msgs: list[dict]) -> str:
        parts = []
        for m in tool_msgs:
            try:
                data = json.loads(m["content"])
            except json.JSONDecodeError:
                continue
            if not data.get("ok", False):
                parts.append(f"I couldn't complete a step ({m['name']}): {data.get('error', 'unknown error')}.")
            elif m["name"] == "search_jobs":
                res = data.get("results", [])
                if not res:
                    parts.append("I found no active jobs matching that. Try loosening location or salary filters.")
                else:
                    lines = ["Here are the best matches right now:"]
                    for i, r in enumerate(res, 1):
                        lines.append(f"{i}. {r['title']} at {r['company']} ({r['job_id']}) - {r['location']}"
                                     f"{', remote' if r['remote'] else ''}; why: {'; '.join(r['reasons'])}.")
                    parts.append("\n".join(lines))
            elif m["name"] == "record_feedback":
                parts.append(f"Noted - I'll {'show more like' if data['label'] == 'like' else 'stop showing'} {data['job_id']}.")
            elif m["name"] == "explain_match":
                parts.append(f"{data['title']} ({data['job_id']}): " + "; ".join(data["reasons"]) + ".")
            elif m["name"] == "update_profile":
                pass  # silent; search results carry the answer
            elif m["name"] == "remember":
                parts.append("Got it, I'll remember that.")
        return "\n".join(parts) or "Done."
