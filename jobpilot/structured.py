"""Structured outputs: force a tool call whose schema is a pydantic model, validate, and self-repair.

If validation fails, the exact pydantic error is fed back to the model as an error tool_result and the
model retries (bounded). This is the reliable-JSON pattern that works across providers.
"""
from __future__ import annotations

from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

from .llm import LLM, ToolCall

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    pass


def tool_name_for(schema: Type[BaseModel]) -> str:
    return "emit_" + schema.__name__.lower()


def extract_structured(llm: LLM, schema: Type[T], text: str, instruction: str, max_retries: int = 2) -> T:
    name = tool_name_for(schema)
    tool = {"name": name, "description": f"Return the {schema.__name__} extracted from the text.",
            "input_schema": schema.model_json_schema()}
    messages: list[dict] = [{"role": "user", "content": text}]
    last_error = "model did not call the tool"
    for _ in range(max_retries + 1):
        resp = llm.complete(system=instruction, messages=messages, tools=[tool], tool_choice=name, max_tokens=800)
        call: ToolCall | None = next((c for c in resp.tool_calls if c.name == name), None)
        if call is None:
            last_error = "no tool call returned"
            messages.append({"role": "user", "content": f"You must call {name}."})
            continue
        try:
            return schema.model_validate(call.args)
        except ValidationError as e:
            last_error = str(e)
            messages.append({"role": "assistant", "content": resp.text, "tool_calls": [call]})
            messages.append({"role": "tool", "tool_call_id": call.id, "name": name, "is_error": True,
                             "content": f"Validation failed, fix these fields and call {name} again:\n{e}"})
    raise StructuredOutputError(last_error)
