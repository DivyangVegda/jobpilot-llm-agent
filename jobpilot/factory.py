from __future__ import annotations

from typing import Optional

from .agent import Agent
from .config import Settings
from .llm import AnthropicLLM, LLM, MockLLM
from .service import JobSearchService
from .store import Store


def make_llm(settings: Settings) -> LLM:
    if settings.anthropic_api_key:
        return AnthropicLLM(settings.anthropic_api_key, settings.anthropic_model)
    return MockLLM()


def build(settings: Optional[Settings] = None, llm: Optional[LLM] = None) -> tuple[Agent, JobSearchService, Store]:
    settings = settings or Settings()
    store = Store(settings.db_path)
    service = JobSearchService(store, settings=settings)
    agent = Agent(llm or make_llm(settings), service, store, settings)
    return agent, service, store
