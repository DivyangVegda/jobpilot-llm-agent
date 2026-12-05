import pytest

from jobpilot.agent import Agent
from jobpilot.config import Settings
from jobpilot.llm import MockLLM
from jobpilot.service import JobSearchService
from jobpilot.store import Store
from jobpilot.synth import generate_jobs


@pytest.fixture()
def store():
    s = Store(":memory:")
    s.upsert_jobs(generate_jobs(200, seed=3))
    return s


@pytest.fixture()
def service(store):
    return JobSearchService(store)


@pytest.fixture()
def agent(service, store):
    return Agent(MockLLM(), service, store, Settings())
