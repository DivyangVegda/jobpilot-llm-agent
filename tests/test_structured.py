import pytest

from jobpilot.llm import LLMResponse, ToolCall
from jobpilot.models import UserProfile
from jobpilot.structured import StructuredOutputError, extract_structured


class Flaky:
    """Returns invalid output first, valid after the validation error is fed back."""
    def __init__(self, bad=1): self.bad, self.seen = bad, []
    def complete(self, system, messages, tools=None, tool_choice=None, max_tokens=0):
        self.seen.append(messages)
        args = {"years_experience": -5} if len(self.seen) <= self.bad else {"years_experience": 2, "skills": ["Python", "python"]}
        return LLMResponse(tool_calls=[ToolCall("1", tool_choice, args)])


def test_repairs_after_validation_error_and_feeds_error_back():
    llm = Flaky(bad=1)
    out = extract_structured(llm, UserProfile, "2 years python", "extract")
    assert out.years_experience == 2 and out.skills == ["python"]  # validator dedupes
    assert any(m["role"] == "tool" and m["is_error"] for m in llm.seen[1])


def test_gives_up_after_retries():
    with pytest.raises(StructuredOutputError):
        extract_structured(Flaky(bad=99), UserProfile, "x", "extract", max_retries=2)


def test_profile_merge_is_non_destructive():
    a = UserProfile(skills=["python"], min_salary=50000)
    b = a.merge(UserProfile(skills=["go"], years_experience=3))
    assert b.skills == ["python", "go"] and b.min_salary == 50000 and b.years_experience == 3
