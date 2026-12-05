"""Rule-based profile extractor. Used by MockLLM and as the offline fallback for structured extraction."""
from __future__ import annotations

import re

from .models import UserProfile
from .skills import extract_skills

CITIES = ["bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune", "chennai", "london", "berlin",
          "new york", "san francisco", "austin", "toronto", "singapore", "remote"]
TITLE_RE = re.compile(
    r"\b(backend|back-end|frontend|front-end|full[- ]?stack|machine learning|ml|data|devops|llm|ai|mobile|"
    r"qa|product|ux|ui|software)\s+(engineer|developer|scientist|analyst|manager|designer|intern)\b")


def heuristic_profile(text: str) -> UserProfile:
    low = text.lower()
    data: dict = {"skills": extract_skills(text)}

    m = re.search(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)", low)
    if m:
        data["years_experience"] = float(m.group(1))
    for kw, lvl in (("intern", "intern"), ("fresher", "junior"), ("junior", "junior"), ("senior", "senior"),
                    ("staff", "lead"), ("lead", "lead"), ("mid-level", "mid")):
        if re.search(rf"\b{kw}\b", low):
            data["seniority"] = lvl
            break
    if re.search(r"(remote[- ]only|fully remote|only remote|must be remote|remote please|"
                 r"\bremote\b(?:\s+[\w.+#-]+){0,3}\s+(?:roles?|jobs?|work|positions?|opportunit\w+))", low):
        data["remote_only"] = True
    m = re.search(r"(?:salary|pay|earn|at least|minimum|min|above|\$)[^\d]{0,15}(\d{2,3})\s*k\b", low) or \
        re.search(r"(?:salary|pay|at least|minimum|\$)[^\d]{0,15}(\d{2,3}),?(\d{3})\b", low)
    if m:
        data["min_salary"] = int(m.group(1)) * 1000 if len(m.groups()) == 1 or m.group(2) is None else int(m.group(1) + m.group(2))
    data["locations"] = [c for c in CITIES if c != "remote" and c in low]
    data["target_titles"] = [" ".join(t.split()) for t in TITLE_RE.findall(low) and
                             [f"{a} {b}" for a, b in TITLE_RE.findall(low)]]
    return UserProfile(**data)
