"""Skill vocabulary + alias normalisation. Used for extraction, job tagging and match scoring."""
from __future__ import annotations

import re

ALIASES = {
    "js": "javascript", "ts": "typescript", "k8s": "kubernetes", "postgres": "postgresql",
    "pg": "postgresql", "golang": "go", "node": "node.js", "nodejs": "node.js",
    "reactjs": "react", "react.js": "react", "ml": "machine learning", "dl": "deep learning",
    "nlp": "natural language processing", "llms": "llm", "llm": "llm", "gpt": "llm",
    "genai": "llm", "rag": "rag", "gcp": "google cloud", "aws": "aws", "tf": "terraform",
    "sklearn": "scikit-learn", "torch": "pytorch", "fast api": "fastapi", "ci/cd": "ci/cd",
    "cicd": "ci/cd", "vector db": "vector search", "embeddings": "vector search",
    "semantic search": "vector search", "elasticsearch": "opensearch", "es": "opensearch",
}

SKILLS = {
    "python", "javascript", "typescript", "java", "go", "rust", "c++", "sql", "react", "node.js",
    "fastapi", "django", "flask", "docker", "kubernetes", "terraform", "aws", "google cloud",
    "azure", "postgresql", "mongodb", "redis", "kafka", "spark", "airflow", "dbt", "pytorch",
    "tensorflow", "scikit-learn", "machine learning", "deep learning", "natural language processing",
    "llm", "rag", "prompt engineering", "vector search", "opensearch", "pandas", "numpy",
    "figma", "user research", "swift", "kotlin", "react native", "selenium", "pytest", "graphql",
    "rest apis", "ci/cd", "linux", "tableau", "excel", "statistics", "a/b testing", "roadmapping",
    "stakeholder management", "ui design", "prototyping", "microservices", "git",
}

_TOKEN = re.compile(r"[a-z0-9+#./]+")


def normalise(skill: str) -> str:
    s = skill.strip().lower()
    return ALIASES.get(s, s)


def extract_skills(text: str) -> list[str]:
    """Find known skills (and aliases) in free text, preserving first-seen order."""
    low = " " + re.sub(r"[,;()\n]", " ", text.lower()) + " "
    found: list[str] = []
    candidates = set(SKILLS) | set(ALIASES)
    for cand in sorted(candidates, key=len, reverse=True):
        pat = r"(?<![a-z0-9+#.])" + re.escape(cand) + r"(?![a-z0-9+#])"
        if re.search(pat, low):
            n = normalise(cand)
            if n in SKILLS and n not in found:
                found.append(n)
    return found
