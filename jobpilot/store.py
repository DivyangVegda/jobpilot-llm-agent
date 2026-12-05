"""SQLite persistence: jobs, cached embeddings, users, conversation, long-term memory, feedback."""
from __future__ import annotations

import hashlib
import sqlite3
import threading
from typing import Iterable, Literal, Optional

import numpy as np

from .models import Job, UserProfile, utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, status TEXT, hash TEXT, posted_at TEXT, json TEXT);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
CREATE TABLE IF NOT EXISTS embeddings(job_id TEXT PRIMARY KEY, hash TEXT, model TEXT, vec BLOB);
CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, profile TEXT, summary TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, role TEXT, content TEXT, ts TEXT);
CREATE INDEX IF NOT EXISTS msg_user ON messages(user_id, id);
CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, text TEXT, vec BLOB, ts TEXT);
CREATE TABLE IF NOT EXISTS feedback(user_id TEXT, job_id TEXT, label TEXT, ts TEXT, PRIMARY KEY(user_id, job_id));
"""

UpsertResult = Literal["inserted", "updated", "unchanged"]


def job_hash(job: Job) -> str:
    """Hash of the fields that affect retrieval. `posted_at`/status changes don't force re-embedding."""
    payload = "|".join([job.title, job.company, job.location, str(job.remote), job.description,
                        ",".join(sorted(job.skills)), str(job.salary_min), str(job.salary_max), job.seniority])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class Store:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.executescript(SCHEMA)

    # ---- jobs ----
    def upsert_job(self, job: Job) -> UpsertResult:
        h = job_hash(job)
        with self.lock:
            row = self.conn.execute("SELECT hash, status FROM jobs WHERE id=?", (job.id,)).fetchone()
            self.conn.execute(
                "INSERT INTO jobs(id,status,hash,posted_at,json) VALUES(?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET status=excluded.status, hash=excluded.hash, "
                "posted_at=excluded.posted_at, json=excluded.json",
                (job.id, job.status, h, job.posted_at.isoformat(), job.model_dump_json()),
            )
            self.conn.commit()
        if row is None:
            return "inserted"
        return "unchanged" if (row["hash"] == h and row["status"] == job.status) else "updated"

    def upsert_jobs(self, jobs: Iterable[Job]) -> dict[str, int]:
        counts = {"inserted": 0, "updated": 0, "unchanged": 0}
        for j in jobs:
            counts[self.upsert_job(j)] += 1
        return counts

    def expire_job(self, job_id: str) -> bool:
        with self.lock:
            row = self.conn.execute("SELECT json FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row:
                return False
            job = Job.model_validate_json(row["json"])
            job.status = "expired"
            self.upsert_job(job)
            return True

    def get_job(self, job_id: str) -> Optional[Job]:
        with self.lock:
            row = self.conn.execute("SELECT json FROM jobs WHERE id=?", (job_id,)).fetchone()
        return Job.model_validate_json(row["json"]) if row else None

    def active_jobs(self) -> list[Job]:
        with self.lock:
            rows = self.conn.execute("SELECT json FROM jobs WHERE status='active'").fetchall()
        return [Job.model_validate_json(r["json"]) for r in rows]

    def job_hashes(self) -> dict[str, str]:
        with self.lock:
            return {r["id"]: r["hash"] for r in self.conn.execute("SELECT id,hash FROM jobs WHERE status='active'")}

    def count_jobs(self, status: str = "active") -> int:
        with self.lock:
            return self.conn.execute("SELECT COUNT(*) c FROM jobs WHERE status=?", (status,)).fetchone()["c"]

    # ---- embedding cache ----
    def get_embeddings(self, model: str) -> dict[str, tuple[str, np.ndarray]]:
        with self.lock:
            rows = self.conn.execute("SELECT job_id,hash,vec FROM embeddings WHERE model=?", (model,)).fetchall()
        return {r["job_id"]: (r["hash"], np.frombuffer(r["vec"], dtype=np.float32).copy()) for r in rows}

    def put_embedding(self, job_id: str, h: str, model: str, vec: np.ndarray) -> None:
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO embeddings VALUES(?,?,?,?)",
                              (job_id, h, model, vec.astype(np.float32).tobytes()))
            self.conn.commit()

    # ---- users / profile ----
    def get_profile(self, user_id: str) -> UserProfile:
        with self.lock:
            row = self.conn.execute("SELECT profile FROM users WHERE id=?", (user_id,)).fetchone()
        return UserProfile.model_validate_json(row["profile"]) if row else UserProfile()

    def save_profile(self, user_id: str, profile: UserProfile) -> None:
        with self.lock:
            self.conn.execute(
                "INSERT INTO users(id,profile) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET profile=excluded.profile",
                (user_id, profile.model_dump_json()))
            self.conn.commit()

    def get_summary(self, user_id: str) -> str:
        with self.lock:
            row = self.conn.execute("SELECT summary FROM users WHERE id=?", (user_id,)).fetchone()
        return row["summary"] if row else ""

    def save_summary(self, user_id: str, summary: str) -> None:
        with self.lock:
            self.conn.execute(
                "INSERT INTO users(id,profile,summary) VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET summary=excluded.summary",
                (user_id, UserProfile().model_dump_json(), summary))
            self.conn.commit()

    # ---- conversation ----
    def add_message(self, user_id: str, role: str, content: str) -> None:
        with self.lock:
            self.conn.execute("INSERT INTO messages(user_id,role,content,ts) VALUES(?,?,?,?)",
                              (user_id, role, content, utcnow().isoformat()))
            self.conn.commit()

    def messages(self, user_id: str) -> list[dict]:
        with self.lock:
            rows = self.conn.execute("SELECT id,role,content FROM messages WHERE user_id=? ORDER BY id", (user_id,)).fetchall()
        return [dict(r) for r in rows]

    def delete_messages_upto(self, user_id: str, max_id: int) -> None:
        with self.lock:
            self.conn.execute("DELETE FROM messages WHERE user_id=? AND id<=?", (user_id, max_id))
            self.conn.commit()

    # ---- long-term memory ----
    def add_memory(self, user_id: str, text: str, vec: np.ndarray) -> None:
        with self.lock:
            self.conn.execute("INSERT INTO memories(user_id,text,vec,ts) VALUES(?,?,?,?)",
                              (user_id, text, vec.astype(np.float32).tobytes(), utcnow().isoformat()))
            self.conn.commit()

    def memories(self, user_id: str) -> list[tuple[str, np.ndarray]]:
        with self.lock:
            rows = self.conn.execute("SELECT text,vec FROM memories WHERE user_id=?", (user_id,)).fetchall()
        return [(r["text"], np.frombuffer(r["vec"], dtype=np.float32).copy()) for r in rows]

    # ---- feedback ----
    def set_feedback(self, user_id: str, job_id: str, label: str) -> None:
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO feedback VALUES(?,?,?,?)",
                              (user_id, job_id, label, utcnow().isoformat()))
            self.conn.commit()

    def feedback(self, user_id: str) -> dict[str, str]:
        with self.lock:
            rows = self.conn.execute("SELECT job_id,label FROM feedback WHERE user_id=?", (user_id,)).fetchall()
        return {r["job_id"]: r["label"] for r in rows}
