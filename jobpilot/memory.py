"""Agent memory.

Short-term : last N messages verbatim (SQLite). When the window overflows, older turns are summarised
             by the LLM into a rolling summary (conversation compaction).
Long-term  : explicit facts ("I can't relocate", "I dislike fintech") embedded and recalled by similarity.
Profile    : structured UserProfile persisted per user (see store.py).
"""
from __future__ import annotations

import numpy as np

from .config import Settings
from .embeddings import Embedder
from .llm import LLM
from .store import Store


class Memory:
    def __init__(self, store: Store, embedder: Embedder, llm: LLM, settings: Settings):
        self.store, self.embedder, self.llm, self.s = store, embedder, llm, settings

    def history(self, user_id: str) -> list[dict]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in self.store.messages(user_id)]
        while msgs and msgs[0]["role"] != "user":  # providers require a user-first transcript
            msgs.pop(0)
        return msgs

    def add_turn(self, user_id: str, user_msg: str, assistant_msg: str) -> None:
        self.store.add_message(user_id, "user", user_msg)
        self.store.add_message(user_id, "assistant", assistant_msg)
        self.compact(user_id)

    def compact(self, user_id: str) -> bool:
        rows = self.store.messages(user_id)
        if len(rows) <= self.s.short_term_window:
            return False
        keep = self.s.short_term_window // 2
        old = rows[:-keep]
        transcript = (self.store.get_summary(user_id) + "\n" if self.store.get_summary(user_id) else "") + \
            "\n".join(f"{m['role']}: {m['content']}" for m in old)
        resp = self.llm.complete(
            system="Summarise this conversation in under 120 words. Keep user constraints, preferences and "
                   "job ids they reacted to. Output only the summary.",
            messages=[{"role": "user", "content": transcript}], max_tokens=300)
        self.store.save_summary(user_id, resp.text.strip())
        self.store.delete_messages_upto(user_id, old[-1]["id"])
        return True

    def remember(self, user_id: str, fact: str) -> None:
        self.store.add_memory(user_id, fact, self.embedder.embed([fact])[0])

    def recall(self, user_id: str, query: str, k: int = 3, min_sim: float = 0.15) -> list[str]:
        mems = self.store.memories(user_id)
        if not mems:
            return []
        q = self.embedder.embed([query])[0]
        scored = sorted(((float(v @ q), t) for t, v in mems), reverse=True)
        return [t for s, t in scored[:k] if s >= min_sim]
