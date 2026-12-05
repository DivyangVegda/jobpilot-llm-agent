"""JobSearchService: retrieval -> rerank -> personalise. The single entry point used by tools/API/evals."""
from __future__ import annotations

from typing import Optional

from .config import Settings
from .embeddings import Embedder, get_embedder
from .index import HybridIndex
from .models import Filters, ScoredJob, UserProfile
from .ranking import Ranker, preference_vector
from .retrieval import Mode, retrieve
from .store import Store


class JobSearchService:
    def __init__(self, store: Store, embedder: Optional[Embedder] = None, settings: Optional[Settings] = None):
        self.settings = settings or Settings()
        self.store = store
        self.embedder = embedder or get_embedder(self.settings.embedder)
        self.index = HybridIndex(store, self.embedder)
        self.ranker = Ranker(self.settings)
        self.index.sync()

    def refresh(self) -> dict[str, int]:
        return self.index.sync()

    def search(self, query: str, profile: Optional[UserProfile] = None, filters: Optional[Filters] = None,
               user_id: Optional[str] = None, k: int = 10, mode: Mode = "hybrid", rerank: bool = True,
               use_profile_in_query: bool = True) -> list[ScoredJob]:
        profile = profile or UserProfile()
        q = query
        if use_profile_in_query:
            q = " ".join([query, " ".join(profile.target_titles), " ".join(profile.skills)]).strip()

        feedback = self.store.feedback(user_id) if user_id else {}
        hits = retrieve(self.index, q, filters, k=max(50, k * 5), mode=mode)
        hits = [h for h in hits if feedback.get(h[0]) != "dislike"]  # never resurface rejected jobs
        if not rerank:
            return [ScoredJob(job=self.index.jobs[j], score=s) for j, s, _ in hits[:k]]

        liked = [self.index.vec.vecs[j] for j, l in feedback.items() if l == "like" and j in self.index.vec.vecs]
        disliked_ids = [j for j, l in feedback.items() if l == "dislike"]
        disliked = [self.index.vec.vecs[j] for j in disliked_ids if j in self.index.vec.vecs]
        disliked_cos = {j.company for jid in disliked_ids if (j := self.store.get_job(jid))}
        ranked = self.ranker.rank([(self.index.jobs[j], s) for j, s, _ in hits], profile,
                                  self.index.vec.vecs, preference_vector(liked, disliked), disliked_cos)
        return ranked[:k]
