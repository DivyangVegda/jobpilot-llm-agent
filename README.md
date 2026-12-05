# JobPilot — an LLM job-matching agent

[![ci](https://github.com/DivyangVegda/jobpilot-llm-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/DivyangVegda/jobpilot-llm-agent/actions)

A conversational agent that builds a user's profile through chat, then matches them to jobs using **hybrid
semantic search + explainable reranking + personalisation**, over a corpus that changes every day.
It runs **fully offline** (deterministic `MockLLM`, hashing embedder) and switches to **Claude** by setting one env var.

```
 user msg ──► Agent loop (≤6 steps, tracing, token usage)
               │  system prompt = profile + recalled memories + conversation summary
               ├─► LLM (Anthropic tool use | MockLLM)
               └─► ToolRegistry (pydantic-validated args, errors returned to the model)
                     ├ update_profile ─► structured extraction (forced tool call → validate → self-repair)
                     ├ search_jobs ───► JobSearchService
                     │                    BM25 ─┐
                     │                          ├─ RRF fusion ─► feature reranker ─► personalisation
                     │                    dense ┘     (hard filters: remote / location / salary)
                     ├ record_feedback ─► like/dislike steers future ranking
                     ├ explain_match / get_job / remember
 Store (SQLite): jobs · embedding cache · users · messages · long-term memory · feedback
```

## Mapping to the Elip AI internship JD

| JD requirement | Where it lives |
|---|---|
| LLM agents that use tools and remember context | `agent.py`, `tools.py`, `memory.py` (rolling summary compaction + long-term fact recall + persisted profile) |
| Match people to jobs: retrieval, ranking, personalisation | `retrieval.py` (RRF), `ranking.py` (8 explainable features), `service.py` (like/dislike preference vector) |
| Semantic search over millions of daily-changing postings | `index.py`: incremental BM25 + vector index, content-hash diffing, SQLite embedding cache, expiry handling |
| Evaluate and improve LLM output quality | `evals/`: nDCG/MRR/P@k/R@k ablations, groundedness/constraint/tool-use checks, optional LLM-as-judge, CI quality gate |
| Ship reliable backend features | `api.py` (FastAPI), validation, idempotent ingest, step budget, Dockerfile, GitHub Actions CI, 24 tests |
| Prompting, tool use, structured outputs | `prompts.py` (versioned), `tools.py`, `structured.py` |

## Quickstart

```bash
pip install -r requirements.txt
python -m jobpilot.cli seed --n 600        # synthetic postings
python -m pytest                           # 24 tests
python -m evals.run_eval                   # retrieval ablation + agent checks
python -m jobpilot.cli chat --trace        # talk to the agent (offline mock)
uvicorn jobpilot.api:app --reload          # http://localhost:8000/docs
```

Use a real model: `cp .env.example .env`, set `ANTHROPIC_API_KEY` (and `export $(cat .env | xargs)`).
Better embeddings: `pip install sentence-transformers` and `JOBPILOT_EMBEDDER=st`.
Docker: `docker build -t jobpilot . && docker run -p 8000:8000 jobpilot`.

### API
| Endpoint | Purpose |
|---|---|
| `POST /chat` `{user_id, message}` | agent turn → reply, tool trace, job ids, token usage |
| `GET /search?q=&mode=bm25\|dense\|hybrid&remote_only=&min_salary=` | search with per-feature score breakdown |
| `POST /jobs/ingest` | bulk upsert; unchanged postings are **not** re-embedded |
| `POST /jobs/{id}/expire` | remove a posting from the live index |
| `POST /feedback` | like / dislike |
| `GET /users/{id}/profile`, `GET /health` | profile, liveness |

## Design decisions (good interview material)

* **Hybrid retrieval + RRF.** BM25 catches exact terms (`FastAPI`, `k8s`), dense catches paraphrase. RRF fuses *ranks*, so no score calibration is needed.
* **Reranker is features, not a black box.** skills overlap, title, seniority, location, salary, recency, retrieval score, personalisation. Weights live in `config.py`; every result returns a breakdown and human-readable reasons. Hard constraints (remote, salary) are *filters*, never soft scores.
* **Daily churn.** `HybridIndex.sync()` diffs content hashes: only new/edited jobs are embedded, expired ones are removed, embeddings persist in SQLite. Test: `test_incremental_sync_only_embeds_changes`.
* **Structured outputs that don't break.** Force a tool call whose schema is a pydantic model, validate, and on failure feed the exact validation error back to the model for a bounded retry (`structured.py`).
* **Tool errors go to the model, not the user.** Bad args / unknown tools / exceptions become `is_error` tool results so the model can self-correct. A step budget prevents runaway loops.
* **Grounding by construction.** The prompt forbids unsourced job facts; evals verify every cited job id was returned by a tool that turn.
* **Provider abstraction.** `LLM` protocol with Anthropic and Mock implementations → CI needs no API key and agent logic is unit-testable.

## Evaluation

`python -m evals.run_eval` (600 synthetic jobs, 20 graded queries, hashing embedder):

```
config              nDCG@10      MRR      P@5     R@10
bm25 only             0.972    1.000    1.000    0.142
dense only            0.976    1.000    1.000    0.144
hybrid (RRF)          0.975    1.000    1.000    0.144
hybrid + rerank       0.986    1.000    1.000    0.144
```

**Read this honestly.** The corpus is synthetic and templated, so the task is easy and the metrics are near
ceiling (R@10 is low only because each query has ~50 relevant jobs). The numbers show the *harness works and
the reranker helps*, not that this beats production systems. To make it meaningful: ingest real postings,
hand-label 50–100 queries, and use `JOBPILOT_EMBEDDER=st`. The harness already supports it.
Writing the agent evals also caught a real bug (the profile extractor missed "remote LLM engineer roles" as a
remote-only preference); that regression is now covered by the quality gate in `tests/test_evals.py`.

## Limitations / what I'd do next
* Index is in-process numpy + dict BM25: fine to ~10⁵ docs. For millions: pgvector/Qdrant (ANN/HNSW) + OpenSearch, with the same `sync()` diff logic driven by a queue.
* `MockLLM` is rule-based; real agent quality should be tracked with `llm_judge` over logged conversations.
* Learned reranker (LightGBM/cross-encoder) trained on like/dislike logs; currently hand-set weights.
* Auth, rate limiting, and async LLM calls / streaming in the API.

## Project layout
```
jobpilot/  config models skills text embeddings store index retrieval ranking service
           llm structured prompts profile_extract memory tools agent synth factory api cli
evals/     dataset metrics judge run_eval
tests/     index ranking structured agent api evals
```

## License
MIT
