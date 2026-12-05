# Resume bullets + interview prep (not required to ship; delete before publishing if you prefer)

## Resume (pick 3–4; only claim what you can demo)
**JobPilot — LLM job-matching agent** | Python, FastAPI, SQLite, Claude API (tool use), pytest, Docker | github.com/DivyangVegda/jobpilot-llm-agent
- Built a tool-using LLM agent (6 tools, bounded loop, tracing) with persistent profile, rolling-summary conversation memory and embedded long-term memory; swappable Claude / offline mock providers.
- Implemented hybrid retrieval (BM25 + dense, reciprocal rank fusion) with an explainable 8-feature reranker and like/dislike personalisation; incremental indexing re-embeds only changed postings (content-hash diff + SQLite cache) to handle daily-changing jobs.
- Designed structured-output pipeline (forced tool call → pydantic validation → error-feedback retry) for reliable profile extraction.
- Built an eval harness (nDCG/MRR/P@k, groundedness, constraint and tool-use checks, optional LLM-as-judge) wired into CI as a regression gate; it caught a real extraction bug. 24 tests, FastAPI service, Docker, GitHub Actions.

(Run `python -m evals.run_eval` yourself and quote your own numbers. Say "synthetic data" if asked.)

## Likely questions → short answers
1. **Why hybrid, why RRF?** Lexical + semantic cover each other's failures; RRF needs no score normalisation.
2. **How do you handle jobs changing daily?** Hash-diff sync; embed only changes; tombstone expired; cache embeddings. Scale: ANN store + queue.
3. **How does the agent remember?** Three layers: persisted structured profile, rolling summary after N messages, embedded facts recalled by similarity.
4. **How do you stop hallucinated jobs?** Prompt rule + all job data only from tools + eval checks cited ids ⊆ tool results.
5. **LLM returns invalid JSON?** Forced tool call, pydantic validation, feed error back, max retries, then raise.
6. **How would you evaluate quality in production?** Offline labelled set (nDCG), online like/dislike/click, LLM-judge on sampled traces, prompt versions logged with every reply.
7. **What would break at 10M jobs?** In-memory BM25/numpy; move to OpenSearch + HNSW; two-stage ranking with a learned reranker.
8. **Weak points?** Synthetic data, hand-set weights, rule-based mock. Know these and say them first.
9. **Walk me through one `/chat` turn.** `agent.py:chat` → system prompt build → LLM → tool calls → validated → results back → final text → memory write/compaction.
