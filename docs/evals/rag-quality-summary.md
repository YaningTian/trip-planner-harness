# RAG quality and latency summary

Evaluation date: 2026-10-26  
Collection alias: `travel_knowledge_current` → `travel_knowledge_v4`

## v4 hierarchy

- v3 child chunks copied without re-embedding: 454,680.
- TP-RAG trajectory parent profiles embedded: 33,026.
- v4 total points: 487,706.
- SQLite chunk/profile counts and 16 random copied vectors were verified before cutover.
- The v3 collection and the embedded index remain available for rollback.

Planning queries use city/day filtering on clean trajectory parents, rerank and MMR to select up to 12 parents, then retrieve one supporting child chunk per selected trajectory. TP-RAG is always labelled as an unverified historical reference.

## TP-RAG frozen test (1,855 queries)

Two independent fixed-hash test runs produced the same quality results:

- Candidate HitRate@20: 1.000 (target ≥ 0.98)
- Precision@5: 0.666 (target ≥ 0.60)
- HitRate@5: 1.000 (target ≥ 0.90)
- MRR@5: 0.888 (target ≥ 0.70)
- nDCG@5: 0.717 (target ≥ 0.60)
- City/day constraint accuracy: 1.000 (target ≥ 0.98)
- Top-5 near-duplicate rate: 0.026 (target ≤ 0.20)

The second run's TP search P95 was 303ms. The first cold-adjacent run was 403ms; the formal warmed production benchmark below is the performance gate.

## Project gold set (240 queries)

Two independent runs passed all production-composition gates:

- Recall@5: 1.000
- MRR@10: 0.996
- nDCG@10: 0.997
- Multi-answer Precision@5: 0.887
- Citation traceability: 1.000
- Verified-source rate for rules: 1.000
- Live/no-answer routing accuracy: 0.900
- TP-RAG sources missing the historical-reference warning: 0

## Warmed benchmark

- Qdrant query P50/P95: 13.1ms / 78.1ms (target P95 < 200ms)
- Full embedding + retrieval + rerank P50/P95: 278.6ms / 346.0ms (target P95 < 400ms)

## Development ablations

- Removing parent retrieval substantially reduced Precision@5 (0.354) and nDCG@5 (0.370).
- Removing reranking reduced Precision@5 to 0.546 and increased near duplicates to 0.298.
- Removing MMR increased near duplicates from 0.021 to 0.057.
- Removing raw fallback did not change the development set result, so it remains a guarded degradation path rather than a normal source.

The parent-only weight grid proposed an extreme quality-heavy setting, but it does not evaluate the final POI-plus-trajectory composition. The validated default `0.30 / 0.30 / 0.30 / 0.10` (RRF/reranker/facets/quality) was retained.

Raw inputs, per-query outputs, checkpoints and detailed reports remain under `/disk/yaningtian/trip-planner/evals` and are not committed.
