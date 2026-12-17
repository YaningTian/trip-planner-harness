# Product code audit

Audit date: 2026-11-23  
Baseline: `29409bc` (`feat/harness-product-v2`)

This audit covers the product implementation. Evaluation-harness findings are
tracked separately so that product defects are not mistaken for model quality.

## Existing strengths

- Provider POIs replace model-authored names, coordinates and addresses before a
  plan can be committed.
- Harness runs persist events, tool results, artifacts and checkpoints, and use
  optimistic plan-version checks during commit.
- Tool budgets, duplicate call IDs, cancellation requests and private document
  scope have regression tests.
- Stable knowledge, historical TP-RAG data and live provider facts have distinct
  provenance labels.

## Findings and disposition

| Priority | Finding | User impact | Disposition |
|---|---|---|---|
| P0 | Unknown ticket, meal, hotel and transport prices were overwritten with zero and summed as a total budget. | A user could read an incomplete subtotal as a real trip price. | Add completeness and unknown-item metadata; UI must say “known subtotal”, never “free”. |
| P0 | Core constraints such as travellers, budget, must/avoid POIs, arrival time, diet and accessibility existed only in free text. | The planner could silently lose important requirements. | Add typed request fields, include them in tool schemas/prompts, and enforce deterministic assertions. |
| P0 | A generated plan artifact could be followed by `answer_ready`, leaving the valid artifact uncommitted. | The run could claim success while discarding the plan. | Reject artifact/outcome mismatches in the Harness state machine. |
| P1 | Plans had no machine-checkable activity time slots and route enrichment omitted timed meal stops. | Chronology and route feasibility could not be validated. | Add optional time slots with overlap/boundary checks; include located, timed meals in route nodes. |
| P1 | Date-only reuse ignored newly supplied non-date constraints. | A changed budget or must-visit request could reuse an incompatible plan. | Restrict the fast path to truly date-only changes and recompute budget metadata. |
| P1 | Conversation SQLite connections did not consistently enable WAL, foreign keys or a busy timeout. | Concurrent events and plans could encounter avoidable lock or orphan-data issues. | Standardize connection pragmas and record schema versions. |
| P1 | Legacy conversation orchestration and Harness orchestration coexist. | Similar requests can follow different business rules. | Keep compatibility routes temporarily, migrate the frontend to Harness, then deprecate the legacy orchestration path. |
| P1 | Planning, retrieval and recommendation services are large and depend on process-wide singletons. | Unit isolation and failure injection are harder than necessary. | Introduce injectable service interfaces before extracting modules; avoid a behavior-changing rewrite. |
| P1 | Run workers are process-local and cancellation is cooperative. | A process restart requires explicit resume; an in-flight provider request ends only at its timeout. | Document the single-node boundary, keep calls bounded and idempotent, and do not claim distributed execution. |
| P2 | Health and logs do not expose every external dependency with structured run/tool identifiers. | Operational diagnosis is slower. | Add component health and structured, redacted logging after correctness work. |
| P2 | Python dependencies are range-based rather than fully locked. | A fresh machine may reproduce different behavior. | Add a generated lock/constraints file and use it in CI. |

## Release-gate status

| Gate | Status | Evidence |
|---|---|---|
| Unknown costs are distinguishable from zero-cost facts. | Passed | `Budget.is_complete` and `unknown_items`; UI labels an incomplete total as a known subtotal. |
| Typed constraints survive tool calling and are checked before commit. | Passed | `TripRequest` typed fields, deterministic validation, and grounded must-visit candidate lookup. |
| Timed activities cannot overlap or violate explicit time bounds. | Passed | Planner validation and regression tests. |
| Artifact commits and side effects fail closed. | Passed | Artifact outcome fence, optimistic plan-version write, idempotent tool-call storage. |
| SQLite concurrency and deletion behaviors are covered. | Passed | WAL/foreign-key/busy-timeout setup and backend regression suite. |
| Legacy and Harness paths have a migration policy. | Passed | Deprecated legacy endpoints and `docs/LEGACY_API_DEPRECATION.md`. |
| Observability and health show dependency state without exposing secrets. | Passed | Structured redacted events and component health endpoints. |
| Backend tests, frontend tests and production build. | Passed on 2026-11-23 | Backend: 143 passed; frontend: 18 passed; production build passed. |
| Tracked-file secret scan. | Passed on 2026-11-23 | No credentials or private keys matched the release scan. |
| Dependency vulnerability audit. | Passed on 2026-11-23 | Refreshed the affected virtualenv packages to the already-pinned `dnspython==2.9.2` and `soupsieve==4.1.3`, upgraded build-tool `pip` to 26.3, then ran `pip check` and `pip-audit --local`: no known vulnerabilities. |

