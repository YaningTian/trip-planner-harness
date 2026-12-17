# Product Harness smoke evaluation — 2026-11-23

This is a small engineering smoke test, not yet a resume-ready headline result.
It evaluates the production Harness state machine with live providers and the
`deepseek-flash` model on 10 project-specific cases. Raw prompts, provider
responses and checkpoints remain outside Git under the configured `/disk` eval
directory.

## Reproducibility

- Run: `product-smoke-v2`
- Configuration fingerprint: `ff9b3ab57d272367`
- Coverage: 10/10 (100%)
- LLM requests: 26
- Tokens: 91,112 total (85,426 prompt; 5,686 completion)
- Average model turns: 2.6
- Average executed tool calls: 2.1
- Latency: P50 12,022 ms; P95 70,496 ms

The fingerprint covers the task set, model, tool protocol, system prompt,
Harness runtime, tool registry and grounded planner implementation. The task
dates are rendered from recorded relative-date templates at execution time.

## Quality results

| Metric | Result |
| --- | ---: |
| Task success | 90.0% |
| Outcome correctness | 100% |
| Required-tool recall | 100% |
| Domain-tool precision | 95.0% |
| Forbidden-tool pass rate | 100% |
| Tool argument validity | 100% |
| Plan schema pass rate | 100% |
| Hard-constraint pass rate | 100% |
| POI grounding rate | 100% |
| Budget-integrity pass rate | 100% |

The only failed case asked for stable reservation guidance. The Agent correctly
used RAG and answered successfully, but also performed an unnecessary POI
search. The strict efficiency grader therefore records the case as failed. We
retain this failure instead of relabeling the extra call as correct.

## Before/after check

The initial run completed all 10 cases but scored 50% task success, 63.3%
domain-tool precision, 2.5 average executed calls and 95,032 tokens. Trace
inspection found that the Agent continued querying after a valid plan or travel
recommendation artifact already existed. An artifact result fence now permits
only the complementary artifact for combined requests or `finish_run`. The
second run increased task success to 90%, increased domain-tool precision to
95%, and reduced average calls and token use. All 130 backend tests and all 18
frontend tests passed after the change.

## Reporting boundary

Do not present the 90% smoke result alone as a resume metric: ten cases are too
few for a stable estimate. A resume statement should use the frozen 150-case
project smoke set (or larger), report coverage and confidence intervals, retain
this strict tool-efficiency rule, and separately report the existing public
benchmark and RAG frozen-test results.
