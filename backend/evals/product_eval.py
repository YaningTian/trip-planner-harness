"""Production-state-machine evaluation for the Trip Agent Harness.

The benchmark intentionally invokes :class:`HarnessRuntime` rather than a second
prompt-only agent. Provider calls are live, so execution requires an explicit
confirmation flag and writes resumable per-case checkpoints outside Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import math
from dataclasses import dataclass, field
from datetime import timedelta
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent_runtime.llm import LLMClient
from app.config import get_settings
from app.harness.context import SYSTEM_PROMPT
from app.harness.models import RunStatus
from app.harness.runtime import HarnessRuntime
from app.models.schemas import TripPlan
from app.services.conversation_service import ConversationService
from app.services.date_resolver import china_today
from app.services.rag_service import get_rag_service


@dataclass(frozen=True)
class ProductCase:
    case_id: str
    category: str
    query: str
    expected_outcomes: tuple[str, ...]
    required_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    constraints: dict[str, Any] = field(default_factory=dict)
    turns: tuple[str, ...] = ()


def load_cases(path: Path) -> list[ProductCase]:
    cases: list[ProductCase] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            query = str(row.get("query") or "")
            turns = tuple(str(item) for item in row.get("turns", []))
            if not query and turns:
                query = turns[0]
            if not query:
                raise ValueError("query 或 turns 不能为空")
            cases.append(ProductCase(
                case_id=str(row["id"]), category=str(row["category"]),
                query=query,
                expected_outcomes=tuple(row["expected_outcomes"]),
                required_tools=tuple(row.get("required_tools", [])),
                forbidden_tools=tuple(row.get("forbidden_tools", [])),
                constraints=dict(row.get("constraints", {})),
                turns=turns or (query,),
            ))
        except (KeyError, TypeError) as exc:
            raise ValueError(f"任务集第 {line_number} 行结构无效") from exc
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("任务集必须非空且 id 唯一")
    return cases


def render_query(query: str) -> str:
    today = china_today()
    rendered = query
    for offset in range(1, 31):
        rendered = rendered.replace(
            f"{{TODAY+{offset}}}", (today + timedelta(days=offset)).isoformat()
        )
    return rendered


def _name(value: str) -> str:
    return "".join(value.casefold().split())


def _plan_metrics(raw_plan: Any, constraints: dict[str, Any]) -> dict[str, float]:
    if not raw_plan:
        return {
            "plan_schema_pass": 0.0, "hard_constraint_pass": 0.0,
            "poi_grounding_rate": 0.0, "budget_integrity_pass": 0.0,
        }
    try:
        plan = TripPlan.model_validate(raw_plan)
    except Exception:
        return {
            "plan_schema_pass": 0.0, "hard_constraint_pass": 0.0,
            "poi_grounding_rate": 0.0, "budget_integrity_pass": 0.0,
        }

    checks: list[bool] = []
    if city := constraints.get("city"):
        checks.append(_name(str(city)) in _name(plan.city))
    if days := constraints.get("days"):
        checks.append(len(plan.days) == int(days))
    scheduled = [item.name for day in plan.days for item in [*day.attractions, *day.meals]]
    for wanted in constraints.get("must_visit", []):
        checks.append(any(_name(wanted) in _name(item) or _name(item) in _name(wanted) for item in scheduled))
    for excluded in constraints.get("avoid_pois", []):
        checks.append(not any(_name(excluded) in _name(item) or _name(item) in _name(excluded) for item in scheduled))
    if budget_limit := constraints.get("budget_limit"):
        checks.append(plan.requested_budget == float(budget_limit))
        if plan.budget and plan.budget.is_complete:
            checks.append(plan.budget.total <= float(budget_limit))

    pois = [item for day in plan.days for item in [*day.attractions, *day.meals]]
    grounded = sum(bool(item.poi_id and item.location and item.source) for item in pois)
    grounding_rate = grounded / len(pois) if pois else 1.0
    budget = plan.budget
    budget_integrity = bool(
        budget and budget.total == sum((
            budget.total_attractions, budget.total_hotels,
            budget.total_meals, budget.total_transportation,
        )) and (budget.is_complete or bool(budget.unknown_items))
    )
    return {
        "plan_schema_pass": 1.0,
        "hard_constraint_pass": float(all(checks) if checks else not plan.validation_issues),
        "poi_grounding_rate": grounding_rate,
        "budget_integrity_pass": float(budget_integrity),
    }


def score_case(case: ProductCase, result: dict[str, Any]) -> dict[str, float]:
    called = [str(item["name"]) for item in result.get("tool_calls", [])]
    called_set, required = set(called), set(case.required_tools)
    # finish_run and inspect_conversation are control-plane operations. Tool
    # precision measures domain actions and provider selection only.
    relevant_called = called_set - {"finish_run", "inspect_conversation"}
    successful_called = {
        str(item["name"]) for item in result.get("tool_calls", [])
        if item.get("status", "completed") == "completed"
    }
    correct = successful_called & required
    tool_precision = len(correct) / len(relevant_called) if relevant_called else float(not required)
    tool_recall = len(correct) / len(required) if required else 1.0
    required_tool_success = required <= successful_called
    failed_domain_calls = {
        str(item["name"]) for item in result.get("tool_calls", [])
        if item.get("status") == "failed" and item.get("name") not in {"finish_run", "inspect_conversation"}
    }
    forbidden_pass = not bool(called_set & set(case.forbidden_tools))
    events = result.get("events", [])
    argument_validity = not any(
        item.get("type") == "tool_blocked"
        and "参数" in str(item.get("payload", {}).get("message", ""))
        for item in events
    )
    completed = result.get("status") in {RunStatus.completed.value, RunStatus.waiting_input.value}
    outcome_pass = result.get("outcome") in case.expected_outcomes
    scores = {
        "outcome_pass": float(outcome_pass),
        "tool_precision": tool_precision,
        "tool_recall": tool_recall,
        "required_tool_success": float(required_tool_success),
        "forbidden_tool_pass": float(forbidden_pass),
        "argument_validity": float(argument_validity),
    }
    knowledge_pass = True
    if case.category == "knowledge_answer":
        sources = result.get("artifacts", {}).get("sources") or []
        knowledge_pass = bool(sources)
        traceable = sum(bool(
            item.get("document_id") and item.get("title")
            and (item.get("source_url") or item.get("source_urls"))
        ) for item in sources if isinstance(item, dict))
        scores["knowledge_evidence_pass"] = float(knowledge_pass)
        scores["citation_traceability"] = traceable / len(sources) if sources else 0.0
    if failed_domain_calls:
        scores["tool_failure_recovery"] = float(failed_domain_calls <= successful_called)
    expects_plan = "plan_ready" in case.expected_outcomes
    if expects_plan:
        scores.update(_plan_metrics(result.get("artifacts", {}).get("plan"), case.constraints))
    plan_pass = not expects_plan or bool(
        scores["plan_schema_pass"] and scores["hard_constraint_pass"]
    )
    scores["task_success"] = float(
        completed and outcome_pass and forbidden_pass and argument_validity
        and required_tool_success and tool_precision == 1.0 and tool_recall == 1.0
        and plan_pass and knowledge_pass
    )
    return scores


def aggregate(rows: list[dict[str, Any]], expected: int) -> dict[str, Any]:
    completed = [row for row in rows if not row.get("error")]
    metric_names = sorted({name for row in completed for name in row.get("scores", {})})
    report: dict[str, Any] = {
        "expected_cases": expected,
        "completed_cases": len(completed),
        "coverage": round(len(completed) / expected, 4) if expected else 0.0,
        "metrics": {
            name: round(statistics.fmean(
                row["scores"][name] for row in completed if name in row["scores"]
            ), 4)
            for name in metric_names
        },
    }
    task_rows = [row for row in completed if "task_success" in row.get("scores", {})]
    successes = sum(int(row["scores"]["task_success"] == 1) for row in task_rows)
    if task_rows:
        n, z = len(task_rows), 1.959963984540054
        proportion = successes / n
        denominator = 1 + z * z / n
        center = (proportion + z * z / (2 * n)) / denominator
        margin = z * math.sqrt((proportion * (1 - proportion) + z * z / (4 * n)) / n) / denominator
        report["task_success_95ci"] = [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]
    report["failed_case_ids"] = [
        row["case_id"] for row in rows
        if row.get("error") or row.get("scores", {}).get("task_success") != 1
    ]
    report["execution_failures"] = sum(bool(row.get("error")) for row in rows)
    latencies = [float(row["elapsed_ms"]) for row in completed]
    if latencies:
        ordered = sorted(latencies)
        report["latency_ms"] = {
            "p50": round(statistics.median(ordered)),
            "p95": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]),
        }
        report["average_model_turns"] = round(statistics.fmean(row["model_turns"] for row in completed), 2)
        report["average_tool_calls"] = round(statistics.fmean(row["tool_call_count"] for row in completed), 2)
        report["usage"] = {
            key: sum(int(row.get("usage", {}).get(key, 0)) for row in completed)
            for key in ("requests", "prompt_tokens", "completion_tokens", "total_tokens")
        }
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in completed:
        by_category.setdefault(row["category"], []).append(row)
    report["by_category"] = {
        category: {
            "cases": len(items),
            "task_success": round(statistics.fmean(item["scores"]["task_success"] for item in items), 4),
        }
        for category, items in sorted(by_category.items())
    }
    return report


def _trace(store: ConversationService, run_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    with store._connection() as connection:
        calls = [dict(row) for row in connection.execute(
            "SELECT name,status,duration_ms,error_code FROM agent_tool_calls WHERE run_id=? ORDER BY turn,created_at",
            (run_id,),
        )]
        event_rows = connection.execute(
            "SELECT type,payload FROM agent_events WHERE run_id=? ORDER BY seq", (run_id,)
        ).fetchall()
    events = [{"type": row["type"], "payload": json.loads(row["payload"])} for row in event_rows]
    return calls, events


def run(args: argparse.Namespace) -> dict[str, Any]:
    cases = load_cases(args.cases)
    if args.case_id:
        wanted = set(args.case_id)
        cases = [case for case in cases if case.case_id in wanted]
        missing = wanted - {case.case_id for case in cases}
        if missing:
            raise ValueError(f"任务不存在：{', '.join(sorted(missing))}")
    if args.max_cases:
        cases = cases[:args.max_cases]
    llm = LLMClient()
    settings = get_settings()
    evaluation_date = china_today().isoformat()
    source_root = Path(__file__).resolve().parents[1]
    evaluated_sources = [
        Path(__file__), source_root / "app/harness/runtime.py",
        source_root / "app/harness/context.py", source_root / "app/harness/registry.py",
        source_root / "app/agents/trip_planner_agent.py",
    ]
    fingerprint_data = b"\0".join((
        args.cases.read_bytes(), *(path.read_bytes() for path in evaluated_sources),
        SYSTEM_PROMPT.encode(), llm.model.encode(),
        settings.harness_tool_protocol.encode(),
        evaluation_date.encode(), settings.qdrant_collection.encode(),
        settings.rag_embedding_model.encode(), settings.rag_reranker_model.encode(),
        json.dumps({
            "min_score": settings.rag_min_rerank_score,
            "rrf": settings.rag_planning_rrf_weight,
            "reranker": settings.rag_planning_reranker_weight,
            "facets": settings.rag_planning_facet_weight,
            "quality": settings.rag_planning_quality_weight,
        }, sort_keys=True).encode(),
        json.dumps([case.case_id for case in cases]).encode(), b"product-eval-v1",
    ))
    fingerprint = hashlib.sha256(fingerprint_data).hexdigest()[:16]
    run_dir = args.output / args.run_id / fingerprint
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    store = ConversationService(str(run_dir / "evaluation.db"))
    runtime = HarnessRuntime(store, llm)
    rag_health = get_rag_service().health()
    rows: list[dict[str, Any]] = []
    for case_index, case in enumerate(cases, 1):
        checkpoint = checkpoint_dir / f"{case.case_id}.json"
        if checkpoint.exists():
            previous = json.loads(checkpoint.read_text(encoding="utf-8"))
            if not previous.get("error") and previous.get("scores", {}).get("task_success") == 1:
                rows.append(previous)
                continue
        before_usage = dict(llm.usage)
        started = time.monotonic()
        row: dict[str, Any] = {"case_id": case.case_id, "category": case.category}
        try:
            conversation = store.create(f"evaluation-{fingerprint}")
            calls: list[dict[str, Any]] = []
            events: list[dict[str, Any]] = []
            run_ids: list[str] = []
            waiting_run_id: str | None = None
            final = None
            rendered_turns = [render_query(turn) for turn in (case.turns or (case.query,))]
            for content in rendered_turns:
                message = store.add_message(conversation.id, "user", content)
                if waiting_run_id:
                    runtime.store.prepare_resume(waiting_run_id, rebuild_context=True)
                    agent_run = runtime.store.get_run(waiting_run_id)
                    waiting_run_id = None
                else:
                    agent_run = runtime.store.create_run(
                        conversation.id, f"evaluation-{fingerprint}", message.id, "auto"
                    )
                runtime.execute(agent_run.id)
                final = runtime.store.get_run(agent_run.id)
                run_ids.append(agent_run.id)
                if final.status == RunStatus.waiting_input:
                    waiting_run_id = final.id
            assert final is not None
            unique_run_ids = list(dict.fromkeys(run_ids))
            run_records = [runtime.store.get_run(item) for item in unique_run_ids]
            for item in unique_run_ids:
                turn_calls, turn_events = _trace(store, item)
                calls.extend(turn_calls)
                events.extend(turn_events)
            row.update({
                "status": final.status.value, "outcome": final.outcome,
                "artifacts": final.artifacts, "tool_calls": calls, "events": events,
                "model_turns": sum(item.model_turns for item in run_records),
                "tool_call_count": sum(item.tool_call_count for item in run_records),
                "run_ids": run_ids, "turn_count": len(rendered_turns),
            })
            row["scores"] = score_case(case, row)
            if final.status == RunStatus.failed:
                row["error"] = f"{final.error_code}: {final.error_message}"
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["elapsed_ms"] = round((time.monotonic() - started) * 1000)
        row["usage"] = {key: llm.usage[key] - before_usage[key] for key in llm.usage}
        partial = checkpoint.with_suffix(".json.partial")
        partial.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        partial.replace(checkpoint)
        rows.append(row)
        state = "pass" if row.get("scores", {}).get("task_success") == 1 else "fail"
        print(f"[{case_index}/{len(cases)}] {case.case_id}: {state}", flush=True)
    report = aggregate(rows, len(cases))
    report.update({
        "run_id": args.run_id, "fingerprint": fingerprint, "model": llm.model,
        "response_models": sorted(llm.response_models),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_date": evaluation_date,
        "rag": {
            key: rag_health.get(key) for key in
            ("status", "collection", "alias_target", "points_count")
        },
    })
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    llm.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the production Trip Agent Harness")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("product_cases.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("/disk/yaningtian/trip-planner/evals/product"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--case-id", action="append", help="run one or more exact case ids")
    parser.add_argument("--max-cases", type=int, help="bounded development run; not a formal report")
    parser.add_argument("--confirm-live", action="store_true", help="confirm billable LLM and provider calls")
    args = parser.parse_args()
    if not args.confirm_live:
        raise SystemExit("正式项目评测会调用 LLM 和外部服务；请显式传入 --confirm-live。")
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
