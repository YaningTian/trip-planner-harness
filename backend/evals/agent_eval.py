from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft7Validator

from app.agent_runtime.llm import LLMClient, LLMConfigurationError
from app.config import get_settings
from app.data_pipeline.storage import DataLayout, data_layout
from app.services.rag_service import RAGService
from evals.scoring import score_suites


SUITES = ("chinatravel", "tp-rag", "open-travel")
STAGE_COUNTS = {
    "smoke": {"chinatravel": 50, "tp-rag": 50, "open-travel": 50},
    "pilot": {"chinatravel": 300, "tp-rag": 200, "open-travel": 250},
}

# ChinaTravel ships several auxiliary CSV exports.  The upstream official
# evaluator requires executable hard constraints, so files without them are
# useful for generation smoke tests but must not be mixed into an official
# score.  Keeping this rule at ingestion time makes the reported denominator
# honest and avoids an evaluator crash late in a costly model run.
CHINATRAVEL_OFFICIAL_FIELDS = ("hard_logic_py", "target_city")


@dataclass(frozen=True)
class BenchmarkCase:
    suite: str
    split: str
    case_id: str
    query: str
    payload: dict[str, Any]


def _json_values(path: Path) -> Iterable[dict[str, Any]]:
    try:
        if path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    value = json.loads(line)
                    if isinstance(value, dict):
                        yield value
            return
        value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(value, list):
            yield from (item for item in value if isinstance(item, dict))
        elif isinstance(value, dict):
            for key in ("data", "records", "queries", "items"):
                if isinstance(value.get(key), list):
                    yield from (item for item in value[key] if isinstance(item, dict))
                    return
            yield value
    except (OSError, json.JSONDecodeError):
        return


def _csv_values(path: Path) -> Iterable[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
            yield from csv.DictReader(handle)
    except OSError:
        return


def _query(item: dict[str, Any]) -> str | None:
    for key in ("nature_language", "query", "instruction", "prompt", "question", "request"):
        value = item.get(key)
        if isinstance(value, str) and len(value.strip()) >= 4:
            return value.strip()
    return None


def load_cases(suite: str, layout: DataLayout) -> list[BenchmarkCase]:
    root = layout.raw / suite
    if not root.exists():
        raise RuntimeError(f"数据源 {suite} 尚未同步到 {root}。")
    if suite == "tp-rag":
        try:
            import ijson
        except ImportError as exc:
            raise RuntimeError("TP-RAG 评测需要 ijson。") from exc
        path = root / "data" / "data.json"
        cases: list[BenchmarkCase] = []
        with path.open("rb") as handle:
            for query_key, item in ijson.kvitems(handle, "", use_float=True):
                query = str(item.get("query") or query_key)
                case_id = hashlib.sha256(f"{suite}:{query}".encode()).hexdigest()[:20]
                cases.append(BenchmarkCase(
                    suite=suite, split="full", case_id=case_id, query=query,
                    payload={"query": query, "city": query[:2]},
                ))
        return cases
    paths: list[Path] = []
    if suite == "open-travel":
        paths = [path for path in root.rglob("*") if path.is_file() and "test" in {part.lower() for part in path.parts} and path.suffix.lower() in {".json", ".jsonl", ".csv"}]
    elif suite == "chinatravel":
        paths = [*root.glob("*.csv"), *(root / "phase2").glob("*.csv")]
    else:
        paths = [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in {".json", ".jsonl", ".csv"}]
    cases: list[BenchmarkCase] = []
    seen: set[str] = set()
    for path in sorted(paths):
        values = _csv_values(path) if path.suffix.lower() == ".csv" else _json_values(path)
        for index, item in enumerate(values):
            query = _query(item)
            if not query:
                continue
            if suite == "chinatravel" and not all(item.get(key) for key in CHINATRAVEL_OFFICIAL_FIELDS):
                continue
            preference = item.get("preference")
            if suite == "chinatravel" and isinstance(preference, str) and preference.strip():
                query = f"{query}\n偏好：{preference.strip()}"
            raw_id = str(item.get("uid") or item.get("id") or item.get("query_id") or f"{path.stem}-{index}")
            case_id = hashlib.sha256(f"{suite}:{raw_id}:{query}".encode()).hexdigest()[:20]
            if case_id in seen:
                continue
            seen.add(case_id)
            split = path.stem if suite in {"chinatravel", "open-travel"} else path.parent.name or path.stem
            cases.append(BenchmarkCase(
                suite=suite, split=split,
                case_id=case_id, query=query, payload=item,
            ))
    return cases


def select_stage_cases(cases: list[BenchmarkCase], stage: str, seed: str) -> list[BenchmarkCase]:
    """Deterministic, split-aware sampling for affordable stage gates."""
    if stage == "full":
        return cases
    target = STAGE_COUNTS[stage][cases[0].suite] if cases else 0
    ranked = sorted(
        cases,
        key=lambda case: hashlib.sha256(f"{seed}:{case.case_id}".encode()).hexdigest(),
    )
    groups: dict[str, list[BenchmarkCase]] = {}
    for case in ranked:
        groups.setdefault(case.split, []).append(case)
    selected: list[BenchmarkCase] = []
    # Round-robin prevents the first source file from dominating a small stage.
    while len(selected) < min(target, len(cases)):
        progressed = False
        for split in sorted(groups):
            if groups[split] and len(selected) < target:
                selected.append(groups[split].pop(0))
                progressed = True
        if not progressed:
            break
    return selected


SYSTEM_PROMPTS = {
    "chinatravel": """You are evaluated by the official ChinaTravel JSON Schema and executable constraints. Return ONLY one JSON object; no Markdown and no explanation. Use evidence only.

Top level MUST be {"people_number": integer, "start_city": string, "target_city": string, "itinerary": array}. Every day is {"day": integer, "activities": array}.

EVERY activity MUST contain: type, start_time, end_time, cost, price, transports. Times MUST be zero-padded HH:MM and cost/price MUST be numbers. `transports` MUST be an array (use [] when there is no transfer), never an object or a string.

Allowed activity types are EXACTLY: airplane, train, attraction, breakfast, lunch, dinner, accommodation. Do NOT use dining, meal, restaurant, hotel, transport, flight, sightseeing, activity, free_time, taxi or metro as an activity type. Use breakfast for morning meals, lunch for midday meals, dinner for evening meals, and accommodation for a hotel.

For attraction/breakfast/lunch/dinner/accommodation, include `position` and DO NOT include start, end, FlightID or TrainID. For airplane/train, include `start`, `end`, and respectively FlightID/TrainID; do NOT include position. Accommodation `rooms` and `room_type`, when present, MUST be integers.

Each transfer in `transports` MUST be an object with EXACTLY usable values for start, end, mode, start_time, end_time, price, cost, distance. Mode MUST be one of walk, metro, taxi; all numeric fields are numbers. Example: {"start":"故宫","end":"王府井","mode":"walk","start_time":"12:00","end_time":"12:15","price":0,"cost":0,"distance":900}. Never use Chinese modes such as 步行/地铁 or a bare string.

Build a feasible complete plan, respect the supplied constraints, and never invent an entity absent from evidence.""",
    "tp-rag": """Return exactly one JSON object shaped as {\"days\":[{\"day\":1,\"stops\":[{\"name\":\"...\",\"start_time\":\"09:00\",\"end_time\":\"11:00\"}]}]}. Use only retrieved POIs. Minimize backtracking, respect opening times and reasonable visit durations, and never claim historical reference data is live.""",
    "open-travel": """Return exactly one JSON object with tool_calls (an ordered array of objects containing name and arguments) and answer (a concise Chinese response). Select only tools necessary for the requested POI search, route comparison or itinerary. Never invent tool results.""",
}


def _safe_payload(case: BenchmarkCase) -> dict[str, Any]:
    # Ground truth and evaluator-only fields must never leak into the generation prompt.
    blocked = {
        "answer", "reference", "ground_truth", "hard_logic_py", "hard_logic_nl",
        "preference_py", "poi_list", "poi_list_sorted_by_popularity",
        "trajectories", "trajectories_clean",
    }
    return {key: value for key, value in case.payload.items() if key not in blocked}


def _chinatravel_schema_errors(output: dict[str, Any], layout: DataLayout) -> list[str]:
    """Return concise Draft-07 errors without exposing evaluator ground truth."""
    schema_path = layout.raw / "chinatravel" / "_code" / "chinatravel" / "evaluation" / "output_schema.json"
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("ChinaTravel 官方输出 schema 不可读取。") from exc
    validator = Draft7Validator(schema)
    errors = sorted(validator.iter_errors(output), key=lambda item: list(item.absolute_path))
    return [
        f"{'/'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
        for error in errors[:16]
    ]


def _complete_chinatravel(case: BenchmarkCase, prompt: str, llm: LLMClient, layout: DataLayout) -> dict[str, Any]:
    """Generate once, then make one bounded schema-only repair attempt if needed."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS["chinatravel"]},
        {"role": "user", "content": prompt[:100000]},
    ]
    output = llm.complete_json(messages)
    errors = _chinatravel_schema_errors(output, layout)
    if not errors:
        return output
    repair = {
        "invalid_plan": output,
        "schema_errors": errors,
        "instruction": (
            "仅修正 JSON Schema 结构；保留原行程语义和已有事实。"
            "只返回完整 JSON 对象，不要解释。"
        ),
    }
    repaired = llm.complete_json(messages + [{"role": "user", "content": json.dumps(repair, ensure_ascii=False)}])
    remaining = _chinatravel_schema_errors(repaired, layout)
    if remaining:
        raise RuntimeError(f"ChinaTravel 输出在一次 schema 修复后仍无效：{' | '.join(remaining[:4])}")
    return repaired


def _suite_schema_errors(suite: str, output: dict[str, Any]) -> list[str]:
    if suite == "tp-rag":
        schema = {
            "type": "object", "required": ["days"],
            "properties": {"days": {"type": "array", "minItems": 1, "items": {
                "type": "object", "required": ["day", "stops"],
                "properties": {"day": {"type": "integer"}, "stops": {
                    "type": "array", "items": {"type": "object", "required": ["name", "start_time", "end_time"]}
                }},
            }}},
        }
    elif suite == "open-travel":
        schema = {
            "type": "object", "required": ["tool_calls", "answer"],
            "properties": {"tool_calls": {"type": "array", "items": {
                "type": "object", "required": ["name", "arguments"],
                "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
            }}, "answer": {"type": "string", "minLength": 1}},
        }
    else:
        return []
    errors = sorted(Draft7Validator(schema).iter_errors(output), key=lambda item: list(item.absolute_path))
    return [f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: {error.message}" for error in errors[:16]]


def _complete_other(case: BenchmarkCase, prompt: str, llm: LLMClient) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[case.suite]},
        {"role": "user", "content": prompt[:100000]},
    ]
    output = llm.complete_json(messages)
    errors = _suite_schema_errors(case.suite, output)
    if not errors:
        return output
    repaired = llm.complete_json(messages + [{"role": "user", "content": json.dumps({
        "invalid_output": output, "schema_errors": errors,
        "instruction": "仅修正 JSON 结构，不得编造新的事实或工具结果。只返回完整 JSON 对象。",
    }, ensure_ascii=False)}])
    remaining = _suite_schema_errors(case.suite, repaired)
    if remaining:
        raise RuntimeError(f"{case.suite} 输出在一次结构修复后仍无效：{' | '.join(remaining[:4])}")
    return repaired


def _run_case(case: BenchmarkCase, run_dir: Path, llm: LLMClient, rag: RAGService,
              layout: DataLayout, fingerprint: str,
              circuit_open: threading.Event | None = None) -> dict[str, Any]:
    checkpoint = run_dir / "checkpoints" / case.suite / f"{case.case_id}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        # A transient upstream failure (for example, a temporary 402 or 429)
        # must not permanently exclude the case from a resumed full run.
        if previous.get("status") == "completed" and previous.get("config_fingerprint") == fingerprint:
            return previous
    if circuit_open is not None and circuit_open.is_set():
        return {
            "suite": case.suite, "case_id": case.case_id, "status": "skipped",
            "elapsed_ms": 0, "error": "evaluation circuit is open",
            "config_fingerprint": fingerprint,
        }
    started = time.monotonic()
    sources = []
    error = None
    output: dict[str, Any] | None = None
    try:
        sources = rag.search(case.query, f"eval-{case.suite}", case.payload.get("target_city") or case.payload.get("city"))
        evidence = [
            {"document_id": item.document_id, "title": item.title, "excerpt": item.excerpt,
             "source_dataset": item.source_dataset, "rights_status": item.rights_status}
            for item in sources
        ]
        prompt = json.dumps({"query": case.query, "constraints": _safe_payload(case), "retrieved_evidence": evidence}, ensure_ascii=False)
        for attempt in range(3):
            try:
                if case.suite == "chinatravel":
                    output = _complete_chinatravel(case, prompt, llm, layout)
                else:
                    output = _complete_other(case, prompt, llm)
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, LLMConfigurationError):
                    if circuit_open is not None:
                        circuit_open.set()
                    break
                if attempt < 2:
                    time.sleep(2 ** attempt)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    result = {
        "suite": case.suite, "split": case.split, "case_id": case.case_id,
        "benchmark_id": str(case.payload.get("uid") or case.payload.get("id") or case.payload.get("query_id") or case.case_id),
        "query_hash": hashlib.sha256(case.query.encode()).hexdigest(),
        "status": "completed" if output is not None else "failed",
        "elapsed_ms": round((time.monotonic() - started) * 1000),
        "retrieved_document_ids": [item.document_id for item in sources],
        "output": output, "error": error,
        "config_fingerprint": fingerprint,
    }
    partial = checkpoint.with_name(checkpoint.name + ".partial")
    partial.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(checkpoint)
    return result


def _summary(results: list[dict[str, Any]], llm: LLMClient, started: str,
             scores: dict[str, Any], expected_total: int | None = None) -> dict[str, Any]:
    complete = [item for item in results if item["status"] == "completed"]
    elapsed = [item["elapsed_ms"] for item in results]
    expected = expected_total if expected_total is not None else len(results)
    return {
        "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(),
        "model": llm.model, "total": expected, "checkpointed": len(results),
        "completed": len(complete), "failed": len(results) - len(complete),
        "missing": max(0, expected - len(results)),
        "coverage": len(results) / max(expected, 1),
        "completion_rate": len(complete) / max(expected, 1),
        "average_elapsed_ms": sum(elapsed) / max(len(elapsed), 1),
        "usage": dict(llm.usage), "response_models": sorted(llm.response_models),
        "scores": scores,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable full travel-agent evaluation")
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    parser.add_argument("--root")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--confirm-full", action="store_true")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument(
        "--max-new", type=int,
        help="本次最多执行多少个尚未成功的样本；失败 checkpoint 会被重试。",
    )
    parser.add_argument("--run-id")
    parser.add_argument("--stage", choices=("smoke", "pilot", "full"))
    parser.add_argument("--sample-seed", default="trip-agent-v1")
    args = parser.parse_args(argv)
    if args.full != args.confirm_full:
        raise SystemExit("全量评测必须同时传入 --full --confirm-full。")
    if args.stage == "full" and not (args.full and args.confirm_full):
        raise SystemExit("--stage full 必须同时传入 --full --confirm-full。")
    layout = data_layout(args.root)
    settings = get_settings()
    settings.qdrant_path = str(layout.qdrant)
    settings.rag_model_cache_dir = str(layout.models)
    suites = SUITES if args.suite == "all" else (args.suite,)
    stage = args.stage or ("full" if args.full else "custom")
    loaded = {suite: load_cases(suite, layout) for suite in suites}
    if stage in STAGE_COUNTS or stage == "full":
        all_cases = [case for suite in suites for case in select_stage_cases(loaded[suite], stage, args.sample_seed)]
    else:
        all_cases = [case for suite in suites for case in loaded[suite]]
    if stage == "custom" and not args.full:
        all_cases = all_cases[:args.limit]
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = layout.evals / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    llm = LLMClient()
    if not llm.api_key:
        llm.close()
        raise SystemExit("Agent 评测需要先配置 LLM_API_KEY 或 OPENAI_API_KEY。")
    rag = RAGService()
    fingerprint_payload = {
        "stage": stage, "sample_seed": args.sample_seed, "model": llm.model,
        "cases": [case.case_id for case in all_cases],
        "prompts": {key: hashlib.sha256(value.encode()).hexdigest() for key, value in SYSTEM_PROMPTS.items()},
    }
    fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True).encode()).hexdigest()
    manifest = {**fingerprint_payload, "config_fingerprint": fingerprint, "case_count": len(all_cases)}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def already_completed(case: BenchmarkCase) -> bool:
        checkpoint = run_dir / "checkpoints" / case.suite / f"{case.case_id}.json"
        if not checkpoint.exists():
            return False
        try:
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            return payload.get("status") == "completed" and payload.get("config_fingerprint") == fingerprint
        except (OSError, json.JSONDecodeError):
            return False

    pending_cases = [case for case in all_cases if not already_completed(case)]
    if args.max_new is not None:
        if args.max_new < 1:
            raise SystemExit("--max-new 必须大于 0。")
        pending_cases = pending_cases[:args.max_new]
    print(json.dumps({"run_id": run_id, "model": llm.model, "total_cases": len(all_cases), "pending_cases": len(pending_cases), "concurrency": args.concurrency, "root": str(layout.root)}, ensure_ascii=False))
    results: list[dict[str, Any]] = []
    circuit_open = threading.Event()
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(args.concurrency, 8))) as pool:
            futures = {
                pool.submit(
                    _run_case, case, run_dir, llm, rag, layout, fingerprint, circuit_open
                ): case for case in pending_cases
            }
            for future in as_completed(futures):
                try:
                    result = future.result()
                except Exception as exc:
                    case = futures[future]
                    result = {"suite": case.suite, "case_id": case.case_id, "status": "failed",
                              "elapsed_ms": 0, "error": f"worker: {type(exc).__name__}: {exc}",
                              "config_fingerprint": fingerprint}
                results.append(result)
                print(json.dumps({key: result[key] for key in ("suite", "case_id", "status", "elapsed_ms")}, ensure_ascii=False))
    finally:
        llm.close()
    # Reconstruct the complete resumable run so summaries always include
    # earlier successful checkpoints, not only this invocation's work.
    all_results: list[dict[str, Any]] = []
    for case in all_cases:
        checkpoint = run_dir / "checkpoints" / case.suite / f"{case.case_id}.json"
        if checkpoint.exists():
            try:
                payload = json.loads(checkpoint.read_text(encoding="utf-8"))
                if payload.get("config_fingerprint") == fingerprint:
                    all_results.append(payload)
            except (OSError, json.JSONDecodeError):
                pass
    scores = score_suites(all_cases, all_results, layout)
    summary = _summary(all_results, llm, started, scores, len(all_cases))
    summary.update({
        "executed_this_invocation": len(results),
        "requested_max_new": args.max_new,
        "run_total_cases": len(all_cases),
    })
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = layout.evals / "reports" / f"agent-{run_id}.summary.json"
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(summary["completion_rate"] < .98)


if __name__ == "__main__":
    raise SystemExit(main())
