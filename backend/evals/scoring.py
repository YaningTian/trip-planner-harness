from __future__ import annotations

import ast
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from app.data_pipeline.storage import DataLayout


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    partial.replace(path)


def _safe_extract(bundle: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        root = destination.resolve()
        for info in archive.infolist():
            target = (destination / info.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"不安全的 ChinaTravel 沙盒路径：{info.filename}")
        archive.extractall(destination)


def _parse_list(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(value)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            pass
    return value


def score_chinatravel(cases: list[Any], results: list[dict[str, Any]], layout: DataLayout) -> dict[str, Any]:
    """Run the pinned upstream schema, commonsense and executable-DSL scorers."""
    code_root = layout.raw / "chinatravel" / "_code"
    environment = code_root / "chinatravel" / "environment"
    database = environment / "database"
    if not database.exists():
        archive = layout.raw / "chinatravel-sandbox" / "raw" / "ChinaTravel_sandbox_zh.zip"
        if not archive.exists():
            raise RuntimeError("ChinaTravel 中文 Sandbox 未同步。")
        _safe_extract(archive, environment)
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))

    from chinatravel.evaluation.commonsense_constraint import evaluate_commonsense_constraints
    from chinatravel.evaluation.hard_constraint import evaluate_hard_constraints_v2
    from chinatravel.evaluation.schema_constraint import evaluate_schema_constraints
    from chinatravel.evaluation.preference import evaluate_preference_v2
    from chinatravel.evaluation.utils import load_json_file

    result_by_case = {item["case_id"]: item for item in results if item.get("suite") == "chinatravel"}
    selected = [case for case in cases if case.suite == "chinatravel" and case.case_id in result_by_case]
    query_index: list[str] = []
    query_data: dict[str, dict[str, Any]] = {}
    plans: dict[str, dict[str, Any]] = {}
    for case in selected:
        # Preference variants reuse the same upstream uid, therefore use our
        # stable case id as the evaluator key while preserving all fields.
        uid = case.case_id
        query_index.append(uid)
        payload = dict(case.payload)
        for key in ("hard_logic_py", "hard_logic_nl", "constraint_keys"):
            if key in payload:
                payload[key] = _parse_list(payload[key])
        payload["uid"] = uid
        query_data[uid] = payload
        output = result_by_case[case.case_id].get("output")
        plans[uid] = output if isinstance(output, dict) else {}

    schema = load_json_file(str(code_root / "chinatravel" / "evaluation" / "output_schema.json"))
    schema_rate, schema_rows, schema_pass = evaluate_schema_constraints(query_index, plans, schema=schema)
    macro_common, micro_common, common_rows, common_pass = evaluate_commonsense_constraints(
        query_index, query_data, plans, verbose=False, lang="zh"
    )
    macro_hard, micro_hard, conditional_macro, conditional_micro, hard_rows, hard_pass = evaluate_hard_constraints_v2(
        query_index, query_data, plans, env_pass_id=common_pass, verbose=False, lang="zh"
    )
    all_pass = set(schema_pass) & set(common_pass) & set(hard_pass)
    detail_dir = layout.evals / "reports" / "chinatravel-details"
    detail_dir.mkdir(parents=True, exist_ok=True)
    schema_rows.to_csv(detail_dir / "schema.csv", index=False)
    common_rows.to_csv(detail_dir / "commonsense.csv", index=False)
    hard_rows.to_csv(detail_dir / "hard_constraints.csv", index=False)
    preference_ids = [uid for uid in query_index if query_data[uid].get("preference_py")]
    preference_score = None
    if preference_ids:
        preference_rows = evaluate_preference_v2(
            preference_ids, query_data, plans, list(set(common_pass) & set(hard_pass)), lang="zh"
        )
        preference_rows.to_csv(detail_dir / "preference.csv", index=False)
        valid = [float(value) for value in preference_rows["concept"].tolist() if float(value) >= 0]
        preference_score = _mean(valid) if valid else 0.0
    return {
        "cases": len(query_index),
        "schema_pass_rate": float(schema_rate),
        "commonsense_macro_accuracy": float(macro_common),
        "commonsense_micro_accuracy": float(micro_common),
        "hard_constraint_macro_accuracy": float(macro_hard),
        "hard_constraint_micro_accuracy": float(micro_hard),
        "conditional_hard_macro_accuracy": float(conditional_macro),
        "conditional_hard_micro_accuracy": float(conditional_micro),
        "all_pass_rate": len(all_pass) / max(len(query_index), 1),
        "preference_score": preference_score,
        "official_evaluator": True,
    }


def _walk_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_strings(item)


def _named_stops(value: Any) -> list[str]:
    names: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in {"name", "poi", "poi_name", "position", "名称"} and isinstance(item, str):
                names.append(item.strip())
            names.extend(_named_stops(item))
    elif isinstance(value, list):
        for item in value:
            names.extend(_named_stops(item))
    return [name for name in names if name]


def _trajectory_names(value: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for route in value.get("trajectories_clean") or value.get("trajectories") or []:
        if not isinstance(route, dict):
            continue
        for day in route.values():
            if isinstance(day, list):
                for stop in day:
                    if isinstance(stop, dict) and isinstance(stop.get("名称"), str):
                        names.add(stop["名称"])
    return names


def _valid_schedule(output: dict[str, Any]) -> float:
    days = output.get("days") or output.get("itinerary")
    if not isinstance(days, list) or not days:
        return 0.0
    checked = 0
    valid = 0
    for day in days:
        stops = day.get("stops") or day.get("activities") if isinstance(day, dict) else None
        if not isinstance(stops, list):
            continue
        previous = -1
        for stop in stops:
            if not isinstance(stop, dict):
                continue
            raw = stop.get("start_time")
            match = re.fullmatch(r"(\d{1,2}):(\d{2})", str(raw or ""))
            if match:
                checked += 1
                minute = int(match.group(1)) * 60 + int(match.group(2))
                if minute >= previous and minute < 24 * 60:
                    valid += 1
                previous = minute
    return valid / checked if checked else 0.0


def score_tp_rag(cases: list[Any], results: list[dict[str, Any]], layout: DataLayout) -> dict[str, Any]:
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError("TP-RAG 评分需要 ijson。") from exc
    raw_path = layout.raw / "tp-rag" / "data" / "data.json"
    expected: dict[str, dict[str, Any]] = {}
    with raw_path.open("rb") as handle:
        for query, payload in ijson.kvitems(handle, "", use_float=True):
            expected[str(query)] = payload
    result_by_case = {item["case_id"]: item for item in results if item.get("suite") == "tp-rag"}
    rows: list[dict[str, Any]] = []
    for case in cases:
        if case.suite != "tp-rag" or case.case_id not in result_by_case:
            continue
        output = result_by_case[case.case_id].get("output")
        output = output if isinstance(output, dict) else {}
        ground = expected.get(case.query, {})
        candidates = {
            str(item.get("名称"))
            for item in (ground.get("poi_list") or [])
            if isinstance(item, dict) and item.get("名称")
        }
        popular = {
            str(item.get("名称"))
            for item in (ground.get("poi_list_sorted_by_popularity") or [])
            if isinstance(item, dict) and item.get("名称")
        }
        reference = _trajectory_names(ground)
        predicted = set(_named_stops(output))
        grounded = predicted & candidates
        rows.append({
            "case_id": case.case_id,
            "poi_grounding_precision": len(grounded) / max(len(predicted), 1),
            "popular_poi_recall": len(predicted & popular) / max(len(popular), 1),
            "trajectory_poi_recall": len(predicted & reference) / max(len(reference), 1),
            "time_order_accuracy": _valid_schedule(output),
            "unknown_poi_rate": len(predicted - candidates) / max(len(predicted), 1),
        })
    _atomic_json(layout.evals / "reports" / "tp-rag-details.json", rows)
    return {
        "cases": len(rows),
        "poi_grounding_precision": _mean(row["poi_grounding_precision"] for row in rows),
        "popular_poi_recall": _mean(row["popular_poi_recall"] for row in rows),
        "trajectory_poi_recall": _mean(row["trajectory_poi_recall"] for row in rows),
        "time_order_accuracy": _mean(row["time_order_accuracy"] for row in rows),
        "commonsense_error_rate": _mean(row["unknown_poi_rate"] for row in rows),
    }


def _reference_tools(payload: dict[str, Any]) -> list[str]:
    tools: list[str] = []
    for message in payload.get("reference") or []:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            name = ((call or {}).get("function") or {}).get("name")
            if isinstance(name, str):
                tools.append(name)
    return tools


def _predicted_tools(output: dict[str, Any]) -> list[str]:
    tools: list[str] = []
    for call in output.get("tool_calls") or []:
        if isinstance(call, str):
            tools.append(call)
        elif isinstance(call, dict):
            name = call.get("name") or ((call.get("function") or {}).get("name") if isinstance(call.get("function"), dict) else None)
            if isinstance(name, str):
                tools.append(name)
    return tools


def score_open_travel(cases: list[Any], results: list[dict[str, Any]], layout: DataLayout) -> dict[str, Any]:
    result_by_case = {item["case_id"]: item for item in results if item.get("suite") == "open-travel"}
    rows: list[dict[str, Any]] = []
    for case in cases:
        if case.suite != "open-travel" or case.case_id not in result_by_case:
            continue
        output = result_by_case[case.case_id].get("output")
        output = output if isinstance(output, dict) else {}
        expected = Counter(_reference_tools(case.payload))
        predicted = Counter(_predicted_tools(output))
        overlap = sum((expected & predicted).values())
        answer = output.get("answer") or output.get("response") or output.get("message")
        rows.append({
            "case_id": case.case_id,
            "split": case.split,
            "tool_recall": overlap / max(sum(expected.values()), 1),
            "tool_precision": overlap / max(sum(predicted.values()), 1),
            "has_answer": bool(isinstance(answer, str) and answer.strip()),
        })
    _atomic_json(layout.evals / "reports" / "open-travel-details.json", rows)
    per_task: dict[str, dict[str, float]] = {}
    for split in sorted({row["split"] for row in rows}):
        task = [row for row in rows if row["split"] == split]
        per_task[split] = {
            "cases": len(task),
            "tool_recall": _mean(row["tool_recall"] for row in task),
            "tool_precision": _mean(row["tool_precision"] for row in task),
            "answer_rate": _mean(float(row["has_answer"]) for row in task),
        }
    return {
        "cases": len(rows),
        "tool_recall": _mean(row["tool_recall"] for row in rows),
        "tool_precision": _mean(row["tool_precision"] for row in rows),
        "answer_rate": _mean(float(row["has_answer"]) for row in rows),
        "by_task": per_task,
        "note": "Open-Travel does not publish an executable scorer; report uses reference tool-sequence overlap and answer completion.",
    }


def score_suites(cases: list[Any], results: list[dict[str, Any]], layout: DataLayout) -> dict[str, Any]:
    present = {case.suite for case in cases}
    scores: dict[str, Any] = {}
    if "chinatravel" in present:
        scores["chinatravel"] = score_chinatravel(cases, results, layout)
    if "tp-rag" in present:
        scores["tp-rag"] = score_tp_rag(cases, results, layout)
    if "open-travel" in present:
        scores["open-travel"] = score_open_travel(cases, results, layout)
    return scores
