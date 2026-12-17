import json
from pathlib import Path

from app.data_pipeline.storage import DataLayout
from evals.agent_eval import (
    BenchmarkCase, _complete_chinatravel, _chinatravel_schema_errors,
    _suite_schema_errors, load_cases, select_stage_cases,
)
from evals.scoring import score_open_travel
from evals.rag_eval import _tp_document_id, _tp_relevant_ids, metrics
from evals.rag_eval import evaluate
from evals.product_eval import ProductCase, aggregate, load_cases as load_product_cases, score_case
from evals.build_product_suite import build as build_product_suite


def layout_at(root: Path) -> DataLayout:
    return DataLayout(
        root=root, raw=root / "datasets/raw", normalized=root / "datasets/normalized",
        manifests=root / "datasets/manifests", models=root / "models",
        qdrant=root / "qdrant", evals=root / "evals", cache=root / "cache",
        downloads=root / "cache/downloads",
    ).create()


def test_chinatravel_loader_ignores_code_examples_and_keeps_preference(tmp_path: Path):
    layout = layout_at(tmp_path)
    root = layout.raw / "chinatravel"
    root.mkdir(parents=True)
    (root / "easy.csv").write_text(
        "uid,nature_language,preference,hard_logic_py,target_city\n1,请规划北京两日游,尽量多安排博物馆,[],北京\n",
        encoding="utf-8",
    )
    code = root / "_code"
    code.mkdir()
    (code / "query.json").write_text(
        json.dumps({"query": "这不是公开评测集"}, ensure_ascii=False), encoding="utf-8"
    )
    cases = load_cases("chinatravel", layout)
    assert len(cases) == 1
    assert cases[0].split == "easy"
    assert "偏好：尽量多安排博物馆" in cases[0].query


def test_chinatravel_loader_excludes_rows_without_official_constraints(tmp_path: Path):
    layout = layout_at(tmp_path)
    root = layout.raw / "chinatravel"
    root.mkdir(parents=True)
    (root / "mixed.csv").write_text(
        "uid,nature_language,hard_logic_py,target_city\n"
        "official,请规划北京两日游,[],北京\n"
        "auxiliary,请规划上海两日游,,\n",
        encoding="utf-8",
    )
    cases = load_cases("chinatravel", layout)
    assert [case.payload["uid"] for case in cases] == ["official"]


def test_open_travel_scoring_reports_reference_tool_overlap(tmp_path: Path):
    layout = layout_at(tmp_path)
    case = BenchmarkCase(
        suite="open-travel", split="direction", case_id="case-1", query="规划路线",
        payload={"reference": [{"tool_calls": [
            {"function": {"name": "poi_search"}},
            {"function": {"name": "direction"}},
        ]}]},
    )
    results = [{
        "suite": "open-travel", "case_id": "case-1",
        "output": {"tool_calls": [{"name": "poi_search"}], "answer": "已规划。"},
    }]
    report = score_open_travel([case], results, layout)
    assert report["cases"] == 1
    assert report["tool_recall"] == 0.5
    assert report["tool_precision"] == 1.0
    assert report["by_task"]["direction"]["answer_rate"] == 1.0


def test_rag_metrics_separate_single_and_multi_relevance_precision():
    report = metrics([
        {
            "relevant_document_ids": ["one"],
            "retrieved_document_ids": ["one", "x", "y", "z", "q"],
        },
        {
            "metric_family": "multi",
            "relevant_document_ids": ["a", "b", "c", "d"],
            "relevance_grades": {"a": 2, "b": 2, "c": 1, "d": 1},
            "retrieved_document_ids": ["a", "b", "c", "x", "y"],
        },
    ])
    assert report["hit_rate_at_5"] == 1.0
    assert report["multi_queries"] == 1
    assert report["multi_precision_at_5"] == 0.6
    assert report["multi_hit_rate_at_5"] == 1.0
    assert report["multi_mrr_at_5"] == 1.0
    assert 0 < report["multi_ndcg_at_5"] <= 1.0


def test_rag_multi_only_does_not_report_mathematically_unreachable_single_recall():
    report = metrics([{
        "metric_family": "multi",
        "relevant_document_ids": [str(index) for index in range(20)],
        "retrieved_document_ids": ["0", "1", "x", "y", "z"],
    }])
    assert report["ranking_queries"] == 0
    assert report["recall_at_5"] == 0.0
    assert report["multi_precision_at_5"] == 0.4


def test_tp_rag_ground_truth_uses_same_upstream_ids_as_indexer():
    ids = _tp_relevant_ids("济南四日游", {
        "poi_list": [{"名称": "趵突泉", "id": "poi-upstream"}],
        "trajectories_clean": [{"id": "trajectory-upstream", "days": []}],
    })
    assert ids == [
        _tp_document_id("poi:poi-upstream"),
        _tp_document_id("trajectory:trajectory-upstream"),
    ]


def test_chinatravel_schema_repair_is_bounded_to_one_retry(tmp_path: Path):
    layout = layout_at(tmp_path)
    schema_path = layout.raw / "chinatravel/_code/chinatravel/evaluation/output_schema.json"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text(json.dumps({
        "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
    }), encoding="utf-8")

    class FakeLLM:
        def __init__(self):
            self.calls = 0

        def complete_json(self, _messages):
            self.calls += 1
            return {} if self.calls == 1 else {"ok": True}

    case = BenchmarkCase("chinatravel", "easy", "case", "测试", {})
    llm = FakeLLM()
    result = _complete_chinatravel(case, "{}", llm, layout)  # type: ignore[arg-type]
    assert result == {"ok": True}
    assert llm.calls == 2
    assert _chinatravel_schema_errors(result, layout) == []


def test_stage_sampling_is_deterministic_and_split_aware():
    cases = [
        BenchmarkCase("open-travel", split, f"{split}-{index}", "query", {})
        for split in ("a", "b", "c", "d", "e") for index in range(20)
    ]
    first = select_stage_cases(cases, "smoke", "seed")
    second = select_stage_cases(cases, "smoke", "seed")
    assert [case.case_id for case in first] == [case.case_id for case in second]
    assert len(first) == 50
    assert {case.split for case in first} == {"a", "b", "c", "d", "e"}


def test_agent_suite_schemas_reject_incomplete_outputs():
    assert _suite_schema_errors("tp-rag", {})
    assert not _suite_schema_errors("tp-rag", {
        "days": [{"day": 1, "stops": [{"name": "故宫", "start_time": "09:00", "end_time": "11:00"}]}]
    })
    assert _suite_schema_errors("open-travel", {"tool_calls": []})
    assert not _suite_schema_errors("open-travel", {"tool_calls": [], "answer": "无需调用工具。"})


def test_rag_evaluation_checkpoints_failures_and_retries_them(tmp_path: Path, monkeypatch):
    layout = layout_at(tmp_path)
    gold = layout.evals / "gold.jsonl"
    gold.write_text(json.dumps({
        "id": "case-1", "query": "北京预约规则", "category": "guide",
        "expected_route": "rag", "relevant_document_ids": ["doc-1"],
    }, ensure_ascii=False) + "\n", encoding="utf-8")

    class FakeRag:
        collection_name = "test"
        planning_weights = {}
        calls = 0

        def search(self, *_args):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("qdrant timeout")
            return []

    monkeypatch.setattr("evals.rag_eval.get_settings", lambda: type("S", (), {
        "rag_embedding_model": "embed", "rag_reranker_model": "rerank",
        "rag_min_rerank_score": 0,
    })())
    rag = FakeRag()
    first = evaluate(gold, rag, layout.evals / "checkpoints")
    assert first["failed"] == 1 and first["coverage"] == 0
    second = evaluate(gold, rag, layout.evals / "checkpoints")
    assert second["failed"] == 0 and second["coverage"] == 1


def test_product_eval_scores_harness_trace_and_plan_constraints():
    case = ProductCase(
        "plan-1", "hard_constraints", "query", ("plan_ready",),
        ("build_grounded_plan",), ("recommend_travel",),
        {"city": "北京", "days": 1, "must_visit": ["故宫"], "avoid_pois": ["环球影城"]},
    )
    plan = {
        "city": "北京", "start_date": "2026-12-01", "end_date": "2026-12-01",
        "days": [{
            "date": "2026-12-01", "day_index": 0, "description": "历史文化",
            "transportation": "公共交通", "accommodation": "无需住宿",
            "attractions": [{
                "name": "故宫博物院", "address": "东城区", "poi_id": "poi-1",
                "visit_duration": 120, "description": "历史建筑群",
                "location": {"longitude": 116.397, "latitude": 39.916},
                "source": {"source_type": "amap_poi", "label": "高德"},
            }],
            "meals": [],
        }],
        "overall_suggestions": "提前预约",
        "budget": {"total": 0, "is_complete": False, "unknown_items": ["故宫博物院门票"]},
    }
    result = {
        "status": "completed", "outcome": "plan_ready", "artifacts": {"plan": plan},
        "tool_calls": [{"name": "build_grounded_plan"}, {"name": "finish_run"}],
        "events": [],
    }
    scores = score_case(case, result)
    assert scores["task_success"] == 1
    assert scores["tool_precision"] == 1
    assert scores["tool_recall"] == 1
    assert scores["hard_constraint_pass"] == 1
    assert scores["poi_grounding_rate"] == 1
    assert scores["budget_integrity_pass"] == 1


def test_product_eval_report_keeps_coverage_and_efficiency_separate():
    successful = {
        "case_id": "one", "category": "routing", "elapsed_ms": 100,
        "model_turns": 2, "tool_call_count": 1,
        "usage": {"requests": 2, "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "scores": {"task_success": 1.0, "tool_precision": 1.0},
    }
    report = aggregate([successful, {"case_id": "two", "error": "timeout"}], 2)
    assert report["coverage"] == 0.5
    assert report["metrics"]["task_success"] == 1.0
    assert report["usage"]["total_tokens"] == 15
    assert report["task_success_95ci"][0] < 1


def test_product_eval_requires_successful_tool_execution_not_only_selection():
    case = ProductCase(
        "knowledge", "knowledge_answer", "故宫预约", ("answer_ready",),
        ("search_knowledge",), (), {},
    )
    result = {
        "status": "completed", "outcome": "answer_ready", "artifacts": {}, "events": [],
        "tool_calls": [
            {"name": "search_knowledge", "status": "failed"},
            {"name": "finish_run", "status": "completed"},
        ],
    }
    scores = score_case(case, result)
    assert scores["tool_recall"] == 0
    assert scores["required_tool_success"] == 0
    assert scores["tool_failure_recovery"] == 0
    assert scores["task_success"] == 0


def test_product_eval_requires_evidence_for_knowledge_answers():
    case = ProductCase(
        "knowledge", "knowledge_answer", "故宫预约", ("answer_ready",),
        ("search_knowledge",), (), {},
    )
    result = {
        "status": "completed", "outcome": "answer_ready", "artifacts": {"sources": []},
        "events": [], "tool_calls": [{"name": "search_knowledge", "status": "completed"}],
    }
    scores = score_case(case, result)
    assert scores["required_tool_success"] == 1
    assert scores["knowledge_evidence_pass"] == 0
    assert scores["citation_traceability"] == 0
    assert scores["task_success"] == 0


def test_frozen_product_suite_has_150_unique_category_balanced_cases():
    rows = build_product_suite()
    assert len(rows) == 150
    assert len({row["id"] for row in rows}) == 150
    assert sum("turns" in row for row in rows) == 10
    assert {row["category"] for row in rows} >= {
        "clarification", "grounded_plan", "knowledge_answer", "travel_recommendation",
        "combined_request", "multi_turn_completion", "safety_boundary",
    }


def test_product_case_loader_preserves_multi_turn_dialogue(tmp_path: Path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({
        "id": "multi-1", "category": "multi", "turns": ["想去北京", "日期是明天"],
        "expected_outcomes": ["plan_ready"],
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    loaded = load_product_cases(path)
    assert loaded[0].query == "想去北京"
    assert loaded[0].turns == ("想去北京", "日期是明天")
