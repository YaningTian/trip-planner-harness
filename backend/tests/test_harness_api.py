from app.api.routes.harness import router
from app.api.routes.trip import router as trip_router
from app.harness.models import RunCreateRequest, RunResumeRequest


def test_harness_public_routes_are_registered():
    routes = {(method, route.path) for route in router.routes for method in route.methods}
    expected = {
        ("GET", "/harness/health"),
        ("POST", "/harness/conversations"),
        ("GET", "/harness/conversations"),
        ("GET", "/harness/conversations/{conversation_id}"),
        ("DELETE", "/harness/conversations/{conversation_id}"),
        ("POST", "/harness/conversations/{conversation_id}/runs"),
        ("GET", "/harness/runs/{run_id}"),
        ("GET", "/harness/runs/{run_id}/events"),
        ("POST", "/harness/runs/{run_id}/cancel"),
        ("POST", "/harness/runs/{run_id}/resume"),
    }
    assert expected <= routes


def test_harness_request_contracts():
    request = RunCreateRequest(content="帮我规划杭州旅行", device_id="device-123456")
    assert request.content.startswith("帮我")
    assert RunResumeRequest(content="补充日期").content == "补充日期"


def test_legacy_conversation_orchestration_is_marked_deprecated():
    deprecated_paths = {
        route.path for route in trip_router.routes
        if getattr(route, "deprecated", False)
    }
    assert {
        "/trip/conversations",
        "/trip/conversations/{conversation_id}",
        "/trip/conversations/{conversation_id}/messages/stream",
    } <= deprecated_paths
