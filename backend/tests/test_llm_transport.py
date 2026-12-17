import httpx
import pytest

import app.agent_runtime.llm as llm_module
from app.agent_runtime.llm import LLMClient, LLMConfigurationError, LLMTransportError


class FlakyClient:
    def __init__(self, failures: int, payload: dict | None = None):
        self.failures = failures
        self.payload = payload or {"choices": [{"message": {"content": "ok"}}]}
        self.calls = 0
        self.close_calls = 0

    def post(self, url, **_kwargs):
        self.calls += 1
        request = httpx.Request("POST", url)
        if self.calls <= self.failures:
            raise httpx.ReadError(
                "[SSL: UNEXPECTED_EOF_WHILE_READING] upstream-secret", request=request
            )
        return httpx.Response(200, request=request, json=self.payload)

    def close(self):
        self.close_calls += 1


def make_client(monkeypatch, flaky: FlakyClient, retries: int = 2) -> LLMClient:
    monkeypatch.setenv("LLM_API_KEY", "secret-test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://secret-upstream.example/v1")
    monkeypatch.setenv("LLM_RETRY_COUNT", str(retries))
    monkeypatch.setattr(llm_module.time, "sleep", lambda _seconds: None)
    client = LLMClient()
    client._client.close()
    client._client = flaky
    client._make_client = lambda: flaky
    return client


def test_tls_eof_rebuilds_connection_and_retries(monkeypatch):
    flaky = FlakyClient(failures=1)
    client = make_client(monkeypatch, flaky)
    assert client.complete([{"role": "user", "content": "ping"}]) == "ok"
    assert flaky.calls == 2
    assert flaky.close_calls == 1


def test_exhausted_transport_error_is_retryable_and_sanitized(monkeypatch):
    flaky = FlakyClient(failures=9)
    client = make_client(monkeypatch, flaky, retries=1)
    with pytest.raises(LLMTransportError) as error:
        client.complete_json([{"role": "user", "content": "json"}])
    message = str(error.value)
    assert "稍后重试" in message
    assert "UNEXPECTED_EOF" not in message
    assert "secret" not in message
    # complete_json must not mistake a network failure for malformed JSON and
    # launch an additional format-repair request.
    assert flaky.calls == 2


def test_native_tool_call_survives_one_tls_disconnect(monkeypatch):
    payload = {
        "choices": [{"message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "finish-1",
                "type": "function",
                "function": {"name": "finish_run", "arguments": "{}"},
            }],
        }}]
    }
    flaky = FlakyClient(failures=1, payload=payload)
    client = make_client(monkeypatch, flaky)
    message = client.tool_turn([], [])
    assert message["tool_calls"][0]["function"]["name"] == "finish_run"
    assert flaky.calls == 2


def test_billing_failure_is_non_retryable_and_opens_eval_circuit(monkeypatch):
    class BillingClient(FlakyClient):
        def post(self, url, **_kwargs):
            self.calls += 1
            request = httpx.Request("POST", url)
            return httpx.Response(402, request=request, json={"error": "quota"})

    client = make_client(monkeypatch, BillingClient(failures=0), retries=3)
    with pytest.raises(LLMConfigurationError, match="额度"):
        client.complete([{"role": "user", "content": "ping"}])
    assert client._client.calls == 1


def test_usage_and_response_model_are_recorded(monkeypatch):
    payload = {
        "model": "deepseek-chat-versioned",
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        "choices": [{"message": {"content": "ok"}}],
    }
    client = make_client(monkeypatch, FlakyClient(failures=0, payload=payload))
    assert client.complete([{"role": "user", "content": "ping"}]) == "ok"
    assert client.usage == {
        "requests": 1, "prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14,
    }
    assert client.response_models == {"deepseek-chat-versioned"}
