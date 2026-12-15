"""用假 HTTP 响应走完整的 Claude 请求路径，不使用真实密钥或网络。"""
import json
import sqlite3
from contextlib import closing
from io import BytesIO

import pytest

from src.agent import llm_client, memory
from src.agent.demo import CLAIM, UNKNOWN, register
from src.agent.orchestrator import verify
from src.agent.planner import ToolRouter
from src.agent.tools import Passage


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    monkeypatch.setattr(llm_client, "urlopen", lambda *a, **kw: pytest.fail("禁止联网"))
    with closing(sqlite3.connect(":memory:")) as conn:
        memory.setup(conn)
        yield conn


def response(name, args):
    return {"stop_reason": "tool_use",
            "content": [{"type": "tool_use", "name": name, "input": args}],
            "usage": {"input_tokens": 90, "output_tokens": 10}}


def local(claim):
    assert claim == CLAIM
    return [Passage("Demo register A", register("Aster"), 0.7)]


def test_mock_cold_warm_and_stop(db):
    router = ToolRouter("mock")
    assert verify(db, CLAIM, 0, local, router=router).searches == 1
    assert verify(db, CLAIM, 1, local, router=router).searches == 0
    assert verify(db, "Who won?", 2, local, router=router).searches == 0
    assert router.api_calls == 0


def test_request_budget_and_cache(db, monkeypatch):
    def fake_http(req, timeout):
        assert 0 < timeout <= 10
        payload = json.loads(req.data)
        assert {t["name"] for t in payload["tools"]} == {"search", "stop"}
        assert json.loads(payload["messages"][0]["content"])["claim"] == CLAIM
        return BytesIO(json.dumps(response("search", {"year": "2024"})).encode())

    monkeypatch.setattr(llm_client, "urlopen", fake_http)
    router = ToolRouter("claude", 1)
    assert verify(db, CLAIM, 0, local, router=router).verdict == "Supported"
    assert verify(db, CLAIM, 1, local, router=router).verdict == "Supported"
    assert "api_limit" in verify(db, CLAIM, 60, local, router=router).trace
    assert (router.api_calls, router.tokens) == (1, 100)


@pytest.mark.parametrize("payload", [
    b"broken JSON", b"null",
    json.dumps(response("save_memory", {})).encode(),
    json.dumps(response("search", {"year": "2025"})).encode(),
    json.dumps(response("search", {"year": "2024", "sql": "unexpected"})).encode(),
    json.dumps({"stop_reason": "tool_use", "content": response("stop", {})["content"] * 2}).encode(),
])
def test_reject_and_do_not_write(db, monkeypatch, payload):
    monkeypatch.setattr(llm_client, "urlopen", lambda *a, **kw: BytesIO(payload))
    result = verify(db, CLAIM, 0, local, router=ToolRouter("claude"))
    assert "invalid_proposal" in result.trace and result.searches == 0
    assert result.verdict == UNKNOWN and memory.lookup(db, CLAIM, 0)[0] == "miss"


def test_timeout_does_not_retry_paid_request(db, monkeypatch):
    def offline(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(llm_client, "urlopen", offline)
    router = ToolRouter("claude", 2)
    result = verify(db, CLAIM, 0, local, router=router)
    assert "api_error" in result.trace and router.api_calls == 1
    assert memory.lookup(db, CLAIM, 0)[0] == "miss"


def test_zero_search_budget_skips_model(db):
    router = ToolRouter("claude")
    result = verify(db, CLAIM, 0, local, max_searches=0, router=router)
    assert router.api_calls == result.searches == 0
