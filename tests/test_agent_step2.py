"""检查决策路径及预算边界，所有检索均为离线。"""
import sqlite3
from contextlib import closing

import pytest

from src.agent import memory, orchestrator
from src.agent.assessment import UNKNOWN, register
from src.agent.demo import CLAIM, timeout
from src.agent.orchestrator import verify
from src.agent.planner import decide
from src.agent.state import Action, AgentState
from src.agent.tools import Passage


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        memory.setup(conn)
        yield conn


def local(_):
    return [Passage("Demo register A", register("Aster"), 0.9)]


def test_decide_without_database():
    state = AgentState(CLAIM)
    assert decide(state, 1)[0] == Action.LOOKUP
    state.memory_status = "expired"
    assert decide(state, 1)[0] == Action.SEARCH
    state.items = []
    assert decide(state, 1)[0] == Action.STOP


def test_no_budget_still_allows_reuse(db):
    miss = verify(db, CLAIM, 0, timeout, max_searches=0)
    assert miss.searches == 0 and miss.verdict == UNKNOWN
    assert verify(db, CLAIM, 1, local, max_searches=1).verdict == "Supported"
    hit = verify(db, CLAIM, 2, timeout, max_searches=0)
    assert hit.searches == 0 and hit.verdict == "Supported"
    assert [d.split()[0] for d in hit.decisions] == ["lookup", "assess"]


def test_retry_then_success(db):
    def flaky(claim):
        if not attempts:
            attempts.append(claim)
            raise TimeoutError
        return local(claim)

    attempts = []
    result = verify(db, CLAIM, 0, flaky)
    assert result.searches == 2 and result.verdict == "Supported"
    assert "timeout" in result.trace


@pytest.mark.parametrize("rows,reason", [([], "no_candidates"), ([{}], "invalid_tool_output")])
def test_bad_or_empty_response(db, rows, reason):
    result = verify(db, CLAIM, 0, lambda _: rows)
    assert result.searches == 1 and reason in result.trace
    assert memory.lookup(db, CLAIM, 0)[0] == "miss"


def test_step_limit_prevents_unchecked_write(db):
    result = verify(db, CLAIM, 0, local, max_steps=2)
    assert result.trace[-2:] == ["step_limit", "no_write"]
    assert memory.lookup(db, CLAIM, 0)[0] == "miss"


def test_slow_search_cannot_write(db, monkeypatch):
    # 模拟工具耗时 11 秒，避免让测试真的等待。
    ticks = iter([0, 0, 0, 11])
    monkeypatch.setattr(orchestrator, "monotonic", lambda: next(ticks))
    result = verify(db, CLAIM, 0, local, seconds=10)
    assert result.trace[-2:] == ["time_limit", "no_write"]
    assert memory.lookup(db, CLAIM, 0)[0] == "miss"
