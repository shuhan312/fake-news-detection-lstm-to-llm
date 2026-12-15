"""执行层：读状态 → 请求决策 → 执行一步 → 用返回结果更新状态。"""
import sqlite3
from collections.abc import Callable
from time import monotonic

from . import memory
from .assessment import UNKNOWN, assess
from .planner import ToolRouter, decide
from .state import Action, AgentState, Result
from .tools import Passage


def verify(db: sqlite3.Connection, claim: str, now: int,
           retrieve: Callable[[str], list[Passage]], ttl: int = 60, *,
           max_searches: int = 2, max_steps: int = 5, seconds: float = 10,
           router: ToolRouter | None = None) -> Result:
    """核查一条陈述。now 用于模拟记忆时间，seconds 限制实际运行时间。"""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("陈述不能为空")
    if max_searches < 0 or max_steps < 1 or ttl <= 0 or seconds <= 0:
        raise ValueError("检索次数不能为负，步骤和时间限制必须为正")
    state = AgentState(" ".join(claim.split()))
    # monotonic 不受系统时钟调整影响。这里在步骤边界检查，不能中断阻塞中的工具。
    deadline = monotonic() + seconds
    for _ in range(max_steps):
        if monotonic() >= deadline:
            state.trace.append("time_limit")
            break
        action, reason = decide(state, max_searches)
        # 第一次需要搜索时才询问模型。命中记忆、重试和写入都由本地规则处理。
        if (router and router.mode != "rules" and action == Action.SEARCH
                and state.searches == 0):
            remaining = deadline - monotonic()
            if remaining <= 0:
                state.trace.append("time_limit")
                break
            action, reason = router.select(state, remaining)
            if monotonic() >= deadline:
                state.trace.append("time_limit")
                break
            if action == Action.STOP:
                state.decisions.append(f"stop → {reason}")
                break
        state.decisions.append(f"{action.value} → {reason}")

        if action == Action.STOP:
            state.trace.append("no_candidates" if state.items == [] else "search_limit")
            break

        if action == Action.LOOKUP:
            status, cached = memory.lookup(db, state.claim, now)
            state.memory_status = status
            state.trace.append("memory=" + status)
            if cached:
                state.items = [cached]

        elif action == Action.SEARCH:
            # 先扣预算。否则连续超时的请求可能无限重试。
            state.searches += 1
            state.trace.append(f"offline_search={state.searches}")
            try:
                rows = retrieve(state.claim)
            except TimeoutError:
                state.trace.append("timeout")
                continue  # 交回 planner 决定是否还能重试
            except OSError:
                state.trace.append("tool_error")
                break
            if not isinstance(rows, list) or not all(isinstance(p, Passage) for p in rows):
                state.trace.append("invalid_tool_output")
                break
            state.items = rows

        elif action == Action.ASSESS:
            # 写入权留在应用层。只有通过校验的新证据才允许入库。
            verdict, item = assess(state.claim, state.items or [])
            if item is None:
                state.trace.append("missing_or_conflicting_evidence")
                break
            if monotonic() >= deadline:
                state.trace.append("time_limit")
                break
            if state.memory_status == "hit":
                state.trace.append("reused")
            else:
                memory.append(db, state.claim, now, ttl, item)
                state.trace.append("saved")
            return Result(verdict, item, state.trace, state.searches, state.decisions)
    else:
        # for 正常耗尽时执行，提前 break 时跳过。
        state.trace.append("step_limit")

    return Result(UNKNOWN, None, state.trace + ["no_write"], state.searches, state.decisions)
