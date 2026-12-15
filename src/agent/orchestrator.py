"""执行层：读状态 → 请求决策 → 执行一步 → 用返回结果更新状态。"""
import sqlite3
from collections.abc import Callable
from time import monotonic

from . import memory, retrieval, vector_index
from .assessment import UNKNOWN, assess, matching_hosts
from .conflict import Correction, resolve
from .planner import ToolRouter, decide
from .state import Action, AgentState, Result
from .tools import Passage


def verify(db: sqlite3.Connection, claim: str, now: int,
           retrieve: Callable[[str], list[Passage]], ttl: int = 60, *,
           max_searches: int = 2, max_steps: int = 5, seconds: float = 10,
           router: ToolRouter | None = None, mode: str = "exact",
           top_k: int = 3, threshold: float = 0.35,
           recheck: Callable[[str], Correction | None] | None = None,
           use_memory: bool = True) -> Result:
    """核查一条陈述。now 用于模拟记忆时间，seconds 限制实际运行时间。"""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("陈述不能为空")
    if max_searches < 0 or max_steps < 1 or ttl <= 0 or seconds <= 0:
        raise ValueError("检索次数不能为负，步骤和时间限制必须为正")
    if mode not in retrieval.MODES or top_k < 1 or not 0 <= threshold <= 1:
        raise ValueError("请检查检索模式、候选数量和阈值")
    # 保留原始证据供审计；只有通过校验的更正才能进入第二次评估。
    correction = None
    revised = None
    reused_version = None
    stats = vector_index.VectorStats()
    state = AgentState(" ".join(claim.split()))
    # 无记忆对照组仍保留决策和核查日志，跳过检索和新版本写入。
    if not use_memory:
        state.memory_status = "disabled"
        state.trace.append("memory=disabled")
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
            status, cached, reused_version = memory.lookup_version(db, state.claim, now)
            # 精确命中时省去向量计算。相似度只负责筛选，最终仍须重新核查证据。
            if status == "miss" and mode != "exact":
                match, notes = retrieval.find(db, state.claim, now, mode, top_k, threshold, stats=stats)
                if stats.query is not None:
                    state.decisions.append(f"历史向量复用 {stats.reused} 条，补建 {stats.built} 条，查询编码 1 条")
                state.decisions.extend(notes)
                if match:
                    status, cached, reused_version = memory.lookup_version(db, match, now)
                    state.trace.append("matched=" + mode)
            state.memory_status = status
            state.trace.append("memory=" + status)
            if cached:
                state.items = cached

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

        elif action == Action.RECHECK:
            # 与普通检索共用次数预算。没有公告或工具失败都保留原冲突。
            state.searches += 1
            state.needs_recheck = False
            state.trace.append("recheck")
            try:
                notice = recheck(state.claim)
            except TimeoutError:
                state.trace.append("recheck_timeout")
                break
            except OSError:
                state.trace.append("recheck_error")
                break
            if monotonic() >= deadline:
                state.trace.append("time_limit")
                break
            if notice is None:
                state.trace.append("no_correction")
                break
            revised, status = resolve(state.claim, state.items, notice, now)
            state.trace.append(status)
            if status != "correction_verified":
                break
            correction = notice

        elif action == Action.ASSESS:
            # 写入权留在应用层。只有通过校验的新证据才允许入库。
            candidates = revised if revised is not None else state.items or []
            verdict, item = assess(state.claim, candidates)
            if item is None:
                if len(matching_hosts(state.claim, candidates)) > 1:
                    state.trace.append("conflict")
                    if recheck is not None and correction is None and reused_version is None:
                        state.needs_recheck = True
                        continue
                else:
                    state.trace.append("missing_evidence")
                break
            if monotonic() >= deadline:
                state.trace.append("time_limit")
                break
            vector = None
            reason = None
            if not use_memory:
                state.trace.append("log_only")
            elif state.memory_status == "hit":
                state.trace.append("reused")
            elif state.memory_status == "archived" and db.execute("""
                SELECT 1 FROM memory_versions v JOIN claims c ON c.id=v.claim_id
                WHERE c.text=? AND v.verified_at=?
            """, (state.claim, now)).fetchone():
                # 旧版表按秒区分版本。若同秒归档并重新核查，只返回本次结果，避免覆盖。
                state.trace.append("same_second_no_version")
            else:
                reason = {"expired": "expired_refresh", "archived": "archive_refresh"}.get(
                    state.memory_status, "first_check")
                if correction:
                    reason = "source_correction"
                if mode in ("semantic", "hybrid"):
                    # 空库首条记忆尚未执行过向量搜索。已有查询向量时直接用它。
                    vector = stats.query
                    if vector is None:
                        vector = vector_index.encode(retrieval.load_encoder(), [state.claim])[0]
                    if monotonic() >= deadline:
                        state.trace.append("time_limit")
                        break
                    state.trace.append("vector_saved")
                state.trace.append("saved")
            # 只有新证据通过审核才创建版本。命中时只记录本次核查。
            memory.record(db, state.claim, now, ttl, verdict, state.items or [],
                          state.trace, state.decisions, state.searches, new_version=reason, vector=vector,
                          reused_version=reused_version, correction=correction)
            return Result(verdict, item, state.trace, state.searches, state.decisions)
    else:
        # for 正常耗尽时执行，提前 break 时跳过。
        state.trace.append("step_limit")

    state.trace.append("no_write")
    memory.record(db, state.claim, now, ttl, UNKNOWN, state.items or [],
                  state.trace, state.decisions, state.searches)
    return Result(UNKNOWN, None, state.trace, state.searches, state.decisions)
