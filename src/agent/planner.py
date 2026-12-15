"""决策层只读状态，不操作数据库、不执行搜索，方便单独测试。"""
from .state import Action, AgentState


def decide(state: AgentState, max_searches: int) -> tuple[Action, str]:
    """每次只选一个动作。执行后会带着新状态回来重新判断。"""
    if state.memory_status is None:
        return Action.LOOKUP, "先检查 SQLite 中有没有可用的历史证据"

    if state.needs_recheck:
        if state.searches >= max_searches:
            return Action.STOP, "证据冲突，已没有补查预算"
        return Action.RECHECK, "同一届比赛出现不同主办城市，查询原始登记册的更正公告"

    # 即使刚用完最后一次检索机会，也要允许评估已经拿到的证据。
    if state.items is not None:
        if not state.items:
            return Action.STOP, "检索正常返回，但没有候选证据"
        if state.memory_status == "hit":
            return Action.ASSESS, "已有有效记忆，跳过检索，重新检查证据"
        return Action.ASSESS, "已取得候选段落，检查来源、年份和主办城市"

    if state.searches >= max_searches:
        return Action.STOP, "检索次数已达上限，停止并保留原有记忆"
    if state.searches:
        return Action.SEARCH, "上次检索超时，预算允许重试"
    if state.memory_status == "archived":
        return Action.SEARCH, "原版本已归档，必须重新获取证据"
    if state.memory_status == "expired":
        return Action.SEARCH, "旧证据已过期，需要重新检索"
    return Action.SEARCH, "没有历史记录，检索本地登记册"


class ToolRouter:
    """多条陈述共享一次运行的 API 预算。仅在首次需要检索时咨询模型。"""

    def __init__(self, mode: str, max_api_calls: int = 1):
        if mode not in ("rules", "mock", "claude") or max_api_calls < 0:
            raise ValueError("工具模式或预算无效")
        self.mode = mode
        self.remaining = max_api_calls
        self.api_calls = 0
        self.tokens = 0

    def select(self, state: AgentState, timeout: float) -> tuple[Action, str]:
        """由执行层先检查时间和搜索预算。拒绝非法请求后停止，不写库。"""
        from .llm_client import propose

        if self.mode == "claude":
            if self.remaining == 0:
                state.trace.append("api_limit")
                return Action.STOP, "本次运行的 API 预算已用完"
            if len(state.claim) > 500:
                state.trace.append("input_limit")
                return Action.STOP, "陈述超过演示输入上限，未发送"
            # 在请求发出前扣减，即使超时也不自动重复付费调用。
            self.remaining -= 1
            self.api_calls += 1

        state.trace.append(self.mode + "_request")
        try:
            proposal = propose(state.claim, state.memory_status, timeout, self.mode)
        except ValueError:
            state.trace.append("invalid_proposal")
            return Action.STOP, "模型返回无效或参数与原文不一致，拒绝调用"
        except OSError:
            state.trace.append("api_error")
            return Action.STOP, "请求失败，停止本条核查"

        self.tokens += proposal.tokens
        if proposal.action == Action.STOP:
            state.trace.append("tool_stop")
            return Action.STOP, f"{self.mode} 选择 stop，未执行搜索"
        return Action.SEARCH, f"{self.mode} 建议 search(year={proposal.year})，已核对原文年份"
