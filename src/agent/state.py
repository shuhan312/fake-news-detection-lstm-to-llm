"""短期状态：每核查一条陈述，都会新建一个 AgentState。"""
from dataclasses import dataclass, field
from enum import Enum

from .tools import Passage


class Action(Enum):
    """限定可以执行的动作，避免把任意文本当作命令。"""
    LOOKUP = "lookup"
    SEARCH = "search"
    ASSESS = "assess"
    RECHECK = "recheck"
    STOP = "stop"


@dataclass
class AgentState:
    claim: str
    memory_status: str | None = None  # None 表示还没查询，miss 表示查过但没找到
    items: list[Passage] | None = None  # [] 表示工具执行成功，但没有找到证据
    searches: int = 0                 # 每次尝试都计数，包括超时
    needs_recheck: bool = False  # 同年出现多个主办城市，等待补查更正公告
    # 每个任务都需要自己的空列表，防止上一条陈述的记录混进来。
    trace: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Result:
    """返回核查结论、依据、执行记录及每一步的决策理由。"""
    verdict: str
    evidence: Passage | None
    trace: list[str]
    searches: int
    decisions: list[str] = field(default_factory=list)
