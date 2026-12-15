"""离线规则 Agent。虚构比赛每年只有一个主办城市，不能用于真实新闻判断。"""
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from pathlib import Path

from . import memory
from .tools import Passage, search

CLAIM = "Aster hosted the 2024 Demo Cup."
# 必须完整匹配，避免把否定句、不同年份或附加条件误当成同一事实。
PATTERN = re.compile(r"([A-Z][a-z]+) hosted the ([0-9]{4}) Demo Cup\.")
NOTE = " The official event register records exactly one host city for each annual edition of this fictional competition."
UNKNOWN = "Insufficient Evidence"


def register(city: str, year: int = 2024) -> str:
    """合成证据，长度满足原检索器的 20 词过滤条件。"""
    return f"{city} hosted the {year} Demo Cup." + NOTE


def assess(claim: str, items: list[Passage]) -> tuple[str, Passage | None]:
    """应用层独立校验来源、完整句式、年份和唯一主办城市。"""
    target = PATTERN.fullmatch(claim)
    if not target:
        return UNKNOWN, None
    hosts = {}
    for item in items:
        if item.title not in {"Demo register A", "Demo register B"} or not item.text.endswith(NOTE):
            continue
        fact = PATTERN.fullmatch(item.text.removesuffix(NOTE))
        if fact and fact[2] == target[2]:
            hosts[fact[1]] = item
    # 没有有效证据或两个登记册说法冲突时，不能按相似度投票。
    if len(hosts) != 1:
        return UNKNOWN, None
    city, item = hosts.popitem()
    return ("Supported" if city == target[1] else "Refuted"), item


@dataclass(frozen=True)
class Result:
    verdict: str
    evidence: Passage | None
    trace: list[str]
    searches: int


def verify(db: sqlite3.Connection, claim: str, now: int,
           retrieve: Callable[[str], list[Passage]], ttl: int = 60) -> Result:
    """一次任务的短期状态只存在于局部变量中。now 和 ttl 以秒计。"""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("陈述不能为空")
    claim = " ".join(claim.split())  # 只合并空白，保留年份、数字和否定词
    trace = []
    calls = 0
    action = "lookup"
    items = []
    for _ in range(5):  # 即使以后新增分支，也必须在有限步内停止
        if action == "lookup":
            status, cached = memory.lookup(db, claim, now)
            trace.append("memory=" + status)
            items = [cached] if cached else []
            action = "assess" if cached else "search"

        elif action == "search":
            calls += 1
            trace.append(f"offline_search={calls}")
            try:
                items = retrieve(claim)
                action = "assess"
            except TimeoutError:
                trace.append("timeout")
                if calls >= 2:  # 最多重试一次，失败不写入记忆
                    break

        elif action == "assess":
            verdict, item = assess(claim, items)
            if item is None:
                trace.append("missing_or_conflicting_evidence")
                break
            if calls:
                memory.append(db, claim, now, ttl, item)
                trace.append("saved")
            else:
                trace.append("reused")
            return Result(verdict, item, trace, calls)
    return Result(UNKNOWN, None, trace + ["no_write"], calls)


def timeout(_: str) -> list[Passage]:
    """故障注入，模拟超时，不发出网络请求。"""
    raise TimeoutError


def main() -> None:
    pages = {"Demo register A": register("Aster")}

    def offline(claim: str) -> list[Passage]:
        return search(claim, pages=pages)

    # 每次演示使用独立数据库，避免上一次演示影响首次检索。
    with TemporaryDirectory() as folder:
        path = Path(folder) / "demo.sqlite"
        for label, now in [("首次", 0), ("重复", 1), ("过期后更正", 60), ("冲突", 120), ("超时", 121)]:
            if now == 60:
                pages["Demo register A"] = register("Beryl")
            if now == 120:
                pages["Demo register B"] = register("Aster")
            # 每轮重新连接，验证命中来自磁盘，而非 Python 内存变量。
            with closing(sqlite3.connect(path)) as db:
                memory.setup(db)
                result = verify(db, CLAIM, now, timeout if label == "超时" else offline)
                print(f"{label} t={now}s | {' → '.join(result.trace)} | {result.verdict}")
                if result.evidence:
                    print("  ", result.evidence.title, result.evidence.text.removesuffix(NOTE))


if __name__ == "__main__":
    main()
