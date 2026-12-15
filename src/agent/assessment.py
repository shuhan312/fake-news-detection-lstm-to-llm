"""合成证据的校验规则，只适用于虚构的 Demo Cup。"""
import re
from .tools import Passage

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
