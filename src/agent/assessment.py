"""合成证据的校验规则，只适用于虚构的 Demo Cup。"""
import re
from .tools import Passage

# 必须完整匹配，避免把否定句、不同年份或附加条件误当成同一事实。
PATTERN = re.compile(r"([A-Z][a-z]+) hosted the ([0-9]{4}) Demo Cup\.")
NOTE = " The official event register records exactly one host city for each annual edition of this fictional competition."
UNKNOWN = "Insufficient Evidence"


def canonical(claim: str) -> str:
    """只转换明确支持的两种改写。保留否定词和其他条件，避免把不同事实合并。"""
    held = re.fullmatch(r"The ([0-9]{4}) Demo Cup was held in ([A-Z][a-z]+)\.", claim)
    if held:
        return f"{held[2]} hosted the {held[1]} Demo Cup."
    host = re.fullmatch(r"([A-Z][a-z]+) was the host of the ([0-9]{4}) Demo Cup\.", claim)
    if host:
        return f"{host[1]} hosted the {host[2]} Demo Cup."
    return claim


def variants(claim: str) -> tuple[str, ...]:
    """只用于查询同一事实是否有更新版本，不依靠向量分数判断版本先后。"""
    key = canonical(claim)
    fact = PATTERN.fullmatch(key)
    if not fact:
        return (claim,)
    city, year = fact.groups()
    return (key, f"The {year} Demo Cup was held in {city}.",
            f"{city} was the host of the {year} Demo Cup.")


def register(city: str, year: int = 2024) -> str:
    """合成证据，长度满足原检索器的 20 词过滤条件。"""
    return f"{city} hosted the {year} Demo Cup." + NOTE


def matching_hosts(claim: str, items: list[Passage]) -> dict[str, list[Passage]]:
    """按主办城市分组，保留每个登记册的证据，方便审核冲突。"""
    target = PATTERN.fullmatch(canonical(claim))
    hosts: dict[str, list[Passage]] = {}
    if not target:
        return hosts
    # 仅在合成数据中已知镜像的原始发布者。按来源和正文去重，不能按票数裁决。
    origins = {"Demo register A": "Demo register A", "Demo register B": "Demo register B",
               "Demo mirror A": "Demo register A", "Demo mirror B": "Demo register B"}
    seen = set()
    for item in items:
        source = origins.get(item.title)
        if not source or not item.text.endswith(NOTE) or (source, item.text) in seen:
            continue
        fact = PATTERN.fullmatch(item.text.removesuffix(NOTE))
        if fact and fact[2] == target[2]:
            seen.add((source, item.text))
            hosts.setdefault(fact[1], []).append(Passage(source, item.text, item.score))
    return hosts


def assess(claim: str, items: list[Passage]) -> tuple[str, Passage | None]:
    """只有一个城市得到支持时才能裁决。多个来源一致时选首条用于展示。"""
    hosts = matching_hosts(claim, items)
    if len(hosts) != 1:
        return UNKNOWN, None
    city, passages = hosts.popitem()
    return ("Supported" if city == PATTERN.fullmatch(canonical(claim))[1] else "Refuted"), passages[0]
