"""处理虚构登记册的更正公告。公告只能由调用方指定的补查工具提供。"""
from dataclasses import dataclass

from .assessment import matching_hosts
from .tools import Passage


@dataclass(frozen=True)
class Correction:
    """原始发布者明确指出哪一段有误、应该换成什么，时间与核查时钟一致。"""
    source: str
    previous: str
    replacement: str
    published_at: int


def resolve(claim: str, original: list[Passage], notice: Correction, now: int
            ) -> tuple[list[Passage], str]:
    """更正只有在原文、来源、时间和赛事都能对上时才有效。失败返回原始冲突。"""
    if not isinstance(notice, Correction) or type(notice.published_at) is not int or not all(
        isinstance(s, str) and s.strip() for s in (notice.source, notice.previous, notice.replacement)
    ):
        return original, "invalid_notice"
    if notice.published_at > now:
        return original, "future_notice"
    groups = matching_hosts(claim, original)
    relevant = [p for group in groups.values() for p in group]
    if len(groups) < 2 or not any(
        p.title == notice.source and p.text == notice.previous for p in relevant
    ):
        return original, "source_mismatch"

    # 只能更正自己发过的那一条。新段落也必须通过相同的来源、年份校验。
    # 分数 0 表示公告没有 TF-IDF 检索分数，不把它伪装成高分候选。
    updated = Passage(notice.source, notice.replacement, 0.0)
    if not matching_hosts(claim, [updated]):
        return original, "event_mismatch"
    revised = [p for p in relevant if (p.title, p.text) != (notice.source, notice.previous)]
    revised.append(updated)
    if len(matching_hosts(claim, revised)) != 1:
        return original, "still_conflicting"
    return revised, "correction_verified"
