"""活跃记忆管理。归档只取消版本的检索资格，不删除审计记录。"""
import sqlite3
from dataclasses import dataclass

from .assessment import canonical
from .vector_index import DIM

POLICIES = ("lru", "lfu", "sources", "hybrid")
VECTOR_BYTES = DIM * 4  # 为每条活跃记忆预留一个 384 维 FP32 向量


@dataclass(frozen=True)
class Version:
    id: int
    claim_id: int
    text: str
    created: int
    expires: int


def latest(db: sqlite3.Connection, now: int) -> list[Version]:
    """先按事实选出最新版本，再判断归档状态，避免旧说法重新生效。"""
    rows = db.execute("""
        SELECT v.id, c.id, c.text, v.verified_at, v.valid_until, a.archived_at
        FROM memory_versions v JOIN claims c ON c.id=v.claim_id
        LEFT JOIN memory_archives a ON a.version_id=v.id
        WHERE v.verified_at<=?
        ORDER BY v.verified_at DESC, v.id DESC
    """, (now,))
    seen = set()
    result = []
    for vid, cid, text, created, expires, archived in rows:
        key = canonical(text)
        if key in seen:
            continue
        seen.add(key)
        if archived is None or archived > now:
            result.append(Version(vid, cid, text, created, expires))
    return result


@dataclass(frozen=True)
class Usage:
    version: Version
    hits: int
    last_used: int
    sources: int

    def priority(self, policy: str, now: int) -> tuple:
        """分数越大越优先保留。来源数只统计不同标题，不代表事实可靠性。"""
        if policy == "lru":
            score = self.last_used
        elif policy == "lfu":
            score = self.hits
        elif policy == "sources":
            score = self.sources
        else:
            # 四项分数都压到 0～1。权重仅为演示假设，需要用后续实验验证。
            life = self.version.expires - self.version.created
            recency = 1 / (1 + (now - self.last_used) / life)
            frequency = self.hits / (self.hits + 1)
            freshness = (self.version.expires - now) / life
            coverage = min(self.sources / 2, 1)
            score = 0.3 * recency + 0.3 * frequency + 0.2 * freshness + 0.2 * coverage
        return score, self.last_used, self.version.id


def plan(db: sqlite3.Connection, now: int, policy: str = "lru",
         capacity: int | None = None, vector_bytes: int | None = None) -> list[tuple[Usage, str]]:
    """返回每条记录的保留或归档原因。只读预览，可对同一数据库比较不同策略。"""
    if policy not in POLICIES or any(type(n) is not int or n < 0
                                    for n in (capacity, vector_bytes) if n is not None):
        raise ValueError("策略无效或容量不是非负整数")
    versions = latest(db, now)
    limit = len(versions) if capacity is None else capacity
    if vector_bytes is not None:
        limit = min(limit, vector_bytes // VECTOR_BYTES)
    # 两个独立聚合避免多条证据和多次访问 JOIN 后把命中数重复计算。
    hits = {vid: (count, last) for vid, count, last in db.execute("""
        SELECT h.version_id, count(*), max(r.checked_at)
        FROM memory_hits h JOIN verification_runs r ON r.id=h.run_id
        WHERE r.checked_at<=? GROUP BY h.version_id
    """, (now,))}
    sources = dict(db.execute("""
        SELECT m.version_id, count(DISTINCT e.title)
        FROM memory_evidence m JOIN evidence e ON e.id=m.evidence_id GROUP BY m.version_id
    """))
    decisions, active = [], []
    for v in versions:
        count, last = hits.get(v.id, (0, v.created))
        usage = Usage(v, count, last, sources.get(v.id, 0))
        if now >= v.expires:
            decisions.append((usage, "expired"))
        else:
            active.append(usage)
    active.sort(key=lambda u: u.priority(policy, now), reverse=True)
    for i, usage in enumerate(active):
        decisions.append((usage, "keep" if i < limit else policy))
    return decisions


def maintain(db: sqlite3.Connection, now: int, policy: str = "lru",
             capacity: int | None = None, vector_bytes: int | None = None) -> list[tuple[Usage, str]]:
    """在同一事务中规划并归档。只影响本次维护，不永久设置容量。"""
    if db.in_transaction:
        raise ValueError("请在独立事务中执行归档")
    with db:
        db.execute("BEGIN IMMEDIATE")
        decisions = plan(db, now, policy, capacity, vector_bytes)
        db.executemany("""
            INSERT INTO memory_archives(version_id, archived_at, reason, hits, last_used, sources)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [(u.version.id, now, reason, u.hits, u.last_used, u.sources)
              for u, reason in decisions if reason != "keep"])
    return decisions
