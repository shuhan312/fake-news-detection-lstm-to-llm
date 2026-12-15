"""SQLite 长期记忆。核查日志和可以复用的记忆分开保存。"""
import sqlite3
from pathlib import Path

import numpy as np

from . import conflict, vector_index
from .assessment import UNKNOWN, assess, matching_hosts, variants
from .tools import Passage

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data/agent/demo.sqlite3"


def setup(db: sqlite3.Connection) -> None:
    """每次打开连接都要启用外键。拒绝直接改写早期单表数据库。"""
    if db.in_transaction:
        raise ValueError("请在开始事务前调用 setup")
    db.execute("PRAGMA foreign_keys = ON")
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='demo_memory'").fetchone():
        raise ValueError("检测到旧版单表数据库，请保留原文件并为新版选择新的数据库路径")
    db.executescript(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))


def lookup_version(db: sqlite3.Connection, claim: str, now: int) -> tuple[str, list[Passage], int | None]:
    """先选当前时间可见的最新版本，再检查过期时间，防止旧版本重新生效。"""
    # 三种表达中，较新的更正优先。同秒写入时用自增版本 ID 打破平局。
    forms = variants(claim)
    placeholders = ",".join("?" for _ in forms)
    row = db.execute(f"""
        SELECT v.id, v.valid_until, c.text, a.archived_at FROM memory_versions v
        JOIN claims c ON v.claim_id = c.id
        LEFT JOIN memory_archives a ON a.version_id=v.id
        WHERE c.text IN ({placeholders}) AND v.verified_at <= ?
        ORDER BY v.verified_at DESC, v.id DESC LIMIT 1
    """, (*forms, now)).fetchone()
    if row is None or row[2] != claim:
        return "miss", [], None  # 其他表述必须先走检索和校验
    if now >= row[1]:
        return "expired", [], None
    if row[3] is not None and row[3] <= now:
        return "archived", [], None
    rows = db.execute("""
        SELECT e.title, e.body, m.score FROM memory_evidence m
        JOIN evidence e ON m.evidence_id = e.id
        WHERE m.version_id = ? ORDER BY m.score DESC, e.id
    """, (row[0],))
    items = [Passage(*r) for r in rows]
    return ("hit", items, row[0]) if items else ("miss", [], None)


def lookup_all(db: sqlite3.Connection, claim: str, now: int) -> tuple[str, list[Passage]]:
    """普通查询不计入访问次数。只有 Agent 核查成功才算复用。"""
    status, items, _ = lookup_version(db, claim, now)
    return status, items


def lookup(db: sqlite3.Connection, claim: str, now: int) -> tuple[str, Passage | None]:
    """兼容第一版的单条证据查询。Agent 自身会读取全部来源。"""
    status, items = lookup_all(db, claim, now)
    return status, items[0] if items else None


def _evidence_id(db: sqlite3.Connection, item: Passage) -> int:
    """同一来源、同一正文共用一个 ID，避免重复复制文本。"""
    key = (item.title, item.text)
    db.execute("INSERT INTO evidence(title,body) VALUES (?,?) ON CONFLICT DO NOTHING", key)
    return db.execute("SELECT id FROM evidence WHERE title=? AND body=?", key).fetchone()[0]


def record(db: sqlite3.Connection, claim: str, now: int, ttl: int, verdict: str,
           items: list[Passage], trace: list[str], decisions: list[str], searches: int,
           *, new_version: str | None = None, vector: np.ndarray | None = None,
           reused_version: int | None = None, correction: conflict.Correction | None = None) -> None:
    """一次任务使用一个事务。任何一步失败，日志、版本和证据关联一起回滚。"""
    original_hosts = matching_hosts(claim, items)
    hosts = original_hosts
    if correction is not None:
        # 独立复核公告，避免仅凭调度器标记就把冲突结果写进长期记忆。
        items, status = conflict.resolve(claim, items, correction, now)
        if status != "correction_verified" or assess(claim, items)[0] != verdict:
            raise ValueError("更正未通过写入检查")
        hosts = matching_hosts(claim, items)
    if new_version and (verdict == UNKNOWN or assess(claim, items)[0] != verdict):
        raise ValueError("拒绝保存未经证据支持的结论")

    with db:
        db.execute("INSERT INTO claims(text) VALUES (?) ON CONFLICT DO NOTHING", (claim,))
        cid = db.execute("SELECT id FROM claims WHERE text=?", (claim,)).fetchone()[0]
        run = db.execute("""
            INSERT INTO verification_runs(claim_id, checked_at, verdict, searches, trace)
            VALUES (?, ?, ?, ?, ?)
        """, (cid, now, verdict, searches, " → ".join(trace))).lastrowid
        db.executemany("INSERT INTO decisions VALUES (?,?,?)",
                       [(run, i, d) for i, d in enumerate(decisions, 1)])

        if reused_version is not None:
            db.execute("INSERT INTO memory_hits(run_id, version_id) VALUES (?,?)", (run, reused_version))

        if len(original_hosts) > 1:
            for group in original_hosts.values():
                for item in group:
                    db.execute("INSERT INTO conflicts VALUES (?,?) ON CONFLICT DO NOTHING",
                               (run, _evidence_id(db, item)))
        if correction is not None:
            before = Passage(correction.source, correction.previous, 0.0)
            after = Passage(correction.source, correction.replacement, 0.0)
            db.execute("INSERT INTO corrections VALUES (?,?,?,?)",
                       (run, _evidence_id(db, before), _evidence_id(db, after), correction.published_at))
        if not new_version:
            return  # 命中、冲突或失败，只记日志，不刷新有效期

        version = db.execute("""
            INSERT INTO memory_versions(claim_id, run_id, verified_at, valid_until, reason)
            VALUES (?, ?, ?, ?, ?)
        """, (cid, run, now, now + ttl, new_version)).lastrowid
        # 新向量与版本、证据使用同一个事务，写入失败就一起回滚。
        if vector is not None:
            vector_index.save(db, cid, claim, vector)
        for item in next(iter(hosts.values())):
            db.execute("""
                INSERT INTO memory_evidence VALUES (?,?,?)
                ON CONFLICT(version_id,evidence_id) DO UPDATE SET score=max(score,excluded.score)
            """, (version, _evidence_id(db, item), item.score))


def history(db: sqlite3.Connection) -> list[tuple]:
    """最近十次核查。LEFT JOIN 让没有生成新版本的任务也能显示。"""
    return db.execute("""
        SELECT r.id, c.text, r.verdict, r.searches, r.trace, v.id
        FROM verification_runs r JOIN claims c ON r.claim_id=c.id
        LEFT JOIN memory_versions v ON v.run_id=r.id
        ORDER BY r.id DESC LIMIT 10
    """).fetchall()
