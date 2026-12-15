"""只保存合成演示的证据。重启后仍能按原始陈述查到历史版本。"""
import sqlite3
from .tools import Passage


def setup(db: sqlite3.Connection) -> None:
    # 只追加新版本。联合主键也支持按 claim 查询最近一条记录。
    db.execute("""
        CREATE TABLE IF NOT EXISTS demo_memory (
            claim TEXT NOT NULL, verified_at INTEGER NOT NULL,
            valid_until INTEGER NOT NULL, title TEXT NOT NULL,
            body TEXT NOT NULL, score REAL NOT NULL,
            PRIMARY KEY (claim, verified_at),
            CHECK (valid_until > verified_at)
        )
    """)


def lookup(db: sqlite3.Connection, claim: str, now: int) -> tuple[str, Passage | None]:
    """按模拟时间读取，禁止看到未来版本，也不回退到过期证据。"""
    row = db.execute("""
        SELECT valid_until, title, body, score FROM demo_memory
        WHERE claim = ? AND verified_at <= ? ORDER BY verified_at DESC LIMIT 1
    """, (claim, now)).fetchone()
    if row is None:
        return "miss", None
    if now >= row[0]:
        return "expired", None
    return "hit", Passage(*row[1:])


def append(db: sqlite3.Connection, claim: str, now: int, ttl: int, item: Passage) -> None:
    """仅供应用层校验后调用。事务失败时由 sqlite3 回滚。"""
    with db:
        db.execute("""
            INSERT INTO demo_memory (claim, verified_at, valid_until, title, body, score)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (claim, now, now + ttl, item.title, item.text, item.score))
