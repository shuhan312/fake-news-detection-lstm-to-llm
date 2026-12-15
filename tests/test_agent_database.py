"""Day 3：验证真实 SQLite 文件、关系约束、历史版本及事务回滚。"""
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from src.agent import memory
from src.agent.assessment import UNKNOWN, register
from src.agent.demo import CLAIM
from src.agent.orchestrator import verify
from src.agent.tools import Passage


@pytest.fixture
def db(tmp_path):
    with closing(sqlite3.connect(tmp_path / "memory.sqlite")) as conn:
        memory.setup(conn)
        yield conn


def sources(claim):
    return [Passage("Demo register " + title, register("Aster"), 0.8) for title in "AB"]


def test_repeat_refresh_and_dedup(db):
    verify(db, CLAIM, 0, sources)
    verify(db, CLAIM, 59, sources)
    assert memory.lookup(db, CLAIM, 60)[0] == "expired"  # 读操作不能续期
    verify(db, CLAIM, 60, sources)
    assert len(memory.lookup_all(db, CLAIM, 61)[1]) == 2
    assert db.execute("SELECT count(*) FROM claims").fetchone() == (1,)
    assert db.execute("SELECT count(*) FROM evidence").fetchone() == (2,)
    assert db.execute("SELECT count(*) FROM memory_evidence").fetchone() == (4,)
    assert [row[-1] for row in memory.history(db)] == [2, None, 1]
    assert db.execute("SELECT reason FROM memory_versions ORDER BY id").fetchall() == [
        ("first_check",), ("expired_refresh",)]
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_conflicts_are_auditable_but_never_reused(db):
    def conflicting(claim):
        return [sources(claim)[0], Passage("Demo register B", register("Beryl"), 0.7)]

    assert verify(db, CLAIM, 0, conflicting).verdict == UNKNOWN
    assert db.execute("SELECT count(*) FROM conflicts").fetchone() == (2,)
    assert memory.lookup(db, CLAIM, 1) == ("miss", None)
    assert memory.history(db)[0][-1] is None


def test_failure_rolls_back_entire_refresh(db):
    verify(db, CLAIM, 0, sources)
    # 强制最后一步插入失败，检查前面插入的版本、证据、日志有没有一起回滚。
    db.execute("""CREATE TRIGGER fail_link BEFORE INSERT ON memory_evidence
                  BEGIN SELECT RAISE(ABORT, 'simulated failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="simulated failure"):
        verify(db, CLAIM, 60, lambda _: [Passage("Demo register A", register("Beryl"), 1)])
    assert len(memory.history(db)) == 1
    assert db.execute("SELECT count(*) FROM memory_versions").fetchone() == (1,)
    assert db.execute("SELECT count(*) FROM evidence").fetchone() == (2,)
    assert memory.lookup(db, CLAIM, 60)[0] == "expired"


def test_foreign_keys_and_invalid_write(db):
    with pytest.raises(sqlite3.IntegrityError), db:
        db.execute("INSERT INTO decisions VALUES (999,1,'orphan')")
    with pytest.raises(ValueError):
        memory.record(db, CLAIM, 0, 60, "Refuted", sources(CLAIM), [], [], 1,
                      new_version="first_check")
    assert not memory.history(db)


def test_real_process_restart(tmp_path):
    # 每次启动独立解释器。只替换测试库路径，绝不修改用户的长期记忆。
    code = """from pathlib import Path
import sys
from src.agent import memory, demo
memory.DEFAULT_DB = Path(sys.argv.pop(1))
demo.main()
"""
    def run(*args):
        return subprocess.check_output(
            [sys.executable, "-c", code, str(tmp_path / "demo.sqlite"), *args], text=True)

    assert "memory=miss" in run("--persist", CLAIM)
    assert "memory=hit" in run("--persist", "--max-searches", "0", CLAIM)
    history = run("--history")
    assert "搜索 0 次" in history and "搜索 1 次" in history
