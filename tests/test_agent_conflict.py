"""合成更正公告的回归测试，无网络和付费调用。"""
import sqlite3
from contextlib import closing

import pytest

from src.agent import memory
from src.agent.assessment import UNKNOWN, register
from src.agent.conflict import Correction
from src.agent.conflict_demo import A, B, FIX, MIRROR
from src.agent.demo import CLAIM, timeout
from src.agent.orchestrator import verify
from src.agent.tools import Passage


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        memory.setup(conn)
        yield conn


@pytest.mark.parametrize("notice,verdict", [
    (FIX, "Supported"), (Correction(A.title, A.text, B.text, 20), "Refuted")])
def test_correction_audit_and_reuse(db, notice, verdict):
    result = verify(db, CLAIM, 20, lambda _: [A, B, MIRROR], recheck=lambda _: notice)
    assert result.verdict == verdict and result.searches == 2
    assert db.execute("SELECT count(*) FROM conflicts").fetchone() == (2,)
    assert db.execute("""
        SELECT before.body, after.body, c.published_at FROM corrections c
        JOIN evidence before ON before.id=c.previous_id
        JOIN evidence after ON after.id=c.replacement_id
    """).fetchone() == (notice.previous, notice.replacement, notice.published_at)
    status, evidence = memory.lookup_all(db, CLAIM, 21)
    assert status == "hit" and len(evidence) == 2
    assert all(p.text == notice.replacement for p in evidence)
    assert verify(db, CLAIM, 21, timeout, recheck=timeout, max_searches=0).verdict == verdict


@pytest.mark.parametrize("notice,reason", [
    (None, "no_correction"),
    ({"source": B.title}, "invalid_notice"),
    (Correction(B.title, B.text, A.text, 21), "future_notice"),
    (Correction(A.title, B.text, A.text, 10), "source_mismatch"),
    (Correction(B.title, B.text, register("Aster", 2025), 10), "event_mismatch"),
    (Correction(B.title, B.text, register("Cedar"), 10), "still_conflicting"),
])
def test_reject_keeps_original_conflict(db, notice, reason):
    result = verify(db, CLAIM, 20, lambda _: [A, MIRROR, B], recheck=lambda _: notice)
    assert result.verdict == UNKNOWN and reason in result.trace
    assert db.execute("SELECT count(*) FROM conflicts").fetchone() == (2,)
    assert not db.execute("SELECT * FROM corrections").fetchall()
    assert memory.lookup(db, CLAIM, 20)[0] == "miss"


def test_budget_and_timeout(db):
    def conflict(_):
        return [A, B]
    limited = verify(db, CLAIM, 20, conflict, max_searches=1, recheck=timeout)
    assert limited.searches == 1 and "search_limit" in limited.trace
    failed = verify(db, CLAIM, 21, conflict, recheck=timeout)
    assert failed.searches == 2 and "recheck_timeout" in failed.trace
    assert memory.lookup(db, CLAIM, 21)[0] == "miss"


def test_other_year_and_mirror_do_not_count_twice(db):
    rows = [A, MIRROR, Passage(B.title, register("Beryl", 2025), 1)]
    result = verify(db, CLAIM, 20, lambda _: rows, recheck=timeout)
    assert result.verdict == "Supported" and result.searches == 1
    assert memory.lookup_all(db, CLAIM, 21)[1] == [A]


def test_correction_write_is_atomic(db):
    db.execute("""CREATE TRIGGER reject_link BEFORE INSERT ON memory_evidence
                  BEGIN SELECT RAISE(ABORT,'failure'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        verify(db, CLAIM, 20, lambda _: [A, B], recheck=lambda _: FIX)
    assert not db.execute("SELECT * FROM corrections").fetchall()
    assert not db.execute("SELECT * FROM conflicts").fetchall()
    assert not memory.history(db)


def test_database_rejects_future_notice(db):
    with pytest.raises(ValueError):
        memory.record(db, CLAIM, 9, 60, "Supported", [A, B], [], [], 2,
                      new_version="source_correction", correction=FIX)
    assert not memory.history(db)
