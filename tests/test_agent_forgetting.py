"""离线验证容量约束、归档一致性及访问统计。"""
import sqlite3
from contextlib import closing

import pytest

from src.agent import forgetting, memory, retrieval
from src.agent.forgetting_demo import claim, register_search, seed
from src.agent.orchestrator import verify


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        memory.setup(conn)
        seed(conn)
        yield conn


@pytest.mark.parametrize("policy,years", [
    ("lru", [2022, 2024]), ("lfu", [2021, 2024]),
    ("sources", [2024, 2023]), ("hybrid", [2024, 2021])])
def test_policy_preview_and_apply(db, policy, years):
    preview = forgetting.plan(db, 20, policy, capacity=2)
    assert not db.execute("SELECT * FROM memory_archives").fetchall()
    assert preview == forgetting.maintain(db, 20, policy, capacity=2)
    assert [u.version.text for u, reason in preview if reason == "keep"] == list(map(claim, years))
    assert db.execute("SELECT count(*) FROM memory_archives").fetchone() == (3,)
    assert db.execute("SELECT count(*) FROM memory_versions").fetchone() == (5,)
    assert len(retrieval.active_claims(db, 20)) == 2
    assert all(reason == "keep" for _, reason in forgetting.maintain(db, 20, policy, 2))


def test_time_and_vector_budget(db):
    forgetting.maintain(db, 20, "lru", capacity=3, vector_bytes=3071)
    assert memory.lookup(db, claim(2021), 19)[0] == "hit"
    assert memory.lookup(db, claim(2021), 20)[0] == "archived"
    assert memory.lookup(db, claim(2020), 20)[0] == "expired"
    assert [text for _, text in retrieval.active_claims(db, 20)] == [claim(2022)]
    assert retrieval.find(db, claim(2021), 20, "keyword", 3, 0.1)[0] is None
    assert verify(db, claim(2021), 21, register_search).searches == 1
    assert memory.lookup(db, claim(2021), 22)[0] == "hit"


def test_rephrased_hit_credits_original_version(db):
    verify(db, "The 2023 Demo Cup was held in Aster.", 20, register_search,
           mode="keyword", max_searches=0)
    for now, count in [(19, 0), (21, 1)]:
        u = next(u for u, _ in forgetting.plan(db, now) if u.version.text == claim(2023))
        assert u.hits == count and u.sources == 2


def test_archiving_latest_cannot_resurrect_old_alias(db):
    text = "The 2021 Demo Cup was held in Aster."
    verify(db, text, 21, lambda _: register_search(claim(2021)))
    forgetting.maintain(db, 22, capacity=0)
    assert not retrieval.active_claims(db, 23)
    assert memory.lookup(db, claim(2021), 23)[1] is None
    assert memory.lookup(db, text, 23)[0] == "archived"


def test_archive_rollback(db):
    db.execute("""CREATE TRIGGER fail_archive BEFORE INSERT ON memory_archives
                  WHEN NEW.version_id=2 BEGIN SELECT RAISE(ABORT,'failed'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        forgetting.maintain(db, 20, capacity=0)
    assert not db.execute("SELECT * FROM memory_archives").fetchall()


def test_invalid_capacity(db):
    with pytest.raises(ValueError):
        forgetting.maintain(db, 20, capacity=-1)
    assert not db.in_transaction


def test_same_second_refresh(db):
    forgetting.maintain(db, 4, capacity=0)
    result = verify(db, claim(2024), 4, register_search)
    assert "same_second_no_version" in result.trace
    assert memory.lookup(db, claim(2024), 4)[0] == "archived"
