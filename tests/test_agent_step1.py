"""只使用本地文件和合成证据，禁止真实网络调用。"""
import sqlite3
from contextlib import closing

import pytest
from src.agent import memory, tools
from src.agent.demo import CLAIM, UNKNOWN, register, timeout, verify


def local(claim):
    return tools.search(claim, pages={"Demo register A": register("Aster")})


def test_offline_never_falls_back_to_network(monkeypatch):
    monkeypatch.setattr(tools.evidence, "retrieve", lambda _: pytest.fail("不应联网"))
    assert tools.search(CLAIM, pages={}) == []
    assert local(CLAIM)[0].title == "Demo register A"


def test_live_adapter_with_fake_response(monkeypatch):
    def fake(claim):
        assert claim == CLAIM
        return {"passages": [{"title": "Example", "text": "Example body", "score": 0.5}]}
    monkeypatch.setattr(tools.evidence, "retrieve", fake)
    assert tools.search(CLAIM) == [tools.Passage("Example", "Example body", 0.5)]


@pytest.mark.parametrize("claim,k", [(" ", 1), (None, 1), (CLAIM, 4), (CLAIM, True)])
def test_invalid_request(claim, k):
    with pytest.raises(ValueError):
        tools.search(claim, pages={}, top_k=k)


def test_bad_score():
    with pytest.raises(ValueError):
        tools.Passage("title", "body", float("nan"))


def test_persistence_versions_and_future_isolation(tmp_path):
    path = tmp_path / "demo.db"
    with closing(sqlite3.connect(path)) as db:
        memory.setup(db)
        first = verify(db, CLAIM, 0, local)
        assert first.verdict == "Supported" and first.searches == 1
    with closing(sqlite3.connect(path)) as db:
        hit = verify(db, CLAIM, 1, timeout)
        assert hit.searches == 0 and hit.evidence == first.evidence
        assert verify(db, CLAIM.replace("2024", "2025"), 2, local).verdict == UNKNOWN
        assert memory.lookup(db, CLAIM, 60)[0] == "expired"
        changed = verify(db, CLAIM, 60, lambda c: tools.search(
            c, pages={"Demo register A": register("Beryl")}))
        assert changed.verdict == "Refuted"
        assert memory.lookup(db, CLAIM, 1)[1] == first.evidence
        assert memory.lookup(db, CLAIM, -1)[0] == "miss"
        assert db.execute("SELECT COUNT(*) FROM demo_memory").fetchone()[0] == 2


def test_conflict_timeout_and_untrusted_source():
    with closing(sqlite3.connect(":memory:")) as db:
        memory.setup(db)
        conflict = {"Demo register A": register("Aster"), "Demo register B": register("Beryl")}
        for pages in [conflict, {"Untrusted": register("Aster")}]:
            result = verify(db, CLAIM, 0, lambda c: tools.search(c, pages=pages))
            assert result.verdict == UNKNOWN
        failure = verify(db, CLAIM, 0, timeout)
        assert failure.searches == 2 and failure.verdict == UNKNOWN
        assert memory.lookup(db, CLAIM, 0)[0] == "miss"
