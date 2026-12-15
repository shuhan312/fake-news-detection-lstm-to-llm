"""只用可计数的假编码器，确保测试不下载模型，亦能发现重复编码。"""
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from src.agent import memory, retrieval, vector_index as index
from src.agent.demo import CLAIM, register, verify
from src.agent.tools import Passage

OTHER = "Beryl hosted the 2024 Demo Cup."
REPHRASE = "The 2024 Demo Cup was held in Aster."


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        result = np.zeros((len(texts), index.DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            result[i, int("Beryl" in text)] = 1
        return result


@pytest.fixture
def encoder(monkeypatch):
    model = Encoder()
    monkeypatch.setattr(retrieval, "load_encoder", lambda: model)
    return model


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        memory.setup(conn)
        yield conn


def local(_):
    return [Passage("Demo register A", register("Aster"), 0.9)]


def test_restart_only_encodes_query(tmp_path, encoder):
    path = tmp_path / "index.db"
    with closing(sqlite3.connect(path)) as db:
        memory.setup(db)
        verify(db, CLAIM, 0, local, mode="hybrid")
        assert db.execute("SELECT length(vector) FROM claim_vectors").fetchone() == (1536,)
    with closing(sqlite3.connect(path)) as db:
        memory.setup(db)
        result = verify(db, REPHRASE, 1, local, mode="hybrid", max_searches=0)
        assert result.verdict == "Supported" and encoder.calls == [[CLAIM], [REPHRASE]]
        assert db.execute("SELECT count(*) FROM claim_vectors").fetchone() == (1,)


@pytest.mark.parametrize("damage", ["DELETE FROM claim_vectors",
                                    "UPDATE claim_vectors SET model_key='old-model'",
                                    "UPDATE claim_vectors SET vector=zeroblob(1536)",
                                    "UPDATE claim_vectors SET vector=zeroblob(3)"])
def test_automatic_repair(db, encoder, damage):
    verify(db, CLAIM, 0, local, mode="semantic")
    with db:
        db.execute(damage)
    for expected in (1, 0):
        stats = index.VectorStats()
        result = retrieval.rank(db, REPHRASE, 1, "semantic", stats=stats)
        assert result[0].score == 1
        assert stats.built == expected and stats.reused == 1 - expected


def test_backfill_and_filter(db, encoder):
    verify(db, CLAIM, 0, local, ttl=3)
    verify(db, OTHER, 1, local)
    assert not encoder.calls
    retrieval.rank(db, REPHRASE, 3, "semantic")
    assert encoder.calls == [[OTHER], [REPHRASE]]
    assert db.execute("SELECT count(*) FROM claim_vectors").fetchone() == (1,)


def test_rebuild_failure_preserves_previous_index(db, encoder):
    verify(db, CLAIM, 0, local, mode="semantic")
    verify(db, OTHER, 1, local, mode="semantic")
    assert encoder.calls == [[CLAIM], [OTHER]]
    records = retrieval.active_claims(db, 2)
    with db:
        db.execute("UPDATE claim_vectors SET model_key='previous'")
    db.execute("""CREATE TRIGGER reject_last BEFORE UPDATE ON claim_vectors
                  WHEN NEW.claim_id=1 BEGIN SELECT RAISE(ABORT, 'failed'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        index.matrix(db, records, encoder, index.VectorStats(), rebuild=True)
    assert db.execute("SELECT DISTINCT model_key FROM claim_vectors").fetchall() == [("previous",)]


def test_write_failure_rolls_back_vector(db, encoder):
    db.execute("""CREATE TRIGGER reject_link BEFORE INSERT ON memory_evidence
                  BEGIN SELECT RAISE(ABORT, 'failed'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        verify(db, CLAIM, 0, local, mode="semantic")
    assert db.execute("SELECT count(*) FROM claim_vectors").fetchone() == (0,)
    assert not memory.history(db)


def test_wrong_dimensions_are_rejected(db, encoder):
    encoder.encode = lambda *args, **kwargs: np.ones((1, 1))
    with pytest.raises(ValueError):
        verify(db, CLAIM, 0, local, mode="semantic")
    assert not memory.history(db)


def test_batch_boundary_and_row_order(db, encoder):
    # 人工构造 501 条记录，反转候选顺序，模拟检索顺序与主键顺序不同。
    records = [(i, f"{'Aster' if i % 2 else 'Beryl'} {i}") for i in range(1, 502)]
    with db:
        db.executemany("INSERT INTO claims(id,text) VALUES (?,?)", records)
    first = index.matrix(db, records, encoder, index.VectorStats())
    with db:
        db.execute("DELETE FROM claim_vectors WHERE claim_id=1")
    stats = index.VectorStats()
    second = index.matrix(db, records[::-1], encoder, stats)
    np.testing.assert_array_equal(second, first[::-1])
    assert stats.reused == 500 and stats.built == 1
    assert encoder.calls[-1] == ["Aster 1"]
