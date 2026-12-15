"""离线回归。用固定向量构造极端相似度，故意让错误候选得到满分。"""
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from src.agent import memory, retrieval
from src.agent.assessment import UNKNOWN, register
from src.agent.demo import CLAIM
from src.agent.orchestrator import verify
from src.agent.tools import Passage

PARAPHRASE = "The 2024 Demo Cup was held in Aster."


def local(_):
    return [Passage("Demo register A", register("Aster"), 0.9)]


@pytest.fixture
def db(monkeypatch):
    class SameVector:
        def encode(self, texts, **kwargs):
            return np.eye(1, 384).repeat(len(texts), axis=0)

    monkeypatch.setattr(retrieval, "load_encoder", SameVector)
    with closing(sqlite3.connect(":memory:")) as conn:
        memory.setup(conn)
        verify(conn, CLAIM, 10, local)
        yield conn


@pytest.mark.parametrize("mode", ["keyword", "semantic", "hybrid"])
def test_rephrase_reuses_evidence_without_refresh(db, mode):
    result = verify(db, PARAPHRASE, 11, local, mode=mode, max_searches=0)
    assert result.verdict == "Supported" and result.searches == 0
    assert f"matched={mode}" in result.trace
    assert db.execute("SELECT count(*) FROM memory_versions").fetchone() == (1,)


@pytest.mark.parametrize("query", ["Aster hosted the 2025 Demo Cup.", "Beryl hosted the 2024 Demo Cup.",
                                    "Aster did not host the 2024 Demo Cup."])
def test_even_identical_vectors_do_not_override_validation(db, query):
    result = verify(db, query, 11, local, mode="semantic", max_searches=0)
    assert result.verdict == UNKNOWN and "reused" not in result.trace


def test_threshold_exact_and_time(db):
    assert verify(db, PARAPHRASE, 11, local, max_searches=0).verdict == UNKNOWN
    assert verify(db, PARAPHRASE, 11, local, max_searches=0,
                  mode="keyword", threshold=1).verdict == UNKNOWN
    assert retrieval.rank(db, PARAPHRASE, 9, "keyword") == []
    assert retrieval.rank(db, PARAPHRASE, 70, "keyword") == []


def test_newer_alias_supersedes_older_even_after_expiry(db):
    verify(db, PARAPHRASE, 12, lambda _: [Passage("Demo register B", register("Beryl"), 1)], ttl=2)
    assert verify(db, CLAIM, 13, local, mode="keyword", max_searches=0).verdict == "Refuted"
    assert verify(db, CLAIM, 14, local, mode="keyword", max_searches=0).verdict == UNKNOWN
    assert memory.lookup(db, CLAIM, 11)[0] == "hit"


def test_top_k_controls_fallback(db):
    verify(db, "Beryl hosted the 2024 Demo Cup.", 11, local)
    # 模拟向量故意全部相同，先看到更新的 Beryl，必须继续检查第二个候选。
    assert retrieval.find(db, PARAPHRASE, 12, "semantic", 1, 0.3)[0] is None
    assert retrieval.find(db, PARAPHRASE, 12, "semantic", 2, 0.3)[0] == CLAIM
