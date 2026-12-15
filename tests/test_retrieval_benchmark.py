"""验证评估协议，不用真实模型或个人记忆库。"""
import sqlite3
from contextlib import closing

import pytest

from src.agent import memory
from src.evaluation import retrieval_benchmark as bench


def test_metrics_use_full_rank_and_fixed_k():
    result = bench.metrics([5, 1, 2, 3, 4, 6], frozenset([1, 6]))
    assert result == dict(recall5=.5, precision5=.2, rr=.5, hit1=0, first_rank=2)
    assert bench.metrics(list(range(1, 7)), frozenset([6]))["rr"] == pytest.approx(1 / 6)
    assert bench.metrics([], frozenset([1]))["rr"] == 0


def test_same_queries_different_document_positions():
    prev = set()
    for size in (100, 1000, 10000):
        texts, queries = bench.synthetic(size)
        assert len(set(texts)) == size and prev < set(texts)
        assert len(queries) == 100
        assert [q.text for q in queries] == [q.text for q in bench.synthetic(100)[1]]
        for a, b in zip(queries[::2], queries[1::2]):
            assert a.relevant == b.relevant
            assert texts[next(iter(a.relevant)) - 1] == a.text and b.text not in texts
        prev = set(texts)


def test_titles_are_not_injected_and_only_val_is_read(monkeypatch):
    def snapshot(split):
        assert split == "val"
        return {"a": {"passages": [{"title": f"T{i}", "text": f"body{i}"} for i in range(60)]
                      + [{"title": "T0", "text": "body1"}]}}
    monkeypatch.setattr(bench.evidence, "load_evidence", snapshot)
    texts, queries = bench.wikipedia()
    assert len(texts) == 60 and texts[0] == "body0"
    assert next(q.relevant for q in queries if q.text == "T0") == {1, 2}


def test_keyword_and_exact_retrieve_database_ids():
    with closing(sqlite3.connect(":memory:")) as db:
        memory.setup(db)
        docs = [(8, "apple pie"), (77, "rain cloud")]
        db.executemany("INSERT INTO claims(id,text) VALUES (?,?)", docs)
        assert bench.lookup(db, docs, "rain cloud", "exact") == [77]
        assert bench.lookup(db, docs, "rain", "keyword") == [77]
        assert bench.lookup(db, docs, "other", "keyword") == []
        assert bench.lookup(db, docs, "rain", "exact") == []


def test_saved_results_are_complete():
    import csv
    with (bench.OUT / "queries.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1440
    for method in bench.retrieval.MODES:
        group = [r for r in rows if r["method"] == method]
        assert len(set((r["size"], r["qid"]) for r in group)) == 360
        assert all(float(r["latency_ms"]) >= 0 for r in group)
        assert all(float(r["rr"]) == (1 / int(r["first_rank"]) if int(r["first_rank"]) else 0)
                   for r in group)
