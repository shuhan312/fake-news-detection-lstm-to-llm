"""Day 6B 的公平性和记忆边界测试。"""
import sqlite3
from contextlib import closing
import csv

import pytest

from src.agent import memory
from src.evaluation import memory_benchmark as b


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        memory.setup(conn)
        yield conn


def test_only_evidence_changes():
    original = b.workload("zipf", 42)
    changed = b.workload("changes", 42)
    assert original[:80] == changed[:80]
    assert [r.claim for r in original] == [r.claim for r in changed]
    assert all(not r.notice or r.notice.published_at <= t for t, r in enumerate(changed))


@pytest.mark.parametrize("policy", ["fixed", "no_memory"])
def test_log_only_baselines(db, policy):
    rows = b.replay(db, b.workload("changes", 42), policy)
    assert not any(r["wrong"] or r["hit"] for r in rows)
    assert not db.execute("SELECT * FROM memory_versions").fetchall()
    assert db.execute("SELECT count(*) FROM verification_runs").fetchone()[0] == b.STEPS
    for row in rows:
        conflict = row["phase"] in ("corrected", "disputed")
        assert row["calls"] == (2 if policy == "fixed" or conflict else 1)


@pytest.mark.parametrize("policy,wrong", [("basic", 1), ("ttl", 0)])
def test_exact_ttl_boundary(db, policy, wrong):
    events = [b.event(0, 0, True)] + [b.event(2, 1, True)] * (b.TTL - 1)
    events.append(b.event(0, 80, True))
    rows = b.replay(db, events, policy)
    assert rows[-1]["wrong"] == wrong
    assert rows[-1]["hit"] == wrong


@pytest.mark.parametrize("policy", b.forgetting.POLICIES)
def test_capacity(db, policy):
    rows = b.replay(db, b.workload("uniform", 42)[:20], policy, 4)
    assert b.storage(db, len(rows)-1)[0] <= 4
    assert rows[0]["hit"] == 0


def test_report_counts_and_denominators():
    with (b.OUT / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 80
    assert sum(int(s["tasks"]) for s in summary) == 57600
    for r in summary:
        assert float(r["hit_rate"]) == int(r["hits"]) / int(r["tasks"])
        if int(r["hits"]):
            assert float(r["incorrect_reuse"]) == int(r["wrong_hits"]) / int(r["hits"])
        else:
            assert r["incorrect_reuse"] == ""
        if r["workload"] != "changes":
            assert int(r["wrong_hits"]) == 0
