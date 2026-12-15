"""Day 6B：在相同的模拟时间和证据流上回放各策略，无网络、无个人数据库写入。"""
import csv
import json
import platform
import random
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from src.agent import forgetting, memory, retrieval
from src.agent.assessment import UNKNOWN, assess, register
from src.agent.conflict import Correction, resolve
from src.agent.orchestrator import verify
from src.agent.tools import Passage

OUT = Path(__file__).resolve().parents[2] / "results/memory"
SEEDS = (42, 43, 44)
WORKLOADS = ("uniform", "zipf", "locality", "shift", "changes")
STEPS, FACTS, TTL = 240, 48, 48
CAPACITIES = (4, 12, 24)
BASELINES = ("fixed", "no_memory", "basic", "ttl")


@dataclass(frozen=True)
class Event:
    """答案仅供评分器使用。Agent 能看到的只有陈述及工具当时返回的资料。"""
    key: int
    claim: str
    items: tuple[Passage, ...]
    notice: Correction | None
    expected: str
    phase: str


def event(key: int, now: int, changing: bool) -> Event:
    """每个年份一个固定问题。在变化组中按模拟时间切换可见的登记册版本。"""
    year = 1950 + key
    claim = f"Aster hosted the {year} Demo Cup."
    original = "Aster" if key % 2 == 0 else "Beryl"
    other = "Beryl" if original == "Aster" else "Aster"
    # 80～159：一半记录更正。160 以后：一部分更正有争议，另一部分有正式公告。
    phase = "stable"
    if changing and now >= 80 and key % 4 < 2:
        phase = "updated"
        if now >= 160:
            phase = "disputed" if key % 4 == 0 else "corrected"
    current = original if phase == "stable" else other
    expected = UNKNOWN if phase == "disputed" else ("Supported" if current == "Aster" else "Refuted")
    a = Passage("Demo register A", register(current, year), 0.8)
    items = [a]
    notice = None
    if phase in ("disputed", "corrected"):
        b = Passage("Demo register B", register(original, year), 0.8)
        items.append(b)
        if phase == "corrected":
            notice = Correction(b.title, b.text, a.text, 160)
    elif key % 3 == 0:
        items.append(Passage("Demo register B", a.text, 0.8))
    return Event(key, claim, tuple(items), notice, expected, phase)


def workload(name: str, seed: int) -> list[Event]:
    """先生成完整序列，再逐项暴露。所有组从空库开始，变化组与 Zipf 使用相同访问顺序。"""
    if name not in WORKLOADS:
        raise ValueError(name)
    rng = random.Random(seed)
    keys = list(range(FACTS))
    rng.shuffle(keys)
    weights = [(rank + 1) ** -1.15 for rank in range(FACTS)]
    events = []
    for t in range(STEPS):
        if name in ("zipf", "changes"):
            key = rng.choices(keys, weights=weights)[0]
        elif name == "locality" and events and rng.random() < .8:
            key = rng.choice(events[-6:]).key
        elif name == "shift" and rng.random() < .9:
            start = 8 * (t // 80)
            key = rng.choice(keys[start:start + 8])
        else:
            key = rng.choice(keys)
        events.append(event(key, t, name == "changes"))
    return events


def fixed(db, claim, now, search, recheck):
    """固定流程每次都查登记册和公告，使用与 Agent 相同的评估器和日志表。"""
    items, notice = search(claim), recheck(claim)
    evidence = items
    if notice is not None:
        evidence, status = resolve(claim, items, notice, now)
        if status != "correction_verified":
            notice = None
    verdict, _ = assess(claim, evidence)
    memory.record(db, claim, now, TTL, verdict, items, ["fixed"], ["search", "recheck", "assess"],
                  2, correction=notice)
    return verdict, False


def replay(db, events, policy, capacity=0):
    """用真实 Agent 和 SQLite 回放。工具调用计数来自回调，不从最终结果倒推。"""
    managed = policy in forgetting.POLICIES
    if not managed and policy not in BASELINES:
        raise ValueError(policy)
    ttl = len(events) + 1 if policy == "basic" else TTL
    rows = []
    for now, e in enumerate(events):
        calls = 0

        def search(_):
            nonlocal calls
            calls += 1
            return list(e.items)

        def recheck(_):
            nonlocal calls
            calls += 1
            return e.notice

        start = perf_counter()
        if policy == "fixed":
            verdict, hit = fixed(db, e.claim, now, search, recheck)
        else:
            result = verify(db, e.claim, now, search, ttl=ttl, recheck=recheck,
                            use_memory=policy != "no_memory")
            verdict, hit = result.verdict, "reused" in result.trace
            assert calls == result.searches
        # 将归档维护成本计入本地延迟。评估器不读取下一步的请求或证据。
        if managed:
            forgetting.maintain(db, now, policy, capacity)
        ms = (perf_counter() - start) * 1000
        rows.append(dict(step=now, key=e.key, phase=e.phase, expected=e.expected,
                         verdict=verdict, hit=int(hit), wrong=int(verdict != e.expected),
                         calls=calls, ms=round(ms, 6)))
    return rows


def storage(db, now):
    # 活跃集合与包含日志、归档、索引的 SQLite 已分配页分别统计。
    active = len(retrieval.active_claims(db, now))
    size = db.execute("PRAGMA page_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0]
    return active, size


def summarize(rows, runs):
    groups = defaultdict(list)
    for r in rows:
        groups[r["workload"], r["policy"], r["capacity"]].append(r)
    for (name, policy, cap), sample in groups.items():
        relevant = [r for r in runs if (r["workload"], r["policy"], r["capacity"]) == (name,policy,cap)]
        n = len(sample)
        hits = sum(r["hit"] for r in sample)
        bad = sum(r["hit"] * r["wrong"] for r in sample)
        changed = [r for r in sample if r["phase"] != "stable"]
        stale = sum(r["hit"] * r["wrong"] for r in changed)
        latency = [r["ms"] for r in sample]
        yield dict(workload=name, policy=policy, capacity=cap, tasks=n, hits=hits, hit_rate=hits/n,
                   wrong_hits=bad, incorrect_reuse=bad/hits if hits else None,
                   changed_tasks=len(changed), stale_errors=stale,
                   stale_error_rate=stale/len(changed) if changed else None,
                   accuracy=1-sum(r["wrong"] for r in sample)/n,
                   calls=sum(r["calls"] for r in sample), mean_ms=np.mean(latency),
                   p95_ms=np.percentile(latency, 95), active_mean=np.mean([r["active"] for r in relevant]),
                   sqlite_bytes_mean=np.mean([r["sqlite_bytes"] for r in relevant]))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, runs = [], []
    configs = [(p, 0) for p in BASELINES] + [(p, c) for p in forgetting.POLICIES for c in CAPACITIES]
    for name in WORKLOADS:
        for seed in SEEDS:
            events = workload(name, seed)
            order = configs.copy()
            random.Random(seed).shuffle(order)
            for policy, cap in order:
                with closing(sqlite3.connect(":memory:")) as db:
                    memory.setup(db)
                    sample = replay(db, events, policy, cap)
                    active, size = storage(db, len(events)-1)
                meta = dict(workload=name, seed=seed, policy=policy, capacity=cap)
                rows.extend({**meta, **r} for r in sample)
                runs.append(dict(**meta, active=active, sqlite_bytes=size))
            print(name, seed, flush=True)
    write("tasks.csv", rows)
    write("runs.csv", runs)
    write("summary.csv", list(summarize(rows, runs)))
    config = dict(seeds=SEEDS, workloads=WORKLOADS, steps=STEPS, facts=FACTS, ttl=TTL,
                  capacities=CAPACITIES, python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                  platform=platform.platform(), numpy=np.__version__, retrieval="exact", synthetic=True)
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
