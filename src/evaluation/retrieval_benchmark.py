"""Day 6A：在固定候选集上比较四种检索方式。运行 python -m src.evaluation.retrieval_benchmark。"""
import csv
import hashlib
import json
import platform
import random
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from src import evidence
from src.agent import memory, retrieval, vector_index as index

OUT = Path(__file__).resolve().parents[2] / "results/retrieval"
SEED = 42
K = 5


@dataclass(frozen=True)
class Query:
    text: str
    relevant: frozenset[int]  # 使用从 1 开始的 SQLite 主键，不能把数组下标当作 ID
    group: str


def synthetic(size: int) -> tuple[list[str], list[Query]]:
    """虚构 100 个城市 × 100 届赛事。小库嵌套在大库内，测试问题固定。"""
    if size not in (100, 1000, 10000):
        raise ValueError("规模只能为 100、1000 或 10000")
    cities = ["City" + chr(97 + i // 26) + chr(97 + i % 26) for i in range(100)]
    # 每个城市和年份的组合均作为待查陈述，语料不代表真实比赛或裁决。
    pairs = [(city, y) for city in cities for y in range(1950, 2050)]
    random.Random(SEED).shuffle(pairs)
    texts = [f"{c} hosted the {y} Demo Cup." for c, y in pairs[:size]]
    # 打乱库内顺序，使目标不会总在前 50 行，避免相同分数下的顺序偏差。
    random.Random(SEED + size).shuffle(texts)
    ids = {text: i for i, text in enumerate(texts, 1)}
    queries = []
    for city, year in pairs[:50]:
        original = f"{city} hosted the {year} Demo Cup."
        target = frozenset([ids[original]])
        queries.append(Query(original, target, "exact_copy"))
        queries.append(Query(f"The {year} Demo Cup was held in {city}.", target, "paraphrase"))
    return texts, queries


def wikipedia() -> tuple[list[str], list[Query]]:
    """真实验证集快照，按正文去重。用标题找同页段落，不读取 LIAR 标签或测试集。"""
    by_title = defaultdict(set)
    ids = {}
    for record in evidence.load_evidence("val").values():
        for p in record["passages"]:
            doc_id = ids.setdefault(p["text"], len(ids) + 1)
            by_title[p["title"]].add(doc_id)
    # 仅选 1～5 个目标的标题，使 Recall@5 的理论上限一致。正文不拼接标题。
    choices = sorted(t for t in by_title if 1 <= len(by_title[t]) <= K and t not in ids)
    titles = random.Random(SEED).sample(choices, 60)
    return list(ids), [Query(t, frozenset(by_title[t]), "wiki_title") for t in titles]


def metrics(ranking: list[int], relevant: frozenset[int]) -> dict:
    """未返回相关项时倒数排名为 0。MRR 使用完整排名，Recall 和 Precision 只看前五。"""
    found = len(set(ranking[:K]) & relevant)
    first = next((i for i, key in enumerate(ranking, 1) if key in relevant), 0)
    return dict(recall5=found / len(relevant), precision5=found / K,
                rr=1 / first if first else 0, hit1=int(first == 1), first_rank=first)


def lookup(db, records, query, mode):
    """比较原始检索器。各方法独立运行，不走精确命中捷径或事后实体过滤。"""
    if mode == "exact":
        return [r[0] for r in db.execute("SELECT id FROM claims WHERE text=?", (query,))]
    scores, _, _ = retrieval.score_records(db, query, records, mode)
    # 打平按主键稳定排序。零相似度不作为关键词命中。
    return [records[i][0] for i in np.argsort(-scores, kind="stable") if scores[i] > 0]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_case(texts, queries, output):
    """仅存候选文本和向量，绝不把实验样本或答案写入用户记忆。"""
    records = list(enumerate(texts, 1))
    with closing(sqlite3.connect(":memory:")) as db:
        memory.setup(db)
        with db:
            db.executemany("INSERT INTO claims(id,text) VALUES (?,?)", records)
        start = perf_counter()
        index.matrix(db, records, retrieval.load_encoder(), index.VectorStats())
        build = perf_counter() - start
        vector_bytes = db.execute("SELECT sum(length(vector)) FROM claim_vectors").fetchone()[0]
        # 各方法使用同一随机顺序，预热不计入延迟。每条查询只测一次。
        ordered = list(enumerate(queries))
        random.Random(SEED).shuffle(ordered)
        for mode in retrieval.MODES:
            print(len(records), mode, flush=True)
            lookup(db, records, queries[0].text, mode)
            for qid, q in ordered:
                start = perf_counter()
                ranked = lookup(db, records, q.text, mode)
                elapsed = (perf_counter() - start) * 1000
                output.append(dict(size=len(records), group=q.group, method=mode, qid=qid,
                                   **metrics(ranked, q.relevant), latency_ms=elapsed,
                                   vector_bytes=vector_bytes if mode in ("semantic", "hybrid") else 0,
                                   vector_build_s=build if mode in ("semantic", "hybrid") else 0))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["size"], row["group"], row["method"]].append(row)
    summary = []
    for (size, group, method), sample in groups.items():
        latency = [r["latency_ms"] for r in sample]
        means = {k: float(np.mean([r[k] for r in sample])) for k in ("hit1","precision5","recall5","rr")}
        summary.append(dict(size=size, group=group, method=method, n=len(sample),
                            hit1=means["hit1"], precision5=means["precision5"], recall5=means["recall5"],
                            mrr=means["rr"], median_ms=np.median(latency), p95_ms=np.percentile(latency, 95),
                            vector_bytes=sample[0]["vector_bytes"], vector_build_s=sample[0]["vector_build_s"]))
    return summary


def paired_intervals(rows):
    """按相同标题配对重采样，估算混合检索相对两条基线的 Recall@5 差异。"""
    scores = defaultdict(dict)
    for r in rows:
        if r["group"] == "wiki_title":
            scores[r["qid"]][r["method"]] = float(r["recall5"])
    rng = np.random.default_rng(SEED)
    picks = rng.integers(len(scores), size=(10000, len(scores)))
    for baseline in ("keyword", "semantic"):
        diff = np.array([s["hybrid"] - s[baseline] for s in scores.values()])
        lo, hi = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
        yield dict(baseline=baseline, mean_delta=diff.mean(), lower=lo, upper=hi,
                   wins=sum(diff > 0), ties=sum(diff == 0), losses=sum(diff < 0))


def main():
    import torch
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    retrieval.load_encoder()
    rows = []
    for size in (100, 1000, 10000):
        run_case(*synthetic(size), rows)
    run_case(*wikipedia(), rows)
    write_csv(OUT / "queries.csv", rows)
    write_csv(OUT / "summary.csv", summarize(rows))
    write_csv(OUT / "paired.csv", list(paired_intervals(rows)))
    snapshot = evidence._evidence_path("val")
    config = dict(seed=SEED, k=K, model=index.MODEL_KEY, platform=platform.platform(),
                  python=platform.python_version(), torch_threads=torch.get_num_threads(),
                  sqlite=sqlite3.sqlite_version, packages={p: version(p) for p in
                  ("torch", "numpy", "scikit-learn", "sentence-transformers")},
                  validation_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
