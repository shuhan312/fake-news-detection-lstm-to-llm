"""Day 6C-1 在 Day 6A 的固定样本上比较向量存储精度。"""
import hashlib
import json
import platform
import random
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from src import evidence
from src.agent import retrieval, vector_index
from src.edge.quantization import FORMATS, pack
from .retrieval_benchmark import K, SEED, metrics, synthetic, wikipedia, write_csv

OUT = Path(__file__).resolve().parents[2] / "results/quantization"
REPEATS = 3
BLOCK = 1024


def benchmark(vectors, queries, query_vectors):
    """相同的文档和查询只编码一次，避免把模型波动算进量化误差。"""
    indexes = {mode: pack(vectors, mode) for mode in FORMATS}
    for index in indexes.values():
        index.rank(query_vectors[0], BLOCK)
    rng = random.Random(SEED)
    rows = []
    order = list(range(len(queries)))
    rng.shuffle(order)
    for qid in order:
        query = queries[qid]
        times = defaultdict(list)
        rankings = {}
        for _ in range(REPEATS):
            # 每轮打乱三种格式的顺序，计时只覆盖解码、打分和排序。
            for mode in rng.sample(FORMATS, len(FORMATS)):
                start = perf_counter()
                ranked = indexes[mode].rank(query_vectors[qid], BLOCK)
                elapsed = (perf_counter() - start) * 1000
                times[mode].append(elapsed)
                rankings[mode] = ranked
        baseline = rankings["FP32"][:K]
        for mode, index in indexes.items():
            ranked = rankings[mode]
            # 召回率相同，排在前面的具体文档仍可能发生变化。
            rows.append(dict(size=len(vectors), group=query.group, qid=qid, mode=mode,
                             vector_bytes=index.nbytes, **metrics(ranked, query.relevant),
                             same_top1=int(ranked[0] == baseline[0]),
                             overlap5=len(set(baseline) & set(ranked[:K])) / K,
                             top5=" ".join(map(str, ranked[:K])),
                             **{f"ms_{i}": t for i, t in enumerate(times[mode], 1)}))
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["size"], row["group"], row["mode"]].append(row)
    for (size, group, mode), sample in groups.items():
        # 质量按问题平均，延迟按所有实测请求计算分位数。
        times = [r[f"ms_{i}"] for r in sample for i in range(1, REPEATS + 1)]
        means = {k: np.mean([r[k] for r in sample])
                 for k in ("hit1", "recall5", "rr", "same_top1", "overlap5")}
        yield dict(size=size, group=group, mode=mode, n=len(sample),
                   vector_bytes=sample[0]["vector_bytes"], mrr=means.pop("rr"), **means,
                   median_ms=np.median(times), p95_ms=np.percentile(times, 95))


def main():
    import torch
    torch.set_num_threads(4)
    encoder = retrieval.load_encoder()
    rows = []
    for texts, queries in (synthetic(10000), wikipedia()):
        print(f"Encoding {len(texts)} documents and {len(queries)} queries", flush=True)
        vectors = vector_index.encode(encoder, texts)
        query_vectors = vector_index.encode(encoder, [q.text for q in queries])
        rows.extend(benchmark(vectors, queries, query_vectors))
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "queries.csv", rows)
    write_csv(OUT / "summary.csv", list(summarize(rows)))
    snapshot = evidence._evidence_path("val")
    config = dict(seed=SEED, k=K, repeats=REPEATS, block=BLOCK, encoder=vector_index.MODEL_KEY,
                  platform=platform.platform(), python=platform.python_version(),
                  torch_threads=torch.get_num_threads(), packages={p: version(p) for p in
                  ("torch", "numpy", "sentence-transformers")},
                  validation_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
