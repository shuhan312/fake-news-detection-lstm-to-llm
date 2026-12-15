"""只做候选排序和复用校验。向量检索只读取本机已有的模型。"""
import sqlite3
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .assessment import PATTERN, canonical

from . import forgetting, vector_index as index

MODES = ("exact", "keyword", "semantic", "hybrid")


@lru_cache(maxsize=1)
def load_encoder():
    """按需加载一次，默认精确匹配和关键词模式不依赖 PyTorch。"""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(index.MODEL, revision=index.REVISION, device="cpu", local_files_only=True)


@dataclass(frozen=True)
class Candidate:
    text: str
    score: float
    keyword: float
    semantic: float
    reason: str


def check_match(query: str, text: str) -> str:
    """候选文本再像，也要单独检查事实。未知句式（包括否定句）不放行。"""
    left, right = [PATTERN.fullmatch(canonical(s)) for s in (query, text)]
    if not left or not right:
        return "句式或极性无法确认"
    if left[2] != right[2]:
        return "年份不同"
    if left[1] != right[1]:
        return "城市不同"
    return "一致"


def active_claims(db: sqlite3.Connection, now: int) -> list[tuple[int, str]]:
    """重建索引和执行查询共用同一条时间过滤规则。"""
    return [(v.claim_id, v.text) for v in forgetting.latest(db, now) if now < v.expires]


def rank(db: sqlite3.Connection, query: str, now: int, mode: str,
         top_k: int = 3, *, stats: index.VectorStats | None = None) -> list[Candidate]:
    """小型语料精确扫描。先过滤时间，再计算与原始查询的相似度。"""
    if mode not in MODES[1:] or top_k < 1:
        raise ValueError("请选择 keyword、semantic 或 hybrid，并指定正整数 top_k")
    records = active_claims(db, now)
    if not records:
        return []
    scores, keyword, semantic = score_records(db, query, records, mode, stats)
    rows = [text for _, text in records]
    return [Candidate(rows[i], float(scores[i]), float(keyword[i]), float(semantic[i]),
                      check_match(query, rows[i]))
            for i in np.argsort(-scores, kind="stable")[:top_k]]


def score_records(db: sqlite3.Connection, query: str, records: list[tuple[int, str]],
                  mode: str, stats: index.VectorStats | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """线上检索和离线评估共用打分逻辑。调用方负责过滤无效版本。"""
    if mode not in MODES[1:] or not records:
        raise ValueError("需要非空候选列表及有效排序模式")
    rows = [text for _, text in records]
    texts = [query] + rows
    keyword = np.zeros(len(rows))
    semantic = np.zeros(len(rows))
    if mode in ("keyword", "hybrid"):
        # TF-IDF 衡量共享词的重要性。第 0 行为查询，其他行是历史陈述。
        matrix = TfidfVectorizer().fit_transform(texts)
        keyword = (matrix[1:] @ matrix[0].T).toarray().ravel()
    if mode in ("semantic", "hybrid"):
        # 每个句子转为单位向量。两个单位向量的点积就是余弦相似度。
        stats = stats or index.VectorStats()
        encoder = load_encoder()
        vectors = index.matrix(db, records, encoder, stats)
        stats.query = index.encode(encoder, [query])[0]
        semantic = vectors @ stats.query
    # 这些是教学用的初始权重，不是经过验证集优化的概率。
    scores = 0.4 * keyword + 0.6 * semantic if mode == "hybrid" else keyword + semantic
    return scores, keyword, semantic


def find(db: sqlite3.Connection, query: str, now: int, mode: str,
         top_k: int, threshold: float, *, stats: index.VectorStats | None = None) -> tuple[str | None, list[str]]:
    """记录每个候选被接受或拒绝的原因，便于从终端追踪一次决定。"""
    notes = []
    for candidate in rank(db, query, now, mode, top_k, stats=stats):
        reason = candidate.reason
        if reason == "一致" and candidate.score < threshold:
            reason = "低于阈值"
        notes.append(f"{mode} 候选 {candidate.text} 分数 {candidate.score:.3f} → {reason}")
        if reason == "一致":
            return candidate.text, notes
    return None, notes
