"""SQLite 保存向量，NumPy 做精确检索。向量可从原文重建，不能当作事实证据。"""
import hashlib
import sqlite3
from dataclasses import dataclass

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# 换权重、归一化方式或存储格式后，旧记录应自动失效。
MODEL_KEY = f"{MODEL}@{REVISION}:unit-f32le-v1"
DIM = 384


@dataclass
class VectorStats:
    """只在一次核查内暂存查询向量，避免搜索后保存新记忆时再编码一次。"""
    query: np.ndarray | None = None
    reused: int = 0
    built: int = 0


def encode(encoder, texts: list[str]) -> np.ndarray:
    """统一转成小端 FP32，避免不同平台读取同一段字节时出现歧义。"""
    values = encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    vectors = np.asarray(values, dtype="<f4")
    if vectors.shape != (len(texts), DIM) or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("编码器返回的维度或单位长度不正确")
    return vectors


def digest(text: str, blob: bytes) -> str:
    """原文被修改或向量内容损坏时，摘要都会变化。"""
    return hashlib.sha256(text.encode("utf-8") + blob).hexdigest()


def save(db: sqlite3.Connection, cid: int, text: str, vector: np.ndarray) -> None:
    """由调用方管理事务。主键冲突时只更新此条陈述对应的向量。"""
    blob = vector.astype("<f4", copy=False).tobytes()
    db.execute("""
        INSERT INTO claim_vectors(claim_id, model_key, digest, vector) VALUES (?,?,?,?)
        ON CONFLICT(claim_id) DO UPDATE SET model_key=excluded.model_key,
            digest=excluded.digest, vector=excluded.vector
    """, (cid, MODEL_KEY, digest(text, blob), blob))


def matrix(db: sqlite3.Connection, records: list[tuple[int, str]], encoder,
           stats: VectorStats, *, rebuild: bool = False) -> np.ndarray:
    """只处理调用方已经筛过有效期的记录，矩阵行序始终对齐候选顺序。"""
    result = np.empty((len(records), DIM), dtype="<f4")
    missing = []
    # 按 ID 批量读，避免每条记忆都查询一次。SQL 返回顺序可能与候选顺序不同。
    for start in range(0, len(records), 500):
        batch = records[start:start + 500]
        cached = {}
        if not rebuild:
            ids = [cid for cid, _ in batch]
            marks = ",".join("?" for _ in ids)
            rows = db.execute(f"""
                SELECT claim_id, digest, vector FROM claim_vectors
                WHERE model_key=? AND claim_id IN ({marks})
            """, (MODEL_KEY, *ids))
            cached = {cid: (checksum, blob) for cid, checksum, blob in rows}
        for i, (cid, text) in enumerate(batch, start):
            checksum, blob = cached.get(cid, (None, None))
            if isinstance(blob, bytes) and len(blob) == DIM * 4 and checksum == digest(text, blob):
                result[i] = np.frombuffer(blob, dtype="<f4")
                stats.reused += 1
            else:
                missing.append(i)

    if missing:
        # 先算完再写库，避免模型运行期间长时间占用 SQLite 的写锁。
        result[missing] = encode(encoder, [records[i][1] for i in missing])
        # SAVEPOINT 可嵌套，不会意外提交调用方尚未完成的事务。
        db.execute("SAVEPOINT repair_vectors")
        try:
            for i in missing:
                cid, text = records[i]
                save(db, cid, text, result[i])
        except Exception:
            db.execute("ROLLBACK TO repair_vectors")
            raise
        finally:
            db.execute("RELEASE repair_vectors")
        stats.built += len(missing)
    return result
