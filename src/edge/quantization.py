"""仅压缩候选向量。查询和余弦相似度计算保持 FP32。"""
from dataclasses import dataclass

import numpy as np

FORMATS = ("FP32", "FP16", "INT8")


@dataclass(frozen=True)
class PackedIndex:
    values: np.ndarray
    scales: np.ndarray | None = None

    @property
    def nbytes(self) -> int:
        # 384 维 INT8 每行还要存一个 4 字节的比例尺，共 388 字节。
        return self.values.nbytes + (0 if self.scales is None else self.scales.nbytes)

    def decode(self, start: int, stop: int) -> np.ndarray:
        """只还原当前块，避免一次搜索就把整个压缩库展开。"""
        block = self.values[start:stop].astype(np.float32, copy=False)
        if self.scales is not None:
            block *= self.scales[start:stop]
        return block

    def rank(self, query: np.ndarray, block_size: int = 1024) -> list[int]:
        """按余弦相似度排序，平分时保留原顺序。返回从 1 开始的文档 ID。"""
        q = np.asarray(query, dtype=np.float32)
        if q.shape != (self.values.shape[1],) or not np.isfinite(q).all():
            raise ValueError("查询维度不匹配或含非有限数")
        length = np.linalg.norm(q)
        if not length or block_size <= 0:
            raise ValueError("查询不能是零向量，分块大小必须为正")
        q = q / length
        scores = np.empty(len(self.values), dtype=np.float32)
        for start in range(0, len(scores), block_size):
            stop = start + block_size
            block = self.decode(start, stop)
            # 舍入会改变向量长度，直接点积可能让较长的向量占便宜。
            norms = np.sqrt(np.einsum("ij,ij->i", block, block))
            scores[start:stop] = np.einsum("ij,j->i", block, q) / norms
        return (np.argsort(-scores, kind="stable") + 1).tolist()


def pack(vectors: np.ndarray, mode: str) -> PackedIndex:
    """输入为 MiniLM 生成的非零向量，每行对应一条记忆。"""
    x = np.asarray(vectors, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("需要非空、有限的二维向量矩阵")
    peaks = np.max(np.abs(x), axis=1, keepdims=True)
    if np.any(peaks == 0):
        raise ValueError("零向量没有余弦方向")
    if mode == "FP32":
        return PackedIndex(x)
    if mode == "FP16":
        half = x.astype(np.float16)
        if not np.isfinite(half).all() or not half.any(axis=1).all():
            raise ValueError("向量超出 FP16 可表示范围")
        return PackedIndex(half)
    if mode == "INT8":
        # 每行用自己的最大绝对值定比例。保留列维度，让 NumPy 按行广播。
        # 例如 [0.254, -0.100] 的步长是 0.002，存为 [127, -50]。
        scales = peaks / 127
        if np.any(scales == 0):
            raise ValueError("量化步长过小")
        codes = np.rint(x / scales).clip(-127, 127).astype(np.int8)
        return PackedIndex(codes, scales)
    raise ValueError(f"未知存储格式 {mode}")
