"""用小矩阵验证量化和评估逻辑，无需加载 MiniLM。"""
import numpy as np
import pytest

from src.edge.quantization import FORMATS, pack
from src.evaluation.quantization_benchmark import benchmark, summarize
from src.evaluation.retrieval_benchmark import Query


@pytest.mark.parametrize("mode, width", zip(FORMATS, (1536, 768, 388)))
def test_storage_includes_scale(mode, width):
    assert pack(np.ones((3, 384)), mode).nbytes == 3 * width


def test_int8_rounding_per_row():
    x = np.array([[0.254, -0.100, 0.0012], [0.002, -0.001, -0.005]], dtype=np.float32)
    index = pack(x, "INT8")
    assert index.values.dtype == np.int8
    assert index.values[0].tolist() == [127, -50, 1]
    assert index.values[1, 2] == -127
    # 每个分量的舍入误差最多约半个量化步长。
    assert np.all(abs(index.decode(0, 2) - x) <= index.scales / 2 + 1e-8)


@pytest.mark.parametrize("mode", FORMATS)
def test_cosine_ties_and_partial_block(mode):
    index = pack([[1, 1], [0.1, 0], [1, 0], [0, 1], [-1, 0]], mode)
    assert index.rank([1, 0], 2) == [2, 3, 1, 4, 5]
    assert index.rank([1, 0]) == [2, 3, 1, 4, 5]


@pytest.mark.parametrize("bad", [[], [[0, 0]], [[1, np.nan]], [[np.inf, 1]]])
def test_invalid_vectors(bad):
    with pytest.raises(ValueError):
        pack(bad, "INT8")


def test_rank_change_can_preserve_recall():
    # 第二个向量更接近查询，但 INT8 舍入后两者相同，平分时第一个排在前面。
    x = [[1, 0.003], [1, 0], [0, 1], [0, -1], [-1, 0]]
    rows = benchmark(x, [Query("q", frozenset([2]), "toy")], [[1, 0]])
    stats = {s["mode"]: s for s in summarize(rows)}
    assert stats["FP32"]["hit1"] == 1
    assert stats["INT8"]["same_top1"] == 0
    assert stats["INT8"]["mrr"] == 0.5
    assert stats["INT8"]["recall5"] == 1
