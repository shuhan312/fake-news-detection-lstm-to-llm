"""运行 python -m src.agent.conflict_demo。每组从独立空库开始，完全离线。"""
import sqlite3
from contextlib import closing

from . import memory
from .assessment import register
from .conflict import Correction
from .demo import CLAIM
from .orchestrator import verify
from .tools import Passage

A = Passage("Demo register A", register("Aster"), 0.7)
B = Passage("Demo register B", register("Beryl"), 0.9)
MIRROR = Passage("Demo mirror A", A.text, 0.95)
FIX = Correction(B.title, B.text, A.text, published_at=10)


def main() -> None:
    # 假设当前是第 20 秒。最后一个场景的公告在第 21 秒才对外公布。
    cases = [
        ("不同年份", [A, Passage(B.title, register("Beryl", 2025), 0.9)], None),
        ("转载不能破局", [A, MIRROR, B], None),
        ("B 更正为 Aster", [A, B], FIX),
        ("A 更正为 Beryl", [A, B], Correction(A.title, A.text, B.text, 10)),
        ("未来公告", [A, B], Correction(B.title, B.text, A.text, 21)),
    ]
    for label, items, notice in cases:
        with closing(sqlite3.connect(":memory:")) as db:
            memory.setup(db)
            result = verify(db, CLAIM, 20, lambda _: items, recheck=lambda _: notice)
            print(f"\n{label} | {result.verdict} | 工具检索 {result.searches} 次")
            print(" → ".join(result.trace))
            # 第二次禁止搜索，检查结果能否真正从数据库复用。
            repeat = verify(db, CLAIM, 21, lambda _: [], max_searches=0)
            print("禁止搜索后再次核查：", repeat.verdict)


if __name__ == "__main__":
    main()
