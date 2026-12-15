"""同一组合成访问记录，四种策略。每组独立使用内存数据库，不会修改个人记录。"""
import sqlite3
from contextlib import closing

from . import forgetting, memory
from .assessment import register
from .orchestrator import verify
from .tools import Passage


def claim(year: int) -> str:
    return f"Aster hosted the {year} Demo Cup."


def register_search(text: str) -> list[Passage]:
    """构造不同数量的登记册。2023 和 2024 各有两份一致记录。"""
    year = int(text.split()[3])
    titles = "AB" if year in (2023, 2024) else "A"
    return [Passage(f"Demo register {title}", register("Aster", year), 0.8) for title in titles]


def seed(db: sqlite3.Connection) -> None:
    """准备五条记忆。2020 已过期，2021 复用最多，2022 最近用过。"""
    for year in range(2020, 2025):
        verify(db, claim(year), year - 2020, register_search, ttl=10 if year == 2020 else 100)
    for now, year in [(5, 2021), (6, 2021), (7, 2021), (8, 2021),
                      (14, 2024), (15, 2024), (19, 2022)]:
        verify(db, claim(year), now, register_search)


def main() -> None:
    # 维护之后固定活跃集合，只测试命中，不允许从外部补回淘汰的数据。
    queries = [2021, 2022, 2021, 2023, 2024, 2022, 2021, 2024]
    print("合成实验 | 5 条记忆，1 条过期，活跃容量 2 条")
    print("后续查询年份：", queries)
    for policy in forgetting.POLICIES:
        with closing(sqlite3.connect(":memory:")) as db:
            memory.setup(db)
            seed(db)
            rows = forgetting.maintain(db, 20, policy, capacity=2)
            kept = [u.version.text.split()[3] for u, why in rows if why == "keep"]
            hits = sum(memory.lookup(db, claim(year), now)[0] == "hit"
                       for now, year in enumerate(queries, 21))
            print(f"{policy:8} 保留 {', '.join(kept)} | 命中 {hits}/{len(queries)} ({hits/len(queries):.1%})")


if __name__ == "__main__":
    main()
