"""命令行入口。所有案例使用虚构登记册，仅 claude 模式向 Anthropic 发送待检索陈述。"""
import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from . import memory
from .assessment import NOTE, UNKNOWN, register
from .orchestrator import verify
from .planner import ToolRouter
from .tools import Passage, search

CLAIM = "Aster hosted the 2024 Demo Cup."


def timeout(_: str) -> list[Passage]:
    """故障注入，模拟超时，不发出网络请求。"""
    raise TimeoutError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("claims", nargs="*", help="每个带引号的参数是一条独立陈述")
    parser.add_argument("--explain", action="store_true", help="打印每步决策原因")
    parser.add_argument("--max-searches", type=int, default=2, help="每条陈述的检索预算")
    parser.add_argument("--planner", choices=["rules", "mock", "claude"], default="rules",
                        help="规则 / 离线模拟工具调用 / 真实 Claude API（可产生费用）")
    parser.add_argument("--max-api-calls", type=int, default=1, help="整次运行的 Claude 请求上限")
    args = parser.parse_args()
    if args.max_api_calls < 0:
        parser.error("API 调用预算不能为负")
    if args.planner == "claude":
        if not args.claims:
            parser.error("请显式输入要发送的陈述，避免自动对五个场景计费")
        if not os.getenv("ANTHROPIC_API_KEY"):
            parser.error("未设置 ANTHROPIC_API_KEY，可用 --planner mock 离线演示")
    router = ToolRouter(args.planner, args.max_api_calls)
    if args.planner == "mock":
        print("离线模拟工具调用 · 不访问 Claude")
    if args.max_searches < 0 or any(not c.strip() for c in args.claims):
        parser.error("检索预算不能为负，陈述不能为空")

    pages = {"Demo register A": register("Aster")}

    def offline(claim: str) -> list[Passage]:
        return search(claim, pages=pages)

    # 每次演示使用独立数据库，避免上一次演示影响首次检索。
    with TemporaryDirectory() as folder:
        path = Path(folder) / "demo.sqlite"
        scenarios = [("首次", 0), ("重复", 1), ("过期后更正", 60), ("冲突", 120), ("超时", 121)]
        # 自定义输入只使用初始登记册。每条任务共享数据库，但短期状态互相独立。
        tasks = [(f"第{i + 1}条", i, c) for i, c in enumerate(args.claims)]
        if not tasks:
            tasks = [(label, t, CLAIM) for label, t in scenarios]
        for label, now, claim in tasks:
            if label == "过期后更正":
                pages["Demo register A"] = register("Beryl")
            if label == "冲突":
                pages["Demo register B"] = register("Aster")
            # 每轮重新连接，验证命中来自磁盘，而非 Python 内存变量。
            with closing(sqlite3.connect(path)) as db:
                memory.setup(db)
                result = verify(db, claim, now, timeout if label == "超时" else offline,
                                max_searches=args.max_searches, router=router)
                if args.explain or args.claims:
                    print(f"\n{label} · {claim}")
                if args.explain:
                    for step, decision in enumerate(result.decisions, 1):
                        print(f"  {step}. {decision}")
                print(f"{label} t={now}s | {' → '.join(result.trace)} | {result.verdict}")
                if result.evidence:
                    print("  ", result.evidence.title, result.evidence.text.removesuffix(NOTE))
    if args.planner != "rules":
        print(f"Claude 请求尝试={router.api_calls}，有效响应记录的输入和输出 tokens={router.tokens}")


if __name__ == "__main__":
    main()
