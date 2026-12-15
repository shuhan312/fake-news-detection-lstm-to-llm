"""命令行入口。所有案例使用虚构登记册，仅 claude 模式向 Anthropic 发送待检索陈述。"""
import argparse
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from . import forgetting, memory, retrieval, vector_index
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
    parser.add_argument("--persist", action="store_true", help="将自定义核查记录保留到下次启动")
    parser.add_argument("--history", action="store_true", help="显示本地最近十次持久化核查")
    parser.add_argument("--ttl", type=int, default=86400, help="持久化记忆有效秒数，默认一天")
    parser.add_argument("--retrieval", choices=retrieval.MODES, default="exact",
                        help="精确查询未命中后的记忆检索方式")
    parser.add_argument("--top-k", type=int, default=3, help="最多检查几条候选记忆")
    parser.add_argument("--threshold", type=float, default=0.35, help="最低相似度，范围 0 到 1")
    parser.add_argument("--rebuild-index", action="store_true", help="用本地模型重建持久库的有效记忆向量")
    parser.add_argument("--maintain", choices=forgetting.POLICIES, help="预览本地记忆归档策略")
    parser.add_argument("--capacity", type=int, help="本次维护后最多保留的活跃版本数")
    parser.add_argument("--vector-bytes", type=int, help="活跃向量原始字节预算，不含 SQLite 开销")
    parser.add_argument("--apply", action="store_true", help="将预览策略实际应用到本地库")
    args = parser.parse_args()
    if args.maintain:
        if args.claims or args.history or args.rebuild_index:
            parser.error("记忆维护请单独运行")
        if any(n is not None and n < 0 for n in (args.capacity, args.vector_bytes)):
            parser.error("容量和字节预算不能为负")
        if not memory.DEFAULT_DB.exists():
            print("暂无持久化记录")
            return
        with closing(sqlite3.connect(memory.DEFAULT_DB)) as db:
            memory.setup(db)
            operation = forgetting.maintain if args.apply else forgetting.plan
            rows = operation(db, int(time.time()), args.maintain, args.capacity, args.vector_bytes)
            print("已执行归档" if args.apply else "预览：未归档任何记录")
            for u, reason in rows:
                print(f"{reason:8} {u.version.text} | 复用 {u.hits} 次 | 最近 {u.last_used} | 来源 {u.sources}")
            count = sum(reason == "keep" for _, reason in rows)
            print(f"活跃 {count} 条，预计向量原始大小 {count * forgetting.VECTOR_BYTES} 字节")
        return
    if args.apply or args.capacity is not None or args.vector_bytes is not None:
        parser.error("归档参数需要与 --maintain 一起使用")
    if args.rebuild_index and (args.history or args.claims):
        parser.error("--rebuild-index 单独使用")
    if args.history:
        if args.claims:
            parser.error("--history 单独使用，不执行核查")
        if not memory.DEFAULT_DB.exists():
            print("暂无持久化记录")
            return
        with closing(sqlite3.connect(memory.DEFAULT_DB)) as db:
            memory.setup(db)
            for run, text, verdict, searches, trace, version in memory.history(db):
                print(f"#{run} {text} | {verdict} | 搜索 {searches} 次 | 新版本 {version or '无'}")
                print("  ", trace)
        return
    if args.top_k < 1 or not 0 <= args.threshold <= 1:
        parser.error("top-k 必须为正，threshold 必须在 0 到 1 之间")
    if args.rebuild_index or args.retrieval in ("semantic", "hybrid"):
        # 预热本地模型，避免把首次加载时间计入单次任务预算。
        try:
            retrieval.load_encoder()
        except (ImportError, OSError, RuntimeError) as exc:
            parser.error(f"本地 MiniLM 加载失败，可使用 --retrieval keyword。{exc}")
    if args.rebuild_index:
        if not memory.DEFAULT_DB.exists():
            print("暂无持久化记录")
            return
        with closing(sqlite3.connect(memory.DEFAULT_DB)) as db:
            memory.setup(db)
            records = retrieval.active_claims(db, int(time.time()))
            stats = vector_index.VectorStats()
            vector_index.matrix(db, records, retrieval.load_encoder(), stats, rebuild=True)
            print(f"已重建 {stats.built} 条有效记忆的向量，历史证据和核查时间保持不变")
        return
    if args.persist and not args.claims:
        parser.error("请提供一条陈述。预设的五个场景使用模拟时间，不能写入持久库")
    if args.ttl <= 0:
        parser.error("有效期必须大于零")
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

    # 默认仍用临时库，避免把模拟时间和真实时间混在一起。
    with TemporaryDirectory() as folder:
        path = memory.DEFAULT_DB if args.persist else Path(folder) / "demo.sqlite"
        if args.persist:
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"本地记忆库：{path}")
        scenarios = [("首次", 0), ("重复", 1), ("过期后更正", 60), ("冲突", 120), ("超时", 121)]
        # 自定义输入只使用初始登记册。每条任务共享数据库，但短期状态互相独立。
        tasks = [(f"第{i + 1}条", i, c) for i, c in enumerate(args.claims)]
        if not tasks:
            tasks = [(label, t, CLAIM) for label, t in scenarios]
        for label, now, claim in tasks:
            if args.persist:
                now = int(time.time())  # 跨进程必须使用统一的时间基准
            if label == "过期后更正":
                pages["Demo register A"] = register("Beryl")
            if label == "冲突":
                pages["Demo register B"] = register("Aster")
            # 每轮重新连接，验证命中来自磁盘，而非 Python 内存变量。
            with closing(sqlite3.connect(path)) as db:
                memory.setup(db)
                result = verify(db, claim, now, timeout if label == "超时" else offline,
                                ttl=args.ttl if args.persist else 60,
                                max_searches=args.max_searches, router=router,
                                mode=args.retrieval, top_k=args.top_k, threshold=args.threshold)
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
