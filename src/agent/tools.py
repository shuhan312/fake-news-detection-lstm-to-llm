"""检索工具只负责找候选证据。相似度分数不能用来判断事实真假。"""
import json
import math
from dataclasses import asdict, dataclass
from urllib.parse import quote

from src import evidence


@dataclass(frozen=True)
class Passage:
    """统一线上和离线的输出，防止调用方意外修改证据。"""
    title: str
    text: str
    score: float

    def __post_init__(self) -> None:
        for value in (self.title, self.text):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("证据标题与正文必须是非空字符串")
        if type(self.score) not in (float, int) or not math.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("TF-IDF 相关性分数应在 0 到 1 之间")


def search(claim: str, *, pages: dict[str, str] | None = None, top_k: int = 3) -> list[Passage]:
    """传入本地页面时复用原有过滤和排序。省略 pages 才会访问 Wikipedia。"""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("请输入一条非空英文陈述")
    if type(top_k) is not int or not 1 <= top_k <= evidence.N_PASSAGES:
        raise ValueError(f"top_k 必须是 1 到 {evidence.N_PASSAGES} 的整数")

    # 空字典表示离线语料为空，不能用 if not pages，否则会意外联网。
    if pages is None:
        rows = evidence.retrieve(claim)["passages"]
    else:
        rows, _ = evidence.select_passages(claim, pages)
    return [Passage(**row) for row in rows[:top_k]]


def validation_pages() -> dict[str, str]:
    """只用验证集历史段落重建小语料库，不使用标签或测试集。"""
    pages: dict[str, dict[str, None]] = {}
    for record in evidence.load_evidence("val").values():
        for row in record["passages"]:
            # 同一页面可能被多个任务检索到，按段落去重并保留原顺序。
            pages.setdefault(row["title"], {})[row["text"]] = None
    return {title: "\n".join(texts) for title, texts in pages.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="检索 Wikipedia 候选段落，不生成核查结论")
    parser.add_argument("claim")
    parser.add_argument("--live", action="store_true", help="将检索词发送给 Wikipedia")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    try:
        hits = search(args.claim, pages=None if args.live else validation_pages(), top_k=args.top_k)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"检索失败：{exc}")
    print(json.dumps({
        "source": "live" if args.live else "validation_snapshot",
        "passages": [dict(asdict(p), url="https://en.wikipedia.org/wiki/" +
                          quote(p.title.replace(" ", "_"))) for p in hits],
    }, ensure_ascii=False, indent=2))
