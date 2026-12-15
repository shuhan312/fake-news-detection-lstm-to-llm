"""从汇总表重画图，不需要再次加载模型。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "results/quantization"


def main():
    with (OUT / "summary.csv").open(encoding="utf-8") as f:
        rows = {(r["group"], r["mode"]): r for r in csv.DictReader(f)}
    # 每张子图注明数据集，避免把小库的延迟和大库的存储误当作同一场景。
    panels = [
        ("paraphrase", "vector_bytes", 1e-6, "Vector storage (MB)", "10,000 synthetic records"),
        ("paraphrase", "p95_ms", 1, "P95 search time (ms)", "50 paraphrases × 3 runs"),
        ("wiki_title", "recall5", 100, "Recall@5 (%)", "60 titles · 3,634 Wikipedia passages"),
    ]
    modes = ["FP32", "FP16", "INT8"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (group, metric, factor, title, detail) in zip(axes, panels):
        values = [float(rows[group, mode][metric]) * factor for mode in modes]
        bars = ax.bar(modes, values, width=.62, color=["#304660", "#5282b6", "#008574"])
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_ylim(0, 100 if factor == 100 else max(values) * 1.25)
        ax.set_title(title, loc="left", weight="bold", pad=26)
        ax.text(0, 1.02, detail, transform=ax.transAxes, color="#49586b", fontsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.18)
    fig.tight_layout(pad=1.6)
    fig.savefig(OUT / "quality_storage.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
