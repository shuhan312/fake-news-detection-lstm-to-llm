"""从 CSV 重绘图表，无需重新加载 MiniLM。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parents[2] / "results/retrieval"
METHODS = {"exact": ("Exact", "#677583"), "keyword": ("TF-IDF", "#2064ac"),
           "semantic": ("MiniLM", "#cc5d16"), "hybrid": ("Hybrid", "#008578")}


def main():
    with (OUT / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False})
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.5))
    fig.subplots_adjust(left=.055, right=.98, bottom=.21, top=.71, wspace=.34)
    fig.text(.04, .9, "Memory retrieval   /   quality and query latency", fontsize=18, weight="bold")
    fig.text(.04, .815, "50 synthetic paraphrases per size    •    60 Wikipedia title queries    •    CPU, warm model", color="#46566a")
    for i, (mode, (label, color)) in enumerate(METHODS.items()):
        sample = [r for r in rows if r["method"] == mode and r["group"] == "paraphrase"]
        wiki = next(r for r in rows if r["method"] == mode and r["group"] == "wiki_title")
        for j, r in enumerate(sample):
            ax[0].text(j, 3-i, f"{float(r['hit1']):.0%}", ha="center", va="center", color=color, weight="bold")
        for panel, key in [(ax[1], "p95_ms")]:
            panel.plot([0, 1, 2], [float(r[key]) for r in sample], color=color, label=label,
                       marker=["o","s","^","D"][i], ms=9-i, lw=2, linestyle=["-","--","-.",":"][i])
        val = float(wiki["recall5"])
        ax[2].barh(3-i, val, color=color, height=.52)
        ax[2].text(val+.02, 3-i, f"{val:.1%}", va="center", fontsize=10)
    for panel, title in zip(ax, ["Paraphrase hit@1", "Paraphrase P95 (ms, log)", "Same-page recall@5"]):
        panel.set_title(title, loc="left", fontsize=12, pad=12, weight="bold")
        panel.set_axisbelow(True)
        panel.tick_params(length=0, pad=6)
    for panel in ax[:2]:
        panel.set_xticks([0,1,2], ["100","1,000","10,000"])
        panel.grid(axis="y", color="#dce3ec")
    ax[0].set_xlim(-.5,2.5)
    ax[0].set_ylim(-.5,3.5)
    ax[0].set_yticks([3,2,1,0], [v[0] for v in METHODS.values()])
    ax[0].grid(False)
    ax[1].set_yscale("log")
    ax[2].set_xlim(0,1.15)
    ax[2].set_xticks([])
    ax[2].set_yticks([3,2,1,0], [v[0] for v in METHODS.values()])
    fig.legend(*ax[1].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.04,.015),
               ncol=4, frameon=False)
    fig.savefig(OUT / "benchmark.png", dpi=160)


if __name__ == "__main__":
    main()
