"""直接读取汇总表绘制两个图，重绘不会改变实验数据。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "results/memory"


def main():
    with (OUT / "summary.csv").open() as f:
        rows = {(r["workload"], r["policy"], int(r["capacity"])): r for r in csv.DictReader(f)}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.subplots_adjust(left=.15, right=.95, bottom=.19, top=.70, wspace=.2)
    fig.text(.045, .90, "When evidence changes, a memory hit can be wrong",
             weight="bold", fontsize=17, color="#192d42")
    fig.text(.045, .81, "Synthetic replay   /   720 requests across 3 seeds   /   managed policies capped at 12 active memories",
             color="#47566b")
    settings = [("fixed",0), ("no_memory",0), ("basic",0), ("ttl",0),
                ("lru",12), ("lfu",12), ("sources",12), ("hybrid",12)]
    names = ["Fixed", "No memory", "Basic", "TTL", "LRU", "LFU", "Sources", "Hybrid"]
    for i, (key, title, color) in enumerate([("calls", "Simulated tool calls", "#246b91"),
                                               ("wrong_hits", "Wrong memory reuses", "#bf5024")]):
        ax = axes[i]
        values = [int(rows["changes", p, c][key]) for p, c in settings]
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.barh(range(len(values)), values, color=color, height=.58)
        for j, value in enumerate(values):
            ax.text(value + max(values)*.018, j, f"{value:,}", va="center", color="#192d42")
        ax.set_xlim(0, max(values)*1.2)
        ax.invert_yaxis()
        ax.set_yticks(range(len(values)), names if not i else [""]*len(names))
        ax.set_xticks([])
        ax.tick_params(length=0, pad=8)
    fig.text(.045, .065, "TTL expires after 48 requests. Tool calls use local fixtures. No network or paid model was used.",
             color="#47566b", fontsize=9)
    fig.savefig(OUT / "tradeoff.png", dpi=160)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.subplots_adjust(left=.13, right=.97, bottom=.16, top=.73)
    fig.text(.05, .89, "Access patterns change the value of memory", weight="bold", fontsize=17)
    fig.text(.05, .81, "Memory hit rate   /   720 requests per workload and policy   /   capacity 12 for managed policies")
    policies = ["basic","ttl","lru","lfu","sources","hybrid"]
    workloads = ["uniform","zipf","locality","shift","changes"]
    data = [[float(rows[w,p,0 if p in ("basic","ttl") else 12]["hit_rate"]) for w in workloads] for p in policies]
    ax.imshow(data, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_yticks(range(6), names[2:])
    ax.set_xticks(range(5), ["Uniform","Zipf","Locality","Interest shift","Changes"])
    ax.tick_params(length=0, pad=8)
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            ax.text(j, i, f"{val:.1%}", ha="center", va="center", color="white" if val > .55 else "#142d44")
    fig.savefig(OUT / "hit_rates.png", dpi=160)


if __name__ == "__main__":
    main()
