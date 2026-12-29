import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyse_french import (english, english_overlap, ids_and_queries, load_run,
                            per_query, paired)

HUMAN, MACHINE, ENGLISH = "#257de0", "#f47230", "#8a8a8a"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OUT = "paper/figures"

PIPELINES = [
    ("direct_bm25", "Direct: BM25"),
    ("direct_me5", "Direct: mE5"),
    ("direct_bm25_plus_me5", "Direct: BM25 + mE5"),
    ("direct_plus_multilingual_re-ranker", "Direct: + multilingual re-ranker"),
    ("translate_bm25_plus_bge", "Translate: BM25 + bge"),
    ("translate_plus_fine-tuned_re-ranker", "Translate: + fine-tuned re-ranker"),
]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.size": 0, "pdf.fonttype": 42,
})


def stars(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def dumbbell(ax, metric, ids, title):
    rows = []
    for key, label in PIPELINES:
        e = per_query(load_run("english_original", key), metric, ids).mean()
        h = per_query(load_run("french_human", key), metric, ids)
        m = per_query(load_run("french_machine", key), metric, ids)
        rows.append((label, e, h.mean(), m.mean(), paired(h, m)[0]))
    y = np.arange(len(rows))[::-1]
    for yi, (label, e, h, m, p) in zip(y, rows):
        ax.plot([h, m], [yi + 0.14, yi - 0.14], color="#bdbdbd", lw=1.6, zorder=1, solid_capstyle="round")
        ax.plot([e], [yi], marker="|", ms=11, mew=1.6, color=ENGLISH, zorder=2)
        ax.scatter([h], [yi + 0.14], s=26, color=HUMAN, zorder=3, edgecolor="white", linewidth=0.8)
        ax.scatter([m], [yi - 0.14], s=26, color=MACHINE, zorder=3, edgecolor="white", linewidth=0.8, marker="s")
        if stars(p):
            ax.text(max(h, m, e) + 0.01, yi, stars(p), va="center", ha="left", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=4)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.axhline(1.5, color=GRID, lw=0.8)


def figure_results(ids):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3), sharey=True)
    dumbbell(axes[0], "ndcg@10", ids, "(a) nDCG@10")
    dumbbell(axes[1], "recall@100", ids, "(b) Recall@100")
    axes[0].set_xlim(0.35, 0.78)
    axes[1].set_xlim(0.62, 1.01)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=HUMAN, ms=6, label="French (human)"),
        plt.Line2D([], [], marker="s", ls="", color=MACHINE, ms=6, label="French (MT)"),
        plt.Line2D([], [], marker="|", ls="", color=ENGLISH, ms=9, mew=1.6, label="English (original)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.6, 1.04))
    fig.text(0.995, 0.01, "* p < 0.05   ** p < 0.01 (paired t-test, n = 300)", ha="right", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(f"{OUT}/results_dumbbell.pdf")
    fig.savefig(f"{OUT}/results_dumbbell.png", dpi=200)


def figure_overlap(ids, human, machine):
    oh = np.array([english_overlap(human[i], english[i]) for i in ids])
    om = np.array([english_overlap(machine[i], english[i]) for i in ids])
    gap = (per_query(load_run("french_machine", "direct_bm25"), "recall@100", ids)
           - per_query(load_run("french_human", "direct_bm25"), "recall@100", ids))
    groups = [("MT keeps fewer\nEnglish words", om < oh), ("Same", om == oh), ("MT keeps more\nEnglish words", om > oh)]
    vals = [gap[mask].mean() for _, mask in groups]
    ns = [int(mask.sum()) for _, mask in groups]
    fig, ax = plt.subplots(figsize=(3.05, 1.9))
    x = np.arange(3)
    ax.bar(x, vals, width=0.55, color=[HUMAN if v < 0 else MACHINE for v in vals], zorder=2)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=3)
    for xi, v, n in zip(x, vals, ns):
        ax.text(xi, v + (0.006 if v >= 0 else -0.006), f"{v:+.3f}".replace("-", "\u2212") + f"\n(n = {n})", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=7, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("BM25 Recall@100\nMT \u2212 human")
    lo, hi = min(vals + [0]), max(vals + [0])
    ax.set_ylim(lo - 0.06, hi + 0.06)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", colors=MUTED)
    fig.tight_layout()
    fig.savefig(f"{OUT}/overlap_gap.pdf")
    fig.savefig(f"{OUT}/overlap_gap.png", dpi=200)
    return dict(zip([g[0].replace("\n", " ") for g in groups], zip(vals, ns)))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ids, human, machine = ids_and_queries()
    figure_results(ids)
    print(json.dumps(figure_overlap(ids, human, machine), indent=1))
    print("Saved figures to", OUT)
