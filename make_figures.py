import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyse_french import english
from analyse_review import SAME_RECALL, bh, boot_mean
from analyse_robustness import (CONDITIONS, METHODS, load, overlap, paired,
                                per_query, read_tsv, scores)

OUT = "paper/figures"
MT = [("NLLB-600M", "#f47230", "s"), ("NLLB-1.3B", "#00a888", "^"), ("Qwen2.5-7B", "#6a4ce2", "D")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.linewidth": 0.6, "ytick.major.size": 0, "pdf.fonttype": 42,
})


def corrected_significance(ids):
    keys, pt, pw = [], [], []
    for metric in ["ndcg@10", "recall@100"]:
        for m in METHODS:
            if metric == "recall@100" and m in SAME_RECALL:
                continue
            h = scores(CONDITIONS["Human"], METHODS[m], metric, ids)
            for name, _, _ in MT:
                p_t, p_w = paired(scores(CONDITIONS[name], METHODS[m], metric, ids), h)
                keys.append((metric, m, name))
                pt.append(p_t)
                pw.append(p_w)
    sig = {k: max(a, b) < 0.05 for k, a, b in zip(keys, bh(np.array(pt)), bh(np.array(pw)))}
    for m, first in SAME_RECALL.items():
        for name, _, _ in MT:
            sig[("recall@100", m, name)] = sig[("recall@100", first, name)]
    return sig


def forest(ax, metric, ids, title, significant):
    labels = list(METHODS)
    y = np.arange(len(labels))[::-1]
    offsets = [0.22, 0.0, -0.22]
    for (name, color, marker), off in zip(MT, offsets):
        for yi, m in zip(y, labels):
            h = scores(CONDITIONS["Human"], METHODS[m], metric, ids)
            a = scores(CONDITIONS[name], METHODS[m], metric, ids)
            d = a - h
            ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
            sig = significant[(metric, m, name)]
            ax.errorbar(d.mean(), yi + off, xerr=ci, fmt="none", ecolor=color, elinewidth=1, capsize=0, zorder=2)
            ax.scatter(d.mean(), yi + off, marker=marker, s=24, zorder=3, linewidths=1,
                       facecolor=color if sig else "white", edgecolor=color)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.axhline(1.5, color=GRID, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_title(title, loc="left", fontsize=8.5, pad=4)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)


def figure_differences(ids):
    significant = corrected_significance(ids)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.45), sharey=True)
    forest(axes[0], "ndcg@10", ids, "(a) nDCG@10", significant)
    forest(axes[1], "recall@100", ids, "(b) Recall@100", significant)
    for ax in axes:
        ax.set_xlabel("MT \u2212 human (95% CI)")
        ax.set_xlim(-0.065, 0.115)
    handles = [plt.Line2D([], [], marker=mk, ls="", color=c, ms=5.5, label=n) for n, c, mk in MT]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=5.5, label="open: not significant after correction"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=7, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(f"{OUT}/mt_minus_human.pdf")
    fig.savefig(f"{OUT}/mt_minus_human.png", dpi=200)


def figure_overlap(ids):
    human = read_tsv("translations/scifact_queries_fr_human.tsv")
    oh = np.array([overlap(human[i], english[i]) for i in ids])
    bh = per_query(load(CONDITIONS["Human"], "direct_bm25"), "recall@100", ids)
    fig, ax = plt.subplots(figsize=(3.05, 2.25))
    groups = ["MT keeps fewer\nEnglish words", "Same", "MT keeps more\nEnglish words"]
    x = np.arange(3)
    width = 0.25
    out = {}
    for k, (name, color, _) in enumerate(MT):
        q = read_tsv(f"results/robustness/queries__{CONDITIONS[name]}.tsv")
        om = np.array([overlap(q[i], english[i]) for i in ids])
        gap = per_query(load(CONDITIONS[name], "direct_bm25"), "recall@100", ids) - bh
        masks = [om < oh, om == oh, om > oh]
        vals = np.array([gap[mk].mean() if mk.any() else 0.0 for mk in masks])
        ns = [int(mk.sum()) for mk in masks]
        cis = np.array([boot_mean(gap[mk]) for mk in masks])
        out[name] = list(zip(vals, ns))
        xs = x + (k - 1) * width
        ax.bar(xs, vals, width=width - 0.03, color=color, label=name, zorder=2)
        ax.errorbar(xs, vals, yerr=[vals - cis[:, 0], cis[:, 1] - vals], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5, zorder=4)
        for xi, lo, hi, n in zip(xs, cis[:, 0], cis[:, 1], ns):
            ax.text(xi, hi + 0.012 if n and hi >= 0 else 0.012, f"{n}", ha="center", va="bottom", fontsize=5.5, color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("BM25 Recall@100\nMT \u2212 human")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", colors=MUTED)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/overlap_gap.pdf")
    fig.savefig(f"{OUT}/overlap_gap.png", dpi=200)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ids = sorted(read_tsv("translations/scifact_queries_fr_human.tsv"), key=int)
    figure_differences(ids)
    for name, v in figure_overlap(ids).items():
        print(name, [(round(a, 3), n) for a, n in v])
    print("Saved figures to", OUT)
