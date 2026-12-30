import json
import re

import numpy as np
from scipy.stats import spearmanr
from wordfreq import zipf_frequency

from analyse_french import english
from analyse_robustness import CONDITIONS, METHODS, load, paired, per_query, read_tsv, scores

MT = ["NLLB-600M", "NLLB-1.3B", "Qwen2.5-7B"]
WORD = r"[a-z0-9αβγζ\-]{3,}"
MARGIN = 0.03
SAME_RECALL = {"Direct: + multilingual re-ranker": "Direct: BM25 + mE5",
               "Translate: + fine-tuned re-ranker": "Translate: BM25 + bge"}
RNG = np.random.default_rng(0)


def words(text):
    return set(re.findall(WORD, text.lower()))


def category(word, text):
    surface = re.findall(r"(?<![\w\-])" + re.escape(word) + r"(?![\w\-])", text, flags=re.IGNORECASE)
    if any(sum(c.isupper() for c in s) >= 2 or any(c.isdigit() for c in s) for s in surface) or re.search(r"[0-9αβγζ]", word):
        return "acronym or symbol"
    fr, en = zipf_frequency(word, "fr"), zipf_frequency(word, "en")
    if fr >= 3.0 and en - fr < 1.0:
        return "also a French word"
    return "English-only word"


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def bh(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    adj = np.empty(len(p))
    prev = 1.0
    for rank in range(len(p) - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * len(p) / (rank + 1))
        adj[i] = prev
    return adj


def boot_spearman(x, y, n=5000):
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    vals = [spearmanr(x[i], y[i]).statistic for i in idx]
    return np.percentile(vals, [2.5, 97.5])


def boot_mean(x, n=5000):
    if len(x) == 0:
        return [float("nan"), float("nan")]
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])


if __name__ == "__main__":
    human = read_tsv("translations/scifact_queries_fr_human.tsv")
    ids = sorted(human, key=int)
    out = {"tests": [], "equivalence": [], "taxonomy": {}, "correlation": {}, "groups": {}}

    for metric in ["ndcg@10", "recall@100"]:
        for m, mk in METHODS.items():
            h = scores(CONDITIONS["Human"], mk, metric, ids)
            for name in MT:
                a = scores(CONDITIONS[name], mk, metric, ids)
                d = a - h
                se = d.std(ddof=1) / np.sqrt(len(d))
                p_t, p_w = paired(a, h)
                out["tests"].append({"metric": metric, "pipeline": m, "mt": name, "diff": float(d.mean()),
                                     "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
                                     "p_t": float(p_t), "p_w": float(p_w)})
                if metric == "ndcg@10":
                    lo, hi = d.mean() - 1.645 * se, d.mean() + 1.645 * se
                    out["equivalence"].append({"pipeline": m, "mt": name, "ci90": [float(lo), float(hi)],
                                               "equivalent": bool(lo > -MARGIN and hi < MARGIN),
                                               "mde80": float(2.8 * d.std(ddof=1) / np.sqrt(len(d)))})
    distinct = [t for t in out["tests"] if not (t["metric"] == "recall@100" and t["pipeline"] in SAME_RECALL)]
    pt = np.array([t["p_t"] for t in distinct])
    pw = np.array([t["p_w"] for t in distinct])
    for t, a, b, c, e in zip(distinct, holm(pt), holm(pw), bh(pt), bh(pw)):
        t.update({"holm_t": float(a), "holm_w": float(b), "bh_t": float(c), "bh_w": float(e)})
    lookup = {(t["metric"], t["pipeline"], t["mt"]): t for t in distinct}
    for t in out["tests"]:
        if "holm_t" not in t:
            src = lookup[(t["metric"], SAME_RECALL[t["pipeline"]], t["mt"])]
            t.update({k: src[k] for k in ["holm_t", "holm_w", "bh_t", "bh_w"]})
            t["same_as"] = SAME_RECALL[t["pipeline"]]
    out["family_size"] = len(distinct)

    print(f"{len(distinct)} distinct tests (re-ranker recall equals its first stage). Significant before / after correction (both tests must agree):")
    for t in out["tests"]:
        raw = t["p_t"] < 0.05 and t["p_w"] < 0.05
        if raw:
            print(f"  {t['metric']:<10} {t['pipeline']:<34} {t['mt']:<11} diff {t['diff']:+.3f} "
                  f"CI [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]  raw p {t['p_t']:.4f}  "
                  f"p_w {t['p_w']:.4f}  Holm {max(t['holm_t'], t['holm_w']):.3f}  BH {max(t['bh_t'], t['bh_w']):.3f}")

    print(f"\nnDCG@10 equivalence within ±{MARGIN} (90% CI inside the margin):")
    for e in out["equivalence"]:
        print(f"  {e['pipeline']:<34} {e['mt']:<11} 90% CI [{e['ci90'][0]:+.3f}, {e['ci90'][1]:+.3f}] "
              f"{'equivalent' if e['equivalent'] else 'inconclusive'}  MDE {e['mde80']:.3f}")

    sets = {"Human": human, **{n: read_tsv(f"results/robustness/queries__{CONDITIONS[n]}.tsv") for n in MT}}
    cats = ["acronym or symbol", "also a French word", "English-only word"]
    print("\nEnglish words kept verbatim, by category (total over 300 claims):")
    for name, qs in sets.items():
        kept = {c: 0 for c in cats}
        extra = {c: 0 for c in cats}
        examples = {c: {} for c in cats}
        for q in ids:
            k = words(qs[q]) & words(english[q])
            for w in k:
                c = category(w, qs[q])
                kept[c] += 1
                if name != "Human" and w not in words(human[q]):
                    extra[c] += 1
                    examples[c][w] = examples[c].get(w, 0) + 1
        top = {c: [w for w, _ in sorted(examples[c].items(), key=lambda x: -x[1])[:6]] for c in cats}
        human_only = sum(len((words(human[q]) & words(english[q])) - words(qs[q])) for q in ids) if name != "Human" else 0
        out["taxonomy"][name] = {"kept": kept, "extra_vs_human": extra, "kept_by_human_only": human_only, "examples": top}
        line = "  ".join(f"{c}: {kept[c]}" for c in cats)
        print(f"  {name:<11} kept   {line}")
        if name != "Human":
            print(f"  {'':<11} extra  " + "  ".join(f"{c}: {extra[c]}" for c in cats) + f"  kept by human only: {human_only}")
            print(f"  {'':<11} e.g.   " + " | ".join(f"{', '.join(top[c][:4])}" for c in cats))

    oh = np.array([len(words(human[i]) & words(english[i])) / max(1, len(words(english[i]))) for i in ids])
    bh_r = per_query(load(CONDITIONS["Human"], "direct_bm25"), "recall@100", ids)
    print("\nSpearman correlation (overlap difference vs BM25 recall gap), bootstrap 95% CI, and group effects:")
    for name in MT:
        qs = sets[name]
        om = np.array([len(words(qs[i]) & words(english[i])) / max(1, len(words(english[i]))) for i in ids])
        gap = per_query(load(CONDITIONS[name], "direct_bm25"), "recall@100", ids) - bh_r
        rho = spearmanr(om - oh, gap).statistic
        ci = boot_spearman(om - oh, gap)
        out["correlation"][name] = {"rho": float(rho), "ci95": [float(ci[0]), float(ci[1])]}
        groups = {}
        for g, mask in [("fewer", om < oh), ("same", om == oh), ("more", om > oh)]:
            groups[g] = {"n": int(mask.sum()), "mean": float(gap[mask].mean()), "ci95": [float(x) for x in boot_mean(gap[mask])]}
        out["groups"][name] = groups
        print(f"  {name:<11} rho {rho:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]   " +
              "  ".join(f"{g} n={v['n']}: {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for g, v in groups.items()))

    with open("results/robustness/review_analysis.json", "w") as f:
        json.dump(out, f, indent=1)
