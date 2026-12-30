import csv
import json
import re

import numpy as np
from ranx import Qrels, Run, evaluate
from scipy.stats import spearmanr, ttest_rel, wilcoxon

from analyse_french import english, qrels_dict

RESULTS = "results/robustness"
SEEDS = [42, 43, 44]
CONDITIONS = {
    "English": "english_original",
    "Human": "french_human",
    "Human, before proofreading": "french_human_before_proofreading",
    "NLLB-600M": "french_mt_nllb-600m",
    "NLLB-1.3B": "french_mt_nllb-13b",
    "Qwen2.5-7B": "french_mt_qwen25-7b",
}
METHODS = {
    "Direct: BM25": "direct_bm25",
    "Direct: mE5": "direct_me5",
    "Direct: BM25 + mE5": "direct_bm25_plus_me5",
    "Direct: + multilingual re-ranker": "direct_plus_multilingual_re-ranker",
    "Translate: BM25 + bge": "translate_bm25_plus_bge",
    "Translate: + fine-tuned re-ranker": "translate_plus_fine-tuned_re-ranker",
}


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["query_id"]: r["text"] for r in csv.DictReader(f, delimiter="\t")}


def load(condition, method, seed=None):
    suffix = f"_seed_{seed}" if seed else ""
    with open(f"{RESULTS}/{condition}__{method}{suffix}.json") as f:
        return json.load(f)


def per_query(run, metric, ids):
    return np.array([evaluate(Qrels({i: qrels_dict[i]}), Run({i: run[i]}), metric) for i in ids])


def scores(condition, method, metric, ids):
    if method.startswith("translate_plus_fine-tuned"):
        return np.mean([per_query(load(condition, method, s), metric, ids) for s in SEEDS], axis=0)
    return per_query(load(condition, method), metric, ids)


def words(text):
    return set(re.findall(r"[a-z0-9αβγζ\-]{3,}", text.lower()))


def overlap(french, eng):
    return len(words(french) & words(eng)) / max(1, len(words(eng)))


def paired(a, b):
    if not np.any(a != b):
        return 1.0, 1.0
    return ttest_rel(a, b).pvalue, wilcoxon(a, b).pvalue


def table(ids):
    out = {}
    for m, mk in METHODS.items():
        out[m] = {}
        for c, ck in CONDITIONS.items():
            out[m][c] = {k: scores(ck, mk, k, ids) for k in ["ndcg@10", "recall@100"]}
    return out


if __name__ == "__main__":
    human = read_tsv("translations/scifact_queries_fr_human.tsv")
    ids = sorted(human, key=int)
    t = table(ids)
    summary = {"scores": {}, "vs_human": {}, "seeds": {}, "overlap": {}}

    for metric in ["ndcg@10", "recall@100"]:
        print(f"\n{metric}")
        print(f"{'Method':<36}" + "".join(f"{c[:12]:>13}" for c in CONDITIONS))
        for m in METHODS:
            print(f"{m:<36}" + "".join(f"{t[m][c][metric].mean():>13.3f}" for c in CONDITIONS))
            for c in CONDITIONS:
                summary["scores"].setdefault(m, {}).setdefault(c, {})[metric] = float(t[m][c][metric].mean())

    for metric in ["ndcg@10", "recall@100"]:
        print(f"\nDifference vs human French ({metric}); p = paired t-test / Wilcoxon")
        for m in METHODS:
            row = []
            for c in ["Human, before proofreading", "NLLB-600M", "NLLB-1.3B", "Qwen2.5-7B"]:
                d = t[m][c][metric].mean() - t[m]["Human"][metric].mean()
                pt, pw = paired(t[m][c][metric], t[m]["Human"][metric])
                summary["vs_human"].setdefault(metric, {}).setdefault(m, {})[c] = {"diff": float(d), "p_t": float(pt), "p_w": float(pw)}
                row.append(f"{d:+.3f} ({pt:.3f}/{pw:.3f})")
            print(f"  {m:<34}" + "  ".join(f"{x:>22}" for x in row))

    print("\nFine-tuned re-ranker, nDCG@10 over 3 seeds (mean ± sd)")
    for c, ck in CONDITIONS.items():
        v = [per_query(load(ck, METHODS["Translate: + fine-tuned re-ranker"], s), "ndcg@10", ids).mean() for s in SEEDS]
        summary["seeds"][c] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "runs": [float(x) for x in v]}
        print(f"  {c:<28} {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}   {[round(x, 3) for x in v]}")

    oh = np.array([overlap(human[i], english[i]) for i in ids])
    print(f"\nEnglish words kept verbatim: human {oh.mean():.3f}")
    bh = per_query(load("french_human", "direct_bm25"), "recall@100", ids)
    for c in ["Human, before proofreading", "NLLB-600M", "NLLB-1.3B", "Qwen2.5-7B"]:
        q = read_tsv(f"{RESULTS}/queries__{CONDITIONS[c]}.tsv")
        om = np.array([overlap(q[i], english[i]) for i in ids])
        gap = per_query(load(CONDITIONS[c], "direct_bm25"), "recall@100", ids) - bh
        rho, p = spearmanr(om - oh, gap)
        summary["overlap"][c] = {"overlap": float(om.mean()), "p_vs_human": float(ttest_rel(om, oh).pvalue),
                                 "more": int((om > oh).sum()), "fewer": int((om < oh).sum()), "rho": float(rho), "rho_p": float(p)}
        print(f"  {c:<28} {om.mean():.3f}  p={ttest_rel(om, oh).pvalue:.2g}  more {int((om > oh).sum())} / fewer {int((om < oh).sum())}  rho={rho:.2f} (p={p:.2g})")

    with open(f"{RESULTS}/analysis.json", "w") as f:
        json.dump(summary, f, indent=1)
