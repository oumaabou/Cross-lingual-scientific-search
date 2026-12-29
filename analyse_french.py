import csv
import json
import re

import ir_datasets
import numpy as np
from ranx import Qrels, Run, evaluate
from scipy.stats import spearmanr, ttest_rel, wilcoxon

RESULTS = "results/french"
METHODS = [
    "direct_bm25", "direct_me5", "direct_bm25_plus_me5",
    "direct_plus_multilingual_re-ranker", "translate_bm25_plus_bge",
    "translate_plus_fine-tuned_re-ranker",
]

ds = ir_datasets.load("beir/scifact/test")
qrels_dict = ds.qrels_dict()
english = {q.query_id: q.text for q in ds.queries_iter()}


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["query_id"]: r["text"] for r in csv.DictReader(f, delimiter="\t")}


def load_run(condition, method):
    with open(f"{RESULTS}/{condition}__{method}.json") as f:
        return json.load(f)


def per_query(run, metric, ids):
    return np.array([
        evaluate(Qrels({i: qrels_dict[i]}), Run({i: run[i]}), metric) for i in ids
    ])


def words(text):
    return set(re.findall(r"[a-z0-9αβγζ\-]{3,}", text.lower()))


def english_overlap(french, eng):
    return len(words(french) & words(eng)) / max(1, len(words(eng)))


def paired(h, m):
    same = not np.any(h != m)
    return (1.0 if same else ttest_rel(h, m).pvalue), (1.0 if same else wilcoxon(h, m).pvalue)


def ids_and_queries():
    human = read_tsv("translations/scifact_queries_fr_human.tsv")
    machine = read_tsv(f"{RESULTS}/scifact_queries_fr_machine_nllb.tsv")
    return sorted(human, key=int), human, machine


if __name__ == "__main__":
    ids, human, machine = ids_and_queries()

    for metric in ["ndcg@10", "recall@100"]:
        print(f"\nHuman vs machine French: {metric}")
        print(f"{'Method':<38}{'human':>8}{'machine':>9}{'diff':>8}{'t-test p':>10}{'Wilcoxon p':>12}")
        for m in METHODS:
            h = per_query(load_run("french_human", m), metric, ids)
            a = per_query(load_run("french_machine", m), metric, ids)
            p_t, p_w = paired(h, a)
            print(f"{m:<38}{h.mean():>8.3f}{a.mean():>9.3f}{h.mean() - a.mean():>+8.3f}{p_t:>10.3g}{p_w:>12.3g}")

    oh = np.array([english_overlap(human[i], english[i]) for i in ids])
    om = np.array([english_overlap(machine[i], english[i]) for i in ids])
    print(f"\nEnglish query words kept verbatim: human {oh.mean():.3f}, machine {om.mean():.3f}, "
          f"t-test p {ttest_rel(om, oh).pvalue:.2g}")
    print(f"Queries where machine keeps more: {(om > oh).sum()}, fewer: {(om < oh).sum()}")

    gap = (per_query(load_run("french_machine", "direct_bm25"), "recall@100", ids)
           - per_query(load_run("french_human", "direct_bm25"), "recall@100", ids))
    rho, p = spearmanr(om - oh, gap)
    print(f"Overlap difference vs BM25 recall@100 gap: Spearman rho {rho:.2f}, p {p:.2g}")
