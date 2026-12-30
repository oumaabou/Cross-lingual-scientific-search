import csv
import json
import os
import random
import re

import bm25s
import ir_datasets
import numpy as np
import Stemmer
from ranx import Qrels, Run, evaluate
from scipy.stats import ttest_rel, wilcoxon
from wordfreq import zipf_frequency

from load_data import DATASET, load_french_queries, load_scifact

OUT = "results/ablation"
MT = {
    "NLLB-600M": "results/robustness/queries__french_mt_nllb-600m.tsv",
    "NLLB-1.3B": "results/robustness/queries__french_mt_nllb-13b.tsv",
    "Qwen2.5-7B": "results/robustness/queries__french_mt_qwen25-7b.tsv",
}
WORD = r"[a-z0-9αβγζ\-]{3,}"


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["query_id"]: r["text"] for r in csv.DictReader(f, delimiter="\t")}


def write_tsv(path, queries):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["query_id", "text"])
        for q, t in queries.items():
            w.writerow([q, t])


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


def remove_words(text, targets):
    for w in sorted(targets, key=len, reverse=True):
        text = re.sub(r"(?<![\w\-])" + re.escape(w) + r"(?![\w\-])", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


class BM25:
    def __init__(self, docs):
        self.stemmer = Stemmer.Stemmer("english")
        self.doc_ids = list(docs)
        tokens = bm25s.tokenize([docs[d] for d in self.doc_ids], stopwords="en", stemmer=self.stemmer, show_progress=False)
        self.vocab = set(tokens.vocab)
        self.model = bm25s.BM25()
        self.model.index(tokens, show_progress=False)
        try:
            bm25s.tokenize(["test"], stopwords="fr", show_progress=False)
            self.fr = "fr"
        except Exception:
            self.fr = "en"

    def search(self, queries, k=100):
        qids = list(queries)
        toks = bm25s.tokenize([queries[q] for q in qids], stopwords=self.fr, stemmer=self.stemmer,
                              return_ids=False, show_progress=False)
        toks = [[t for t in ts if t in self.vocab] for ts in toks]
        out = {}
        keep = [n for n, ts in enumerate(toks) if ts]
        hits, scores = self.model.retrieve([toks[n] for n in keep], k=k, show_progress=False)
        for j, n in enumerate(keep):
            out[qids[n]] = {self.doc_ids[i]: float(s) for i, s in zip(hits[j], scores[j])}
        for n, ts in enumerate(toks):
            if not ts:
                out[qids[n]] = {self.doc_ids[i]: 0.0 for i in range(k)}
        return out


def per_query(qrels_dict, run, metric, ids):
    return np.array([evaluate(Qrels({i: qrels_dict[i]}), Run({i: run[i]}), metric) for i in ids])


def compare(a, b):
    d = a - b
    same = not np.any(d)
    return {
        "mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(d.mean()),
        "ci95": [float(d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(len(d))), float(d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d)))],
        "p_ttest": 1.0 if same else float(ttest_rel(a, b).pvalue),
        "p_wilcoxon": 1.0 if same else float(wilcoxon(a, b).pvalue),
    }


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    docs, english = load_scifact()
    qrels_dict = ir_datasets.load(DATASET).qrels_dict()
    human = load_french_queries()
    ids = sorted(human, key=int)
    bm25 = BM25(docs)
    rng = random.Random(0)

    def score(queries):
        run = bm25.search(queries)
        return {m: per_query(qrels_dict, run, m, ids) for m in ["recall@100", "ndcg@10"]}

    base_h = score(human)
    report = {}
    for name, path in MT.items():
        mt = read_tsv(path)
        excess = {q: (words(mt[q]) & words(english[q])) - words(human[q]) for q in ids}
        stripped = {q: remove_words(mt[q], excess[q]) or mt[q] for q in ids}
        leak = {q: {w for w in excess[q] if category(w, mt[q]) != "also a French word"} for q in ids}
        stripped_leak = {q: remove_words(mt[q], leak[q]) or mt[q] for q in ids}
        injected = {q: (human[q] + " " + " ".join(sorted(excess[q]))).strip() for q in ids}
        control = {}
        for q in ids:
            pool = sorted(words(mt[q]) - words(english[q]))
            n = min(len(excess[q]), len(pool))
            control[q] = remove_words(mt[q], set(rng.sample(pool, n))) or mt[q] if n else mt[q]
        tag = name.lower().replace(".", "").replace("-", "_")
        write_tsv(f"{OUT}/{tag}__stripped.tsv", stripped)
        write_tsv(f"{OUT}/{tag}__stripped_leakage_only.tsv", stripped_leak)
        write_tsv(f"{OUT}/{tag}__injected_into_human.tsv", injected)
        write_tsv(f"{OUT}/{tag}__control_random_removal.tsv", control)

        s_mt, s_strip, s_inj, s_ctrl = score(mt), score(stripped), score(injected), score(control)
        s_leak = score(stripped_leak)
        report[name] = {"claims_with_excess_english": int(sum(1 for q in ids if excess[q])),
                        "excess_words_total": int(sum(len(v) for v in excess.values()))}
        for metric in ["recall@100", "ndcg@10"]:
            report[name][metric] = {
                "MT vs human": compare(s_mt[metric], base_h[metric]),
                "MT stripped vs human": compare(s_strip[metric], base_h[metric]),
                "MT stripped of leakage only vs human": compare(s_leak[metric], base_h[metric]),
                "human + injected vs human": compare(s_inj[metric], base_h[metric]),
                "MT random removal vs human": compare(s_ctrl[metric], base_h[metric]),
            }
        r = report[name]["recall@100"]
        print(f"\n{name}: {report[name]['claims_with_excess_english']} claims with extra English words")
        for k, v in r.items():
            print(f"  BM25 Recall@100  {k:<38} {v['mean_a']:.3f} vs {v['mean_b']:.3f}  diff {v['diff']:+.3f}  p={v['p_ttest']:.3g}")

    with open(f"{OUT}/ablation.json", "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nSaved to {OUT}/ablation.json")
