"""Week 2: compare BM25, dense search and hybrid (BM25 + dense) on SciFact.

Hybrid uses Reciprocal Rank Fusion (RRF): each document gets points based on
its rank in each list (1 / (60 + rank)), and the points are added up.
It only uses ranks, so BM25 scores and embedding scores never need to be
on the same scale.
"""
import json

from ranx import Run, fuse
from evaluate import score

FILES = {
    "BM25": "results/bm25.json",
    "Dense: bge-small-en-v1.5": "results/dense_bge_small.json",
    "Dense: multilingual-e5-small": "results/dense_me5_small.json",
}


def load(path):
    with open(path) as f:
        return json.load(f)


def rrf(results_a, results_b):
    fused = fuse(runs=[Run(results_a), Run(results_b)], method="rrf")
    return fused.to_dict()


if __name__ == "__main__":
    runs = {name: load(path) for name, path in FILES.items()}

    runs["Hybrid: BM25 + bge-small"] = rrf(
        runs["BM25"], runs["Dense: bge-small-en-v1.5"])
    runs["Hybrid: BM25 + multilingual-e5"] = rrf(
        runs["BM25"], runs["Dense: multilingual-e5-small"])

    print(f"\n{'Method':<34}{'nDCG@10':>9}{'Recall@100':>12}")
    print("-" * 55)
    for name, results in runs.items():
        s = score(results)
        print(f"{name:<34}{float(s['ndcg@10']):>9.3f}{float(s['recall@100']):>12.3f}")

    with open("results/hybrid_bm25_bge.json", "w") as f:
        json.dump(runs["Hybrid: BM25 + bge-small"], f)
    with open("results/hybrid_bm25_me5.json", "w") as f:
        json.dump(runs["Hybrid: BM25 + multilingual-e5"], f)
    print("\nSaved hybrid results to results/")
