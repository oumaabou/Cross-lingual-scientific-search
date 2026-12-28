import json
import os

import bm25s

from load_data import load_scifact

try:
    import Stemmer
    STEMMER = Stemmer.Stemmer("english")
except ImportError:
    STEMMER = None
    print("PyStemmer not installed: running BM25 without stemming")

TOP_K = 100


def bm25_search(docs, queries, k=TOP_K):
    doc_ids = list(docs)
    corpus_tokens = bm25s.tokenize(
        [docs[d] for d in doc_ids], stopwords="en", stemmer=STEMMER)

    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)

    query_ids = list(queries)
    query_tokens = bm25s.tokenize(
        [queries[q] for q in query_ids], stopwords="en", stemmer=STEMMER)
    hits, scores = retriever.retrieve(query_tokens, k=k)

    return {
        qid: {doc_ids[i]: float(s) for i, s in zip(hits[n], scores[n])}
        for n, qid in enumerate(query_ids)
    }


if __name__ == "__main__":
    from evaluate import score

    docs, queries = load_scifact()
    results = bm25_search(docs, queries)
    print("BM25:", score(results))

    os.makedirs("results", exist_ok=True)
    with open("results/bm25.json", "w") as f:
        json.dump(results, f)
    print("Saved to results/bm25.json")
