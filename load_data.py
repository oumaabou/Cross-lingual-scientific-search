import csv

import ir_datasets

DATASET = "beir/scifact/test"
FRENCH_QUERIES = "translations/scifact_queries_fr_human.tsv"


def load_scifact(dataset_id=DATASET):
    ds = ir_datasets.load(dataset_id)
    docs = {d.doc_id: d.title + " " + d.text for d in ds.docs_iter()}
    queries = {q.query_id: q.text for q in ds.queries_iter()}
    return docs, queries


def load_french_queries(path=FRENCH_QUERIES):
    with open(path, encoding="utf-8", newline="") as f:
        return {row["query_id"]: row["text"] for row in csv.DictReader(f, delimiter="\t")}


if __name__ == "__main__":
    docs, queries = load_scifact()
    french = load_french_queries()
    print(len(docs), "documents")
    print(len(queries), "English queries")
    print(len(french), "French queries")
    print("Missing French queries:", len(set(queries) - set(french)))
