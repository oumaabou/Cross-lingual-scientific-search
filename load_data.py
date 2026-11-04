"""Load the SciFact dataset (documents, queries, correct answers)."""
import ir_datasets

DATASET = "beir/scifact/test"


def load_scifact(dataset_id=DATASET):
    ds = ir_datasets.load(dataset_id)
    docs = {d.doc_id: d.title + " " + d.text for d in ds.docs_iter()}
    queries = {q.query_id: q.text for q in ds.queries_iter()}
    return docs, queries


if __name__ == "__main__":
    docs, queries = load_scifact()
    print(len(docs), "documents")    # should be 5183
    print(len(queries), "queries")   # should be 300
    qid, text = next(iter(queries.items()))
    print("Example query:", qid, "->", text)
