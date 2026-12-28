import random

from ranx import Qrels, Run, evaluate

from load_data import DATASET, load_scifact

METRICS = ["ndcg@10", "recall@100"]
qrels = Qrels.from_ir_datasets(DATASET)


def score(results):
    return evaluate(qrels, Run(results), METRICS)


if __name__ == "__main__":
    docs, queries = load_scifact()
    ids = list(docs)
    random.seed(0)
    random_results = {
        q: {d: random.random() for d in random.sample(ids, 100)}
        for q in queries
    }
    print("Random baseline:", score(random_results))
