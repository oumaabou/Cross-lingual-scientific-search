# Cross-lingual scientific search: human vs machine-translated French queries

Can a French speaker find English research papers by searching in French? And do benchmarks built with machine-translated queries give a true picture of how well that works?

This project builds a search pipeline for scientific claims (BM25, dense retrieval, hybrid fusion and a fine-tuned cross-encoder re-ranker) on [SciFact](https://github.com/allenai/scifact), and introduces **300 SciFact test queries translated into French by hand by a native speaker**. It compares them with the same queries machine-translated by NLLB-200.

## Key findings

1. **Machine-translated queries inflate keyword-based recall.** For every pipeline that uses BM25, Recall@100 is significantly higher with machine-translated French than with human French (BM25: 0.697 vs 0.655, p = 0.02; BM25 + multilingual embeddings: 0.898 vs 0.859, p = 0.004). Dense-only and translate-then-search pipelines are unaffected.
2. **The cause is leftover English.** Machine translation keeps 20.1% of the English query words unchanged, compared with 15.2% for human translation (p < 10⁻²⁰), for example "BAT" where a French speaker writes "TAB". Those words match the English papers.
3. **Top-10 quality does not differ significantly** between human and machine-translated queries (nDCG@10, all p > 0.16).
4. **Best pipeline for French users:** translate the query to English, then search and re-rank with a cross-encoder fine-tuned on SciFact. nDCG@10 is 0.721, against 0.744 with the original English queries.

## Results

### English queries (SciFact test, 300 claims, 5,183 abstracts)

| Method | nDCG@10 | Recall@100 |
| --- | --- | --- |
| BM25 | 0.686 | 0.913 |
| Dense: bge-small-en-v1.5 | 0.713 | 0.942 |
| Dense: multilingual-e5-small | 0.677 | 0.925 |
| Hybrid: BM25 + bge (RRF) | 0.723 | 0.965 |
| + pretrained MS MARCO re-ranker | 0.688 | 0.965 |
| + re-ranker fine-tuned on SciFact | **0.741** | 0.965 |

### French queries (nDCG@10 / Recall@100)

| Pipeline | English | French (human) | French (machine) |
| --- | --- | --- | --- |
| Direct: BM25 | 0.686 / 0.913 | 0.392 / 0.655 | 0.386 / 0.697 |
| Direct: multilingual-e5 | 0.677 / 0.925 | 0.519 / 0.862 | 0.538 / 0.861 |
| Direct: BM25 + multilingual-e5 | 0.716 / 0.948 | 0.531 / 0.859 | 0.545 / 0.898 |
| Direct: + multilingual re-ranker | 0.737 / 0.948 | 0.680 / 0.859 | 0.686 / 0.898 |
| Translate to English: BM25 + bge | 0.723 / 0.965 | 0.703 / 0.948 | 0.704 / 0.952 |
| Translate to English: + fine-tuned re-ranker | **0.744** / 0.965 | **0.721** / 0.948 | **0.724** / 0.952 |

The fine-tuned re-ranker scored 0.741 and 0.744 on English queries in two separate training runs.

## The French query set

`translations/scifact_queries_fr_human.tsv` holds the 300 French queries (`query_id`, `text`), keyed by the SciFact test query IDs. `translations/scifact_queries_fr_human.xlsx` shows them next to the English claims.

- Translated by hand by a native French speaker, in natural scientific French.
- The meaning and strength of each claim are kept exactly, including negations.
- Standard French acronyms are used when they exist (vMCJ, TAB, ERO, SMD, BPCO, IEC); otherwise the English acronym is kept.
- Typos in the English source were not copied into the French.
- Proofreading corrected 34 queries; the original wording is kept in the spreadsheet.

SciFact's own license applies to the underlying claims; see the [SciFact repository](https://github.com/allenai/scifact).

## Repository

| Path | What it does |
| --- | --- |
| `load_data.py` | Loads SciFact and the French queries |
| `evaluate.py` | nDCG@10 and Recall@100 for any result set |
| `bm25.py` | BM25 baseline |
| `hybrid.py` | Scores BM25, dense and hybrid results |
| `notebooks/02_dense_retrieval.ipynb` | Dense retrieval (Colab, GPU) |
| `notebooks/03_reranker.ipynb` | Pretrained and fine-tuned re-rankers (Colab, GPU) |
| `notebooks/04_french_experiments.ipynb` | Machine translation and all French experiments (Colab, GPU) |
| `analyse_french.py` | Human vs machine significance tests and English-overlap analysis |
| `translations/` | The French query set |

## Reproduce

```
pip install -r requirements.txt
python bm25.py
```

Then run the notebooks in order on Google Colab with a T4 GPU, put their output files in `results/`, and run:

```
python hybrid.py
python analyse_french.py
```

The `results/` folder is not tracked in Git because of its size.
