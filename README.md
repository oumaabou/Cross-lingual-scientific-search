# Cross-lingual scientific search: human vs machine-translated French queries

Can a French speaker find English research papers by searching in French? And do benchmarks built with machine-translated queries give a true picture of how well that works?

This project builds a search pipeline for scientific claims (BM25, dense retrieval, hybrid fusion and a fine-tuned cross-encoder re-ranker) on [SciFact](https://github.com/allenai/scifact), and introduces **300 SciFact test queries translated into French by hand by a native speaker**. It compares them with the same queries machine-translated by three systems: NLLB-200 600M, NLLB-200 1.3B and the language model Qwen2.5-7B-Instruct.

## Key findings

1. **Machine-translated queries inflate keyword-based recall.** With BM25, all three translators give higher Recall@100 than human French (NLLB-600M +0.042, NLLB-1.3B +0.045, Qwen2.5-7B +0.065, every 95% interval above zero). The gain carries into the hybrid pipelines; dense-only and translate-then-search pipelines are unaffected. After Benjamini–Hochberg correction over all 36 comparisons, three of the seven recall gains remain significant.
2. **The cause is leftover English.** Machine translation keeps 19–20% of the English query words unchanged, compared with 15% for human translation (p < 10⁻¹⁵), for example "BAT" where a French speaker writes "TAB". About half of the extra words are also ordinary French words; the rest are leaked acronyms and English-only terms.
3. **An ablation confirms it.** Removing the extra English from the machine translations erases their recall advantage, adding the same words to the human translations reproduces most of it, and removing as many other words leaves the advantage in place.
4. **Stronger translation does not fix it.** The language model keeps the most English and inflates recall the most.
5. **Top-10 quality agrees.** No translator differs from human queries in nDCG@10, and 10 of the 18 comparisons are equivalent within ±0.03.
6. **Best pipeline for French users:** translate the query to English, then re-rank with a cross-encoder fine-tuned on SciFact: nDCG@10 0.722 ± 0.003, against 0.746 ± 0.003 for English (3 seeds).
7. **The dataset is robust to proofreading:** the original and proofread translations score within 0.005 of each other everywhere.

## Results

### English queries (SciFact test, 300 claims, 5,183 abstracts)

| Method | nDCG@10 | Recall@100 |
| --- | --- | --- |
| BM25 | 0.686 | 0.913 |
| Dense: bge-small-en-v1.5 | 0.713 | 0.942 |
| Dense: multilingual-e5-small | 0.677 | 0.925 |
| Hybrid: BM25 + bge (RRF) | 0.723 | 0.965 |
| + pretrained MS MARCO re-ranker | 0.688 | 0.965 |
| + re-ranker fine-tuned on SciFact (3 seeds) | **0.746 ± 0.003** | 0.965 |

### French queries (nDCG@10 / Recall@100; machine = NLLB-600M)

| Pipeline | English | French (human) | French (machine) |
| --- | --- | --- | --- |
| Direct: BM25 | 0.686 / 0.913 | 0.392 / 0.655 | 0.386 / 0.697 |
| Direct: multilingual-e5 | 0.677 / 0.925 | 0.519 / 0.862 | 0.538 / 0.861 |
| Direct: BM25 + multilingual-e5 | 0.716 / 0.948 | 0.531 / 0.859 | 0.545 / 0.898 |
| Direct: + multilingual re-ranker | 0.737 / 0.948 | 0.680 / 0.859 | 0.686 / 0.898 |
| Translate to English: BM25 + bge | 0.723 / 0.965 | 0.703 / 0.948 | 0.704 / 0.952 |
| Translate to English: + fine-tuned re-ranker (3 seeds) | **0.746** / 0.965 | **0.722** / 0.948 | **0.727** / 0.952 |

The full table for all three translators and the pre-proofreading queries is in the paper's appendix.

## The French query set

`translations/scifact_queries_fr_human.tsv` holds the 300 French queries (`query_id`, `text`), keyed by the SciFact test query IDs. `translations/scifact_queries_fr_human.xlsx` shows them next to the English claims.

- Translated by hand by a native French speaker, in natural scientific French.
- The meaning and strength of each claim are kept exactly, including negations.
- Standard French acronyms are used when they exist (vMCJ, TAB, ERO, SMD, BPCO, IEC); otherwise the English acronym is kept.
- Typos in the English source were not copied into the French.
- Proofreading corrected 34 queries; the original wording is kept in the spreadsheet and in `translations/scifact_queries_fr_human_original.tsv`.

`translations/scifact_claims_for_second_translator.xlsx` holds a random subset of 50 English claims for an independent second translation.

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
| `notebooks/05_robustness.ipynb` | Three seeds, pre-proofreading queries, NLLB-1.3B and Qwen2.5-7B (Colab, GPU) |
| `analyse_french.py` | Human vs machine significance tests and English-overlap analysis |
| `analyse_robustness.py` | The same analysis across all translators and seeds |
| `analyse_review.py` | Multiple-comparison corrections, equivalence tests, word categories and bootstrap intervals |
| `ablation_bm25.py` | Removes or adds the leftover English words and re-runs BM25 |
| `make_figures.py` | Draws the paper's figures from the results |
| `paper/` | The paper (`main.tex` anonymous, `preprint.tex` with author) |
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
python analyse_robustness.py
python analyse_review.py
python ablation_bm25.py
python make_figures.py
```

The `results/` folder is not tracked in Git because of its size.

## Citation

If you use the French queries or code, please cite this repository (see `CITATION.cff`).

## License

The code is released under the MIT License (`LICENSE`). The French queries are translations of SciFact claims, so they follow SciFact's license, [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/); please also cite [SciFact](https://github.com/allenai/scifact).
