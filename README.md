# CSL7110 — Assignment 4: Clustering and PageRank

This notebook covers three classic big-data problems: clustering points in high-dimensional space, building a search engine with an inverted index, and computing PageRank on a large graph using Spark.

---

## What's inside

### Part 1 — Clustering the Spambase dataset

We have 4601 email records, each described by 58 numerical features (word frequencies, character frequencies, etc.). The goal is to pick **5 representative "center" points** that best summarize the whole dataset.

Three approaches are compared:

| Approach | What it does | Result (lower is better) |
|---|---|---|
| `kcenter(P, 5)` | Always picks the point farthest from all current centers | 206,587 |
| `kmeansPP(P, 5)` | Picks centers randomly, but biased toward far-away points | 106,054 |
| `kcenter(P,20)` → `kmeansPP(X,5)` | First compress to 20 points, then run kmeans++ on those | 851,492 |

**Takeaway:** `kmeansPP` wins because it directly tries to minimize average distance — about 49% better than `kcenter`. The two-stage compression approach backfires badly: squishing 4601 points down to just 20 throws away too much information before seeding.

---

### Part 2 — Web Search Engine (Inverted Index + TF-IDF)

We index 7 web pages about "stacks" and answer search queries like:
- *Which pages contain the word "stack"?*
- *At what positions does "function" appear in stack_cprogramming?*

**How it works:**
- Each word is mapped to a list of `(page, position)` pairs — this is the inverted index.
- Before indexing, text is cleaned: lowercased, punctuation stripped, plural forms normalized (`stacks → stack`, `functions → function`, etc.), and common stop words (`the`, `is`, `of`, …) are skipped from the index (but still counted for position tracking).
- TF-IDF scores measure how distinctive a word is for a given page.

**Results:**
- **11/11** test queries matched the expected answers exactly.
- The word `"stack"` scores **0.0** on all pages for TF-IDF — because every single page contains it, so it's not distinctive at all (IDF = log(6/6) = 0).
- `"function"` and `"data"` produce meaningful scores, with `stack_cprogramming` and `stackoverflow` ranking highest — makes sense given their code-heavy content.

---

### Part 3 — PageRank on Spark

We run the PageRank algorithm on two directed graphs using Apache Spark.

**The idea:** A page is important if many other important pages link to it. At each step, every page splits its rank equally among all pages it links to. We also add a small "teleport" chance (20%) so the surfer doesn't get stuck in loops.

**Results:**

*small.txt — 100 nodes, 950 edges:*
- Top node: **53** with score 0.035731
- Lowest node: **85** with score 0.003410

*whole.txt — 1000 nodes, 8161 edges:*
- Top node: **263** with score 0.00202029
- Lowest node: **558** with score 0.00032860
- The top node scores about **6× higher** than the bottom node.
- Rank sum = **1.000000** across all nodes — confirms the algorithm is working correctly (no rank leaking or being created).

---

## How to run

**Requirements:**
- Python 3.10+
- `numpy`
- `pyspark`
- Jupyter (via JetBrains or `jupyter notebook`)

Install dependencies:
```bash
pip install numpy pyspark jupyter
```

Open the notebook:
```bash
jupyter notebook M25DE1077_CSL7110_Assignment4.ipynb
```

Run all cells top to bottom. The data files are already in the `data/` folder:
```
data/
  Q1/spambase.data        ← 4601 email vectors
  Q2/webpages/            ← 7 web pages to index
  Q2/actions.txt          ← search queries to run
  Q2/answers.txt          ← expected query results
  Q3/small.txt            ← small graph (100 nodes)
  Q3/whole.txt            ← full graph (1000 nodes)
```

---

## File structure

```
JupyterProject1/
  M25DE1077_CSL7110_Assignment4.ipynb   ← main notebook
  data/                                  ← all datasets
  models/                                ← (reserved for saved models)
  README.md                              
```

