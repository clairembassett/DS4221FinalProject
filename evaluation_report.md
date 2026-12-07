# Evaluation

- Questions: 25 (author: own, partner), each with a source doc id and a gold passage pattern
- Corpus: 50 documents, 6317 `sec600` chunks
- Answer model: not called
- Configurations: `ivf-k3` (ivf, probe 8, k=3), `brute-k3` (brute, k=3), `bm25-k3` (bm25, k=3), `hybrid-k3` (hybrid, probe 8, k=3), chunk config `sec600`

## Retrieval

Passage metrics require the chunk to come from the labeled document and to contain the gold pattern. Document metrics only require the right article.

| config | n | P@1 | P@3 | P@5 | P@10 | passage MRR | doc MRR | ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ivf-k3 | 25 | 0.44 | 0.68 | 0.72 | 0.80 | 0.56 | 0.97 | 115 |
| brute-k3 | 25 | 0.44 | 0.68 | 0.68 | 0.80 | 0.56 | 0.97 | 156 |
| bm25-k3 | 25 | 0.44 | 0.64 | 0.72 | 0.72 | 0.56 | 0.90 | 2 |
| hybrid-k3 | 25 | 0.56 | 0.72 | 0.72 | 0.80 | 0.65 | 0.95 | 36 |

Passage misses in the top 3 for `ivf-k3`: 8.

- 01 [own] passage rank - (1890|1857): When was the University of Chicago founded?
- 03 [own] passage rank 6 (Rogers): Who founded MIT?
- 11 [own] passage rank - (54\.5 billion): How large is Yale's endowment?
- 12 [own] passage rank - (1\.5 billion): How much did Duke spend on research in 2024?
- 14 [own] passage rank 7 (Thomas Jefferson): Who is considered the father of the University of Virginia?
- 17 [partner] passage rank 5 (Georgetown University): What university was the nation's first federally chartered university?
- 20 [partner] passage rank - (University of California - Davis): Which University of California campus began in 1907 as a Hatch Act-funded agricultural experiment station?
- 25 [own] passage rank - (12708): What is the total number of faculty and students at Wakeforest University?

## Own vs. Partner Question Comparison

Compares retrieval and answer performance on `own` questions (`n=15`) versus `partner` questions (`n=10`) across each retriever configuration.

| config | author | n | P@1 | P@3 | P@5 | P@10 | passage MRR | doc MRR | mean rubric (0-3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ivf-k3 | own | 15 | 0.40 | 0.60 | 0.60 | 0.73 | 0.51 | 1.00 | n/a |
| ivf-k3 | partner | 10 | 0.50 | 0.80 | 0.90 | 0.90 | 0.64 | 0.92 | n/a |
| ivf-k3 | **diff (own - partner)** | - | -0.10 | -0.20 | -0.30 | -0.17 | -0.13 | +0.08 | n/a |
| brute-k3 | own | 15 | 0.40 | 0.60 | 0.60 | 0.73 | 0.51 | 1.00 | n/a |
| brute-k3 | partner | 10 | 0.50 | 0.80 | 0.80 | 0.90 | 0.63 | 0.91 | n/a |
| brute-k3 | **diff (own - partner)** | - | -0.10 | -0.20 | -0.20 | -0.17 | -0.12 | +0.09 | n/a |
| bm25-k3 | own | 15 | 0.27 | 0.53 | 0.60 | 0.60 | 0.42 | 0.89 | n/a |
| bm25-k3 | partner | 10 | 0.70 | 0.80 | 0.90 | 0.90 | 0.77 | 0.92 | n/a |
| bm25-k3 | **diff (own - partner)** | - | -0.43 | -0.27 | -0.30 | -0.30 | -0.35 | -0.03 | n/a |
| hybrid-k3 | own | 15 | 0.53 | 0.67 | 0.67 | 0.73 | 0.61 | 0.97 | n/a |
| hybrid-k3 | partner | 10 | 0.60 | 0.80 | 0.80 | 0.90 | 0.72 | 0.92 | n/a |
| hybrid-k3 | **diff (own - partner)** | - | -0.07 | -0.13 | -0.13 | -0.17 | -0.11 | +0.05 | n/a |

On `hybrid-k3`, `partner` questions achieved higher passage MRR@10 (0.72) than `own` questions (0.61, diff -0.11), showing strong retrieval generalization on externally authored queries.

## Answer quality

No answers were generated (`--no-llm` or no API key). The rubric and judge were skipped.
## Which won

**hybrid-k3** won. passage MRR@10 is 0.65 vs runner-up bm25-k3 (0.56) (recall@3 0.72 vs 0.64); mean retrieval time 36 ms vs 2 ms. Hybrid rank fusion combined BM25 lexical matching with IVF semantic search, capturing gold passages that either method missed alone.
