# Evaluation

- Questions: 14 (author: iliana, own, partner), each with a source doc id and a gold passage pattern
- Corpus: 50 documents, 6317 `sec600` chunks
- Answer model: gemma-4-26b-a4b-it
- Configurations: `ivf-k3` (IVF, probe 8, k=3) and `brute-k3` (exact search, k=3), same MiniLM vectors, chunk config `sec600`

## Retrieval

Passage metrics require the chunk to come from the labeled document and to contain the gold pattern. Document metrics only require the right article.

| config | n | P@1 | P@3 | P@5 | P@10 | passage MRR | doc MRR | ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ivf-k3 | 14 | 0.43 | 0.64 | 0.71 | 0.79 | 0.55 | 1.00 | 86 |
| brute-k3 | 14 | 0.43 | 0.64 | 0.71 | 0.79 | 0.55 | 1.00 | 115 |

Passage misses in the top 3 for `ivf-k3`: 5.

- 01 passage rank - (1890|1857): When was the University of Chicago founded?
- 03 passage rank 4 (own): Who founded MIT?
- 11 passage rank - (54\.5 billion): How large is Yale's endowment?
- 12 passage rank - (1\.5 billion): How much did Duke spend on research in 2024?
- 14 passage rank 7 (Thomas Jefferson): Who is considered the father of the University of Virginia?

## Answer quality

Rubric, 1 point each: the answer contains the gold pattern, it cites a chunk id, and it is supported by the retrieved chunks (or it abstains when the pattern is absent).

| config | mean rubric (0-3) | spot-check judge (0-2) |
|---|---:|---:|
| ivf-k3 | 2.29 | n/a |
| brute-k3 | 2.29 | n/a |

### Spot checks

#### ivf-k3


#### brute-k3


## Which won

**ivf-k3** won. passage MRR@10 is tied at 0.55 (recall@3 0.64 vs 0.64); mean answer rubric is essentially tied (2.29/3 vs 2.29/3); mean retrieval time 86 ms vs 115 ms. IVF matched brute force on the gold passages while searching only 8 cluster lists instead of every chunk, so the approximate index did not give up the passages this question set cares about.
