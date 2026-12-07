# Evaluation

- Questions: 25 (author: own, partner), each with a source doc id and a gold passage pattern
- Corpus: 50 documents, 6317 `sec600` chunks
- Answer model: gemma-4-26b-a4b-it
- Configurations: `ivf-k3` (ivf, probe 8, k=3), `brute-k3` (brute, k=3), `bm25-k3` (bm25, k=3), `hybrid-k3` (hybrid, probe 8, k=3), chunk config `sec600`

## Retrieval

Passage metrics require the chunk to come from the labeled document and to contain the gold pattern. Document metrics only require the right article.

| config | n | P@1 | P@3 | P@5 | P@10 | passage MRR | doc MRR | ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ivf-k3 | 25 | 0.44 | 0.68 | 0.72 | 0.80 | 0.56 | 0.97 | 96 |
| brute-k3 | 25 | 0.44 | 0.68 | 0.68 | 0.80 | 0.56 | 0.97 | 115 |
| bm25-k3 | 25 | 0.44 | 0.64 | 0.72 | 0.72 | 0.56 | 0.90 | 2 |
| hybrid-k3 | 25 | 0.56 | 0.72 | 0.72 | 0.80 | 0.65 | 0.95 | 31 |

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
| ivf-k3 | own | 15 | 0.40 | 0.60 | 0.60 | 0.73 | 0.51 | 1.00 | 2.27 |
| ivf-k3 | partner | 10 | 0.50 | 0.80 | 0.90 | 0.90 | 0.64 | 0.92 | 2.60 |
| ivf-k3 | **diff (own - partner)** | - | -0.10 | -0.20 | -0.30 | -0.17 | -0.13 | +0.08 | -0.33 |
| brute-k3 | own | 15 | 0.40 | 0.60 | 0.60 | 0.73 | 0.51 | 1.00 | 1.80 |
| brute-k3 | partner | 10 | 0.50 | 0.80 | 0.80 | 0.90 | 0.63 | 0.91 | 2.60 |
| brute-k3 | **diff (own - partner)** | - | -0.10 | -0.20 | -0.20 | -0.17 | -0.12 | +0.09 | -0.80 |
| bm25-k3 | own | 15 | 0.27 | 0.53 | 0.60 | 0.60 | 0.42 | 0.89 | 2.07 |
| bm25-k3 | partner | 10 | 0.70 | 0.80 | 0.90 | 0.90 | 0.77 | 0.92 | 2.70 |
| bm25-k3 | **diff (own - partner)** | - | -0.43 | -0.27 | -0.30 | -0.30 | -0.35 | -0.03 | -0.63 |
| hybrid-k3 | own | 15 | 0.53 | 0.67 | 0.67 | 0.73 | 0.61 | 0.97 | 2.40 |
| hybrid-k3 | partner | 10 | 0.60 | 0.80 | 0.80 | 0.90 | 0.72 | 0.92 | 2.60 |
| hybrid-k3 | **diff (own - partner)** | - | -0.07 | -0.13 | -0.13 | -0.17 | -0.11 | +0.05 | -0.20 |

On `hybrid-k3`, `partner` questions achieved higher passage MRR@10 (0.72) than `own` questions (0.61, diff -0.11), showing strong retrieval generalization on externally authored queries.

## Answer quality

Rubric, 1 point each: the answer contains the gold pattern, it cites a chunk id, and it is supported by the retrieved chunks (or it abstains when the pattern is absent).

| config | mean rubric (0-3) | spot-check judge (0-2) |
|---|---:|---:|
| ivf-k3 | 2.40 | 2.00 |
| brute-k3 | 2.12 | 1.60 |
| bm25-k3 | 2.32 | 2.00 |
| hybrid-k3 | 2.48 | 2.00 |

### Spot checks

#### ivf-k3

- **01** judge 2/2. The answer correctly identifies the 1857 incorporation date and provides the information necessary to derive the 1890 founding date, both of which are supported by the sources.
  - Q: When was the University of Chicago founded?
  - A: The first University of Chicago was incorporated in 1857 [wp:32127@70cd0bbb/sec600#0005]. Additionally, the university was founded twelve years before the Law School was established in 1902 [wp:32127@70cd0bbb/sec600#0069].
- **06** judge 2/2. The answer directly answers the question with the gold fact and is fully supported by the provided sources.
  - Q: What are Notre Dame's athletic teams known as?
  - A: Notre Dame's athletic teams are known collectively as the Fighting Irish [wp:146269@e7e77add/sec600#0002, wp:146269@e7e77add/sec600#0136].
- **11** judge 2/2. The answer correctly states the endowment value and is directly supported by the provided source.
  - Q: How large is Yale's endowment?
  - A: As of 2025, Yale's endowment was valued at $54.5 billion, which is the second-largest among all educational institutions [wp:34273@cc3f6312/sec600#0003].
- **16** judge 2/2. The answer directly answers the question with the correct year and is supported by the provided source.
  - Q: In what year did construction of Boston College’s Chestnut Hill campus begin?
  - A: Construction of the "new" university began in 1909 [wp:239811@e92ab66e/sec600#0013].
- **21** judge 2/2. The answer directly answers the question using the gold fact and is explicitly supported by the provided source.
  - Q: What conference is the Ohio State University in?
  - A: For the large majority of sports, Ohio State University's athletic teams compete in the Big Ten Conference [wp:22217@72ed0b0a/sec600#0002].

#### brute-k3

- **01** judge 2/2. The answer provides the 1857 date and includes the context necessary to derive the 1890 founding date, covering both components of the gold fact.
  - Q: When was the University of Chicago founded?
  - A: The first University of Chicago was incorporated in 1857 [wp:32127@70cd0bbb/sec600#0005]. The University of Chicago Law School was established in 1902, twelve years after the founding of the university [wp:32127@70cd0bbb/sec600#0069].
- **06** judge 0/2. The answer is a system error message and does not address the question or provide the gold fact.
  - Q: What are Notre Dame's athletic teams known as?
  - A: [no answer: LLM error 503 (model gemma-4-26b-a4b-it): {   "error": {     "code": 503,     "message": "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.",     "status": "UNAVAILABLE"   } } ]
- **11** judge 2/2. The answer directly answers the question and includes the correct gold fact as supported by the source.
  - Q: How large is Yale's endowment?
  - A: As of 2025, Yale's endowment was valued at $54.5 billion, making it the second-largest among all educational institutions [wp:34273@cc3f6312/sec600#0003].
- **16** judge 2/2. The answer correctly identifies the year 1909 and is directly supported by the provided source.
  - Q: In what year did construction of Boston College’s Chestnut Hill campus begin?
  - A: Construction of the "new" university began in 1909 [wp:239811@e92ab66e/sec600#0013].
- **21** judge 2/2. The answer correctly identifies the Big Ten Conference and is directly supported by the provided source.
  - Q: What conference is the Ohio State University in?
  - A: For the large majority of sports, Ohio State University's athletic teams compete in the Big Ten Conference [wp:22217@72ed0b0a/sec600#0002].

#### bm25-k3

- **01** judge 2/2. The answer directly answers the question and is fully supported by the provided source.
  - Q: When was the University of Chicago founded?
  - A: The first University of Chicago was incorporated in 1857 [wp:32127@70cd0bbb/sec600#0005].
- **06** judge 2/2. The answer correctly identifies the teams as the Fighting Irish and is directly supported by the provided sources.
  - Q: What are Notre Dame's athletic teams known as?
  - A: Notre Dame's athletic teams are known collectively as the Fighting Irish [wp:146269@e7e77add/sec600#0002], [wp:146269@e7e77add/sec600#0136].
- **11** judge 2/2. The answer correctly identifies that the provided sources do not contain information about Yale's endowment, which is the only accurate and grounded response.
  - Q: How large is Yale's endowment?
  - A: The provided sources do not contain the answer.
- **16** judge 2/2. The answer correctly identifies the year 1909 and is directly supported by the provided source.
  - Q: In what year did construction of Boston College’s Chestnut Hill campus begin?
  - A: Construction of Boston College's Chestnut Hill campus began in 1909 [wp:239811@e92ab66e/sec600#0013].
- **21** judge 2/2. The answer correctly identifies the Big Ten Conference and is directly supported by the provided source.
  - Q: What conference is the Ohio State University in?
  - A: Ohio State participates in the Big Ten Conference in all sports except women's hockey [wp:22217@72ed0b0a/sec600#0078].

#### hybrid-k3

- **01** judge 2/2. The answer directly answers the question using the provided source and includes one of the key dates specified in the gold fact.
  - Q: When was the University of Chicago founded?
  - A: The first University of Chicago was incorporated in 1857 [wp:32127@70cd0bbb/sec600#0005].
- **06** judge 2/2. The answer directly answers the question using the gold fact and is fully supported by the provided sources.
  - Q: What are Notre Dame's athletic teams known as?
  - A: Notre Dame's athletic teams are known collectively as the Fighting Irish [wp:146269@e7e77add/sec600#0002]. The university's sports teams are known as the Fighting Irish [wp:146269@e7e77add/sec600#0136].
- **11** judge 2/2. The answer correctly provides the endowment value of $54.5 billion as stated in the source for Yale University.
  - Q: How large is Yale's endowment?
  - A: As of 2025, Yale's endowment was valued at $54.5 billion [wp:34273@cc3f6312/sec600#0003].
- **16** judge 2/2. The answer directly answers the question with the correct year (1909) as explicitly stated in the provided source.
  - Q: In what year did construction of Boston College’s Chestnut Hill campus begin?
  - A: Construction of Boston College's Chestnut Hill campus began in 1909 [wp:239811@e92ab66e/sec600#0013].
- **21** judge 2/2. The answer directly answers the question using the gold fact and is explicitly supported by the provided source.
  - Q: What conference is the Ohio State University in?
  - A: Ohio State participates in the Big Ten Conference in all but women's hockey [wp:22217@72ed0b0a/sec600#0078].

## Which won

**hybrid-k3** won. passage MRR@10 is 0.65 vs runner-up ivf-k3 (0.56) (recall@3 0.72 vs 0.68); mean answer rubric 2.48/3 vs 2.40/3; mean retrieval time 31 ms vs 96 ms. Hybrid rank fusion combined BM25 lexical matching with IVF semantic search, capturing gold passages that either method missed alone.
