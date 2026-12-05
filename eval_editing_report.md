# Evaluation

- Questions: 28 (author: team), each with a source doc id and a gold passage pattern
- Corpus: 50 documents, 6317 `sec600` chunks
- Answer model: gemma-4-26b-a4b-it
- Configurations: `ivf-k3` (IVF, probe 8, k=3) and `brute-k3` (exact search, k=3), same MiniLM vectors, chunk config `sec600`

## Retrieval

Passage metrics require the chunk to come from the labeled document and to contain the gold pattern. Document metrics only require the right article.

| config | n | P@1 | P@3 | P@5 | P@10 | passage MRR | doc MRR | ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ivf-k3 | 28 | 0.54 | 0.75 | 0.79 | 0.86 | 0.64 | 0.89 | 40 |
| brute-k3 | 28 | 0.54 | 0.75 | 0.79 | 0.86 | 0.64 | 0.89 | 112 |

Passage misses in the top 3 for `ivf-k3`: 7.

- ed-01 passage rank 4 (1890): When was the University of Chicago founded?
- ed-03 passage rank 6 (Rogers): Who founded MIT?
- ed-18 passage rank 7 (Thomas Jefferson): Who is considered the father of the University of Virginia?
- ed-23 passage rank - (1872): When was Virginia Tech founded?
- ed-24 passage rank - (1869): When was Purdue University founded?
- ed-25 passage rank - (1693): When was the College of William & Mary founded?
- ed-28 passage rank - (South Bend): In which city is Notre Dame?

## Answer quality

Rubric, 1 point each: the answer contains the gold pattern, it cites a chunk id, and it is supported by the retrieved chunks (or it abstains when the pattern is absent).

| config | mean rubric (0-3) | spot-check judge (0-2) |
|---|---:|---:|
| ivf-k3 | 2.39 | 1.83 |
| brute-k3 | 2.39 | 1.50 |

### Spot checks

#### ivf-k3

- **ed-01** judge 1/2. The answer provides the necessary information to calculate the founding year of 1890 but does not explicitly state the number itself.
  - Q: When was the University of Chicago founded?
  - A: The first University of Chicago was incorporated in 1857 [wp:32127@70cd0bbb/sec600#0005]. Additionally, the University of Chicago Law School was established in 1902, twelve years after the founding of the university [wp:32127@70cd0bbb/sec600#0069].
- **ed-06** judge 2/2. The answer correctly states the gold fact and is directly supported by the provided sources.
  - Q: What are Notre Dame's athletic teams known as?
  - A: Notre Dame's athletic teams are known collectively as the Fighting Irish [wp:146269@e7e77add/sec600#0002, wp:146269@e7e77add/sec600#0136].
- **ed-11** judge 2/2. The answer includes the gold fact "Rockefeller" and is fully supported by the provided sources.
  - Q: Who donated money to found the new University of Chicago in 1890?
  - A: The new University of Chicago was incorporated using $400,000 donated to the American Baptist Education Society (ABES) and a $600,000 donation from Standard Oil co-founder John D. Rockefeller [wp:32127@70cd0bbb/sec600#0007].
- **ed-16** judge 2/2. The answer includes the gold fact and is directly supported by the provided source.
  - Q: When was Caltech founded?
  - A: Throop began in 1891 [wp:5786@d9d2f608/sec600#0001] and the college assumed its present name in 1920 [wp:5786@d9d2f608/sec600#0001].
- **ed-21** judge 2/2. The answer correctly states the gold fact 1789 and is directly supported by the provided source.
  - Q: When was UNC Chapel Hill founded?
  - A: The university was chartered in 1789 and began enrolling students in 1795 [wp:89510@384e4081/sec600#0000].
- **ed-26** judge 2/2. The answer correctly identifies Cambridge and is directly supported by the provided source.
  - Q: In which city is MIT?
  - A: MIT is located in Cambridge, Massachusetts [wp:18879@5e30735e/sec600#0000].

#### brute-k3

- **ed-01** judge 1/2. The answer provides the founding date of the first university and the information needed to derive the gold fact, but it does not explicitly state the year 1890.
  - Q: When was the University of Chicago founded?
  - A: The first University of Chicago was incorporated in 1857 [wp:32127@70cd0bbb/sec600#0005]. Additionally, the University of Chicago Law School was established in 1902, twelve years after the founding of the university [wp:32127@70cd0bbb/sec600#0069].
- **ed-06** judge 0/2. The answer is a technical error message and does not contain the requested information.
  - Q: What are Notre Dame's athletic teams known as?
  - A: [no answer: LLM error 503 (model gemma-4-26b-a4b-it): {   "error": {     "code": 503,     "message": "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.",     "status": "UNAVAILABLE"   } } ]
- **ed-11** judge 2/2. The answer explicitly mentions John D. Rockefeller and correctly identifies his donation as supported by the provided source.
  - Q: Who donated money to found the new University of Chicago in 1890?
  - A: The new University of Chicago was incorporated in 1890 using $400,000 donated to the American Baptist Education Society (ABES) [wp:32127@70cd0bbb/sec600#0007]. This was supplemented by a $600,000 donation from Standard Oil co-founder John D. Rockefeller and land donated by Marsha…
- **ed-16** judge 2/2. The answer includes the gold fact (1891) and correctly references the source information regarding the institution's history.
  - Q: When was Caltech founded?
  - A: The provided sources do not explicitly state when Caltech was founded, but they note that Throop was in 1891 [wp:5786@d9d2f608/sec600#0001] and the college assumed its present name in 1920 [wp:5786@d9d2f608/sec600#0001].
- **ed-21** judge 2/2. The answer correctly states the gold fact of 1789 and is directly supported by the provided source.
  - Q: When was UNC Chapel Hill founded?
  - A: UNC Chapel Hill was chartered in 1789 and began enrolling students in 1795 [wp:89510@384e4081/sec600#0000].
- **ed-26** judge 2/2. The answer includes the gold fact "Cambridge" and is directly supported by the provided source.
  - Q: In which city is MIT?
  - A: MIT is located in Cambridge, Massachusetts, United States [wp:18879@5e30735e/sec600#0000].

## Which won

**ivf-k3** won. passage MRR@10 is tied at 0.64 (recall@3 0.75 vs 0.75); mean answer rubric is essentially tied (2.39/3 vs 2.39/3); mean retrieval time 40 ms vs 112 ms. IVF matched brute force on the gold passages while searching only 8 cluster lists instead of every chunk, so the approximate index did not give up the passages this question set cares about.
