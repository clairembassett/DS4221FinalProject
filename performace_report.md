# ANN Index Benchmark: Build Time, QPS & Recall-vs-Speed

- Model: `sentence-transformers/all-MiniLM-L6-v2`, chunk config: `sec600`, top-`k`: `10`
- Queries: 25 (query embedding 609 ms each, excluded from index QPS)
- Chosen ANN probe setting: `DEFAULT_PROBE = 8`

## 1. Index Build Time

| IVF list count (`L`) | build time (s) |
|---:|---:|
| 79 | 60.72s |

## 2. Queries Per Second (QPS) & Recall-vs-Speed Tradeoff

| index | probe | recall@10 | QPS | speedup vs brute | dots/query |
|---|---:|---:|---:|---:|---:|
| brute | - | 1.00 | 7.5 | 1.0x | 6317 |
| IVF L=79 (built in 61s) | 1 | 0.71 | 282.4 | 37.7x | 177 |
| IVF L=79 (built in 61s) | 2 | 0.78 | 184.5 | 24.7x | 261 |
| IVF L=79 (built in 61s) | 4 | 0.90 | 110.8 | 14.8x | 420 |
| IVF L=79 (built in 61s) | 8 | 0.95 | 66.9 | 8.9x | 738 |
| IVF L=79 (built in 61s) | 16 | 0.98 | 34.5 | 4.6x | 1418 |
| IVF L=79 (built in 61s) | 32 | 1.00 | 17.3 | 2.3x | 2804 |

## 3. Summary of Chosen ANN Setting

- **Chosen setting:** `IVF L=79 (built in 61s)` at `probe=8` achieves **0.95 recall@10** of exact brute-force results at **66.9 QPS** (**8.9x** faster than brute force, reducing comparisons from 6317 to 738 dot products/query).
