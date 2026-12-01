# College RAG (`newrag/`)

A retrieval-augmented generation (RAG) system that answers questions about US
colleges using their Wikipedia articles, with a citation for every fact.

It downloads the articles, splits them into section-based chunks, embeds the
chunks, and stores everything in DuckDB. At query time it finds the most
relevant chunks with an IVF vector index (from Lab 9) and asks an LLM to
answer from those chunks only.

```
 colleges.txt
     │
     ▼
 pull_wikipedia.py ──► data/<College>.json        (one file per college)
     │
     ▼
 rag/ingest.py     ──► documents, chunks tables     ┐
 rag/embed.py      ──► embeddings table             │  all in
 rag/index.py      ──► IVF index tables             │  college_rag.duckdb
     │                                              ┘
     ▼
 rag/ask.py        question ─► top-k chunks ─► prompt ─► LLM ─► cited answer
 rag/evaluate.py   eval_questions.csv ─► recall@k, MRR, passage hits
 rag/bench.py      IVF vs. brute force: recall vs. speed
```

---

## Setup

Python 3.9 or newer.

```bash
pip install requests beautifulsoup4 duckdb sentence-transformers
```

| Package | Used for |
|---|---|
| `requests`, `beautifulsoup4` | Downloading the articles (`pull_wikipedia.py` only) |
| `duckdb` | The database that holds documents, chunks, vectors, the index and results |
| `sentence-transformers` | The MiniLM embedding model (downloads about 90 MB the first time) |

**LLM key (optional).** Create `rag/secrets_local.py` containing
`LLM_API_KEY = "..."`, or set the `LLM_API_KEY` environment variable. The
default model is Gemma on the Gemini API. To use an OpenAI-compatible endpoint
instead, set `LLM_PROVIDER=openai`, `LLM_BASE_URL=...` and `LLM_MODEL=...`.
**Without a key, everything still runs:** `ask.py` prints the prompt it would
have sent (echo mode).

> ⚠️ Keep `secrets_local.py` out of git. See [Notes](#notes--known-issues).

---

## Running it (in order)

The download step runs from `newrag/`. **Every other command runs from inside
`newrag/rag/`**, because the scripts import each other by file name.

```bash
# 1. Download the articles into newrag/data/  (skip if data/ is already filled)
cd newrag
python pull_wikipedia.py --titles colleges.txt

# 2–4. Build the database (each step is safe to re-run; it only does missing work)
cd rag
python3 ingest.py      # data/*.json -> documents + chunks (600-char section chunks)
python3 embed.py       # chunks -> MiniLM vectors (a few minutes on a laptop CPU)
python3 index.py       # vectors -> IVF index (k-means, saved in DuckDB)

# 5. Ask questions
python3 ask.py "When was the University of Chicago founded?"
python3 ask.py                      # interactive mode: loads once, best for a demo
python3 ask.py --retrieve-only "Who founded MIT?"     # show chunks, no LLM
python3 ask.py --retriever bm25 "Who founded MIT?"    # keyword baseline

# 6. Measure
python3 evaluate.py                 # IVF (the product)
python3 evaluate.py --retriever brute
python3 evaluate.py --retriever bm25
python3 bench.py --build 32 64 216  # recall-vs-speed table for several IVF sizes
```

Files and folders created along the way (none of them are in git):

| Path | Made by |
|---|---|
| `newrag/data/*.json` | `pull_wikipedia.py` |
| `newrag/college_rag.duckdb` | the first script that opens the database (set `RAG_DB` to use another file) |
| `newrag/milestone_examples.md` | `milestone.py` |
| `newrag/rag/chunks.jsonl` | `chunker.py` when run by itself (for inspection only) |

---

## What each file does

### `newrag/`

| File | What it does |
|---|---|
| `colleges.txt` | The input list: 59 Wikipedia URLs, one college per line. Edit this to change the corpus. |
| `pull_wikipedia.py` | Downloads each article from the Wikipedia API and saves it as `data/<Title>.json`. Each file holds the plain text (with `== Section ==` headings), revision id, URL, Wikidata id and the infobox (the grey side box) parsed into label/value pairs. It skips colleges it has already saved, so an interrupted run picks up where it stopped. `--sparql --limit N` pulls a random sample of US universities from Wikidata instead. |

### `newrag/rag/`: the pipeline

| File | Stage | What it does |
|---|---|---|
| `schema.sql` | – | Defines every DuckDB table (see [Database tables](#database-tables)). Runs on every connection; `IF NOT EXISTS` makes that safe. |
| `db.py` | – | `connect()`: opens `../college_rag.duckdb` and applies `schema.sql`. Every other script uses it. |
| `chunker.py` | 1 | Splits one article into chunks. Chunks never cross a section boundary and are at most 600 characters, **including** a heading line such as `Yale University — History > Founding` that names the college and section. Long sections split at paragraphs, then sentences, then spaces. Reference sections (References, External links, See also…) are dropped. `ingest.py` imports it; run it by itself only to write `chunks.jsonl` and print chunk statistics. |
| `ingest.py` | 1 | Loads `data/*.json` into `documents` and chunks each one into `chunks`. Chunk ids look like `wp:32127@1a2b3c4d/sec600#0007` (doc, text version, chunking config, position), so an id can never point at different text. `--max-chars 400` adds a second chunking config next to the first one. |
| `embed.py` | 2 | Embeds every chunk that has no vector yet for the chosen model and stores it in `embeddings`. `--model multi-qa` adds a second model for comparison. |
| `microvector.py` | 3 | Lab 9's reference code, **unchanged**: `BruteForceIndex` (exact search), `IVFIndex` (k-means clusters, search only the nearest `probe` clusters), `recall_at_k`. |
| `index.py` | 3 | Builds an `IVFIndex` over the stored vectors (about √n clusters by default) and saves the centroids and cluster assignments to DuckDB. `load_ivf()` rebuilds the index from those rows in seconds instead of re-running k-means. |
| `rag.py` | 4–5 | The core library. **Embedders:** MiniLM (default), multi-qa MiniLM, and the lab's hashed bag-of-words baseline. **Retrieval:** `VectorRetriever` (IVF or brute force) and `fetch_chunks()`, which joins chunks to documents so each hit has a title and URL. **Generation:** `build_prompt()` (one `[chunk_id] heading: text` line per source, with an instruction to cite them) and `call_llm()` (Gemini or OpenAI-compatible, with retries). `answer()` ties these together. |
| `keyword_search.py` | 4 | `BM25Retriever`: a keyword-search baseline with no vectors, built as an inverted index in memory. The docstring records how it beat the earlier TF-IDF versions. |
| `ask.py` | 5 | Command-line front end. Prints the answer with `[chunk_id]` citations, then each cited chunk's college, section, URL and score. |
| `eval_questions.csv` | 6 | 15 labeled questions: question, the correct `doc_id`(s), an optional regex the answering passage must contain, author, and own/partner team. |
| `evaluate.py` | 6 | Runs every question through a retriever and reports recall@1/3/5/10, MRR@10, passage@3 and passage MRR. Passage scores count a hit only when the chunk comes from the right college **and** contains the answer. It prints the misses and saves per-question results to `eval_results`. |
| `bench.py` | 6 | Speed vs. accuracy: for each saved IVF build and each probe value (1–32), measures queries per second, dot products per query, and recall@k against brute force. Saves to `bench_results`. |
| `milestone.py` | – | One-off script for the Nov 12 retrieval milestone. Runs five example questions and writes their chunks and answers to `../milestone_examples.md`. |

### Database tables

| Table | One row per |
|---|---|
| `documents` | Wikipedia article (full text kept, so re-chunking never needs the JSON files) |
| `chunks` | chunk, tagged with its chunking config (`sec600`, `sec400`, …) |
| `embeddings` | (chunk, model) pair, holding the vector |
| `eval_questions` | evaluation question (reloaded from the CSV on every evaluation run) |
| `index_builds`, `ivf_centroids`, `ivf_assignments` | a saved IVF index: build info, cluster centers, and which cluster each chunk belongs to |
| `eval_results` | (evaluation run, question): what was retrieved and the rank of the first correct hit |
| `bench_results` | (benchmark run, IVF setting): recall, queries per second, comparisons |

---

## What can be deleted from the repo

`newrag/` doesn't use anything outside its own folder. Everything else in the
repo is an older version of the project or a scratch file. Deleting the items
below cuts the repo from about 24 MB to about 0.4 MB.

**Safe to delete:**

| Path (from the repo root) | Why |
|---|---|
| `test/` (8.7 MB) | An older copy of `rag/`. `chunker.py`, `microvector.py`, `evaluate.py` and `chunks.jsonl` are byte-for-byte identical to the ones in `rag/`. `bruh.txt` is random keyboard text. |
| `rag/` (8.7 MB) | The first version of the pipeline, which kept everything in memory with no database. `newrag/rag/` replaced it. Its 15 evaluation questions were all copied into `newrag/rag/eval_questions.csv`, so nothing is lost. |
| `pull_wikipedia.py` | Older downloader. It writes one `documents.jsonl` file and doesn't save the infobox. Replaced by `newrag/pull_wikipedia.py`. |
| `colleges.txt` | Has 52 of the 59 colleges in `newrag/colleges.txt`. |
| `schema.sql` | Early 4-table draft. `newrag/rag/schema.sql` replaced it. |
| `newrag/no.txt` | Random keyboard text. |
| `newrag/rag/rag.txt` | Random keyboard text. |
| `newrag/rag/chunks.jsonl` (5.7 MB) | Debug output that `chunker.py` writes when run by itself. Nothing reads it, and running `python3 chunker.py` regenerates it. |

**Your call:**

| Path | Notes |
|---|---|
| `newrag/rag/milestone.py` | Only needed for the Nov 12 milestone. Keep it if you want to be able to reproduce that hand-in. |
| `README.md` (root) | It only contains the title. Keep it and point it to `newrag/`, or move this README to the root. |

**Keep:** everything else in `newrag/`.

To delete everything in the "Safe to delete" table at once, run this from the repo root
(check with your teammates first, since it's a shared repo):

```bash
git rm -r test rag pull_wikipedia.py colleges.txt schema.sql \
          newrag/no.txt newrag/rag/rag.txt newrag/rag/chunks.jsonl
git commit -m "Remove superseded pipeline versions and scratch files"
```

---

## Notes / known issues

- **There is no `.gitignore`.** `rag.py` says `secrets_local.py` is kept out
  of git, but nothing currently does that. Add a `.gitignore` before anyone
  creates the key file:
  ```
  newrag/rag/secrets_local.py
  newrag/data/
  newrag/college_rag.duckdb*
  newrag/rag/chunks.jsonl
  __pycache__/
  ```
- **`eval_questions.csv` has an empty `author` column.** `evaluate.py` warns
  about this because the assignment requires every question to be written by
  a named team member who read the article. Fill in the column.
- The `rag.py` docstring refers to `keyword.py`; the file is `keyword_search.py`.
- `microvector.py` mentions `test_vector.py` and `measure_recall.py`. Those
  are Lab 9 files and are not part of this repo.
- **"Database is locked"** means another script still has
  `college_rag.duckdb` open. DuckDB allows only one writing process at a time.

Wikipedia text is licensed CC BY-SA 4.0.
