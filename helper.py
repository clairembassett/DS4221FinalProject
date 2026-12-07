# from db import connect
# from rag import DEFAULT_CONFIG, DEFAULT_PROBE, fetch_chunks, make_retriever

# con = connect("colleges.duckdb")
# question = "In what year was the College of William and Mary founded?"

# retriever = make_retriever(con, "bm25", "minilm", DEFAULT_CONFIG, None)
# hits = retriever.search(question, 10)   # returns list of (score, chunk_id)
# ids = [cid for _, cid in hits]
# chunks = fetch_chunks(con, ids)

# for rank, (score, cid) in enumerate(hits, start=1):
#     c = chunks[cid]
#     print(f"#{rank} (score={score:.3f}) doc_id={c[\"doc_id\"]} | {c[\"heading\"]}")
#     print("  ", c["text"][:200].replace("\n", " "), "\n")

import duckdb
con = duckdb.connect("colleges.duckdb")
rows = con.execute("""
    SELECT doc_id, chunk_id, heading, text
    FROM chunks
    WHERE text ILIKE ? AND text ILIKE ?
    LIMIT 5
""", ["%Tufts%", "%1852%"]).fetchall()

for doc_id, chunk_id, heading, text in rows:
    print(f"doc_id: {doc_id} | chunk_id: {chunk_id} | heading: {heading}")
    print("  ", text[:300].replace("\n", " "), "\n")
