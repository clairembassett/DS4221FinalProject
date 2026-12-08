# DS4221FinalProject

This project was completed for UVA's DS4221 final project by Claire, Iliana, and Zoe. Our goal was to build a RAG system that answers questions about the top 50 colleges in the United States, so prospective students and curious readers can get clear, sourced answers in one place. It first retrieves the passages most relevant to a question and then writes its answer from those passages, so every answer is grounded in real source text. 

Files: 
- colleges.txt: list of top 50 US colleges according to US News
- pull_wikipedia.py: downloads each article from the Wikipedia API and saves it to the data folder
- ingest.py: loads the data json files into documents table and chunks each one into chunks table
- embed.py: embeds every chunk that has no vector yet using the chosen model and stores it in embedding
- index.py: builds the index over the stored vectors and saves the centroids and cluster assignments to DuckDB.
- evaluate.py: report retrieval quality, answer quality, and compares different model configurations
- performance.py: calculates performance metrics such as index build time, queries per second, recall-vs-speed tradeoff 
