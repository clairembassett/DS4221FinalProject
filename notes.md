## Make virtual environment 
    - python3 -m venv .venv 
    - source .venv/bin/activate 
    - pip install ... 


## Steps to run 
Step 1. python3 pull_wikipedia.py --titles colleges.txt
    
    - pulls data for 58 schools on our colleges.txt list off of their Wikipedia pages 


Step 2. python3 ingest.py 
    
    - pulls functions from chunker.py to split 
    
    - add documents and chunks to duckdb tables with connection through db.py 

Step 3. python3 embed.py 
    
    - embeds the chunks into vectors using sentence transformer model/package
    
    - runs in batch sizes of 512 (~14 batches total)

Step 4. python3 index.py
    
    - creates vector index using microvector.py 

Step 5. python3 ask.py
    
    - ask specific questions to llm 

Step 6. python3 evaluate.py 

    - reports retrieval quality using recall@k and MRR, answer quality using LLM-judge and spot checks, and compares different model configurations 
    - outputs to evaluation_report.md 

Step 6. python3 performance.py

    - calculates performance metrics such as index build time, queries per second, and recall-vs-speed tradeoff 
    - outputs to performance_report.md 
