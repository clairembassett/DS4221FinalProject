Make virtual environment 
    * python3 -m venv .venv 
    * source .venv/bin/activate 
    * pip install ... 

Step 1. run pull_wikipedia.py -> python3 pull_wikipedia.py --titles colleges.txt
    * pulls data for 58 schools on our colleges.txt list off of their Wikipedia pages 

~~in rag/ 

Step 2. run ingest.py 
    * pulls functions from chunker.py to split 
    * add documents and chunks to duckdb tables 

Step 3. run embed.py 
    * embeds the chunks into vectors using sentence transformer model/package
    * runs in batch sizes of 512 (~14 batches total)

Step 4. run index.py
    * creates vector index using microvector.py 

Step 5. run ask.py

Step 6. run evaluate.py 

