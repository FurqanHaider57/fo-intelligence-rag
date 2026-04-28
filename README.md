# Family Office Intelligence — RAG Pipeline

A RAG (Retrieval-Augmented Generation) pipeline built on 50 validated Family Office records. Ask natural language questions and get answers grounded in real data.

## Stack

| Layer | Choice | Why |
|---|---|---|
| Embeddings | OpenAI `text-embedding-3-small` | Strong performance, low cost |
| Vector Store | Pinecone (serverless) | Fast similarity search, easy setup |
| LLM | GPT-4o-mini | Accurate, cost-efficient for retrieval tasks |
| Interface | Gradio | Quick live demo with shareable public URL |
| Language | Python 3.11 | Standard for ML/data pipelines |

## Chunking Strategy

One document per Family Office record. Each record is converted into a natural language summary before embedding — readable text retrieves better than raw CSV columns. Metadata (country, FO type, AUM) is stored separately for filtered queries.

## Retrieval Approach

Similarity search, top-4 chunks returned per query. Four records gives enough context for multi-entity questions without overwhelming the LLM context window.

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/FurqanHaider57/fo-intelligence-rag.git
cd fo-intelligence-rag

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API keys
cp .env.example .env
# Edit .env and add your PINECONE_API_KEY and OPENAI_API_KEY

# 4. Add your dataset
# Place your CSV at: data/family_offices.csv

# 5. Build the index (run once)
python rag_pipeline.py build

# 6. Launch the demo
python rag_pipeline.py
```

## Example Queries

- "Which family offices are based in the UAE?"
- "Show me single-family offices managing over $1B AUM"
- "Which principals made recent private equity investments?"
- "Find family offices that recently made a key hire"

## What Works

- Natural language queries return relevant, grounded answers
- Source attribution shows which records were used
- Gradio interface generates a public URL for live demo

## What Doesn't Work / Limitations

- "Email and Phone Numbers" data is incomplete — many FO principals do not publish direct emails publicly
- "AUM figures" are estimates only — family offices do not publicly disclose exact AUM
- SEC EDGAR data covers US-based FOs only — international records rely on LinkedIn signals

## What I Would Improve

- Add hybrid search (keyword + semantic) for exact name lookups
- Add metadata filtering (query by country or FO type before semantic search)
- Replace Gradio with a cleaner custom UI
- Automate data refresh pipeline to keep signals current
