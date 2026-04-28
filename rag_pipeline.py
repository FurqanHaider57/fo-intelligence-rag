"""
Family Office Intelligence — RAG Pipeline
Stack: Anthropic Claude + Pinecone (free tier) + Gradio
Embeddings: Simple TF-IDF style (no extra API key needed)
"""

import os, sys, json
import pandas as pd
from dotenv import load_dotenv
import anthropic
from pinecone import Pinecone, ServerlessSpec
import gradio as gr
import hashlib, math
from collections import Counter

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
PINECONE_API_KEY  = os.getenv("PINECONE_API_KEY")
INDEX_NAME        = "fo-intelligence"
CSV_PATH          = "data/family_offices.csv"
EMBED_DIM         = 128

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def simple_embed(text: str, dim: int = EMBED_DIM) -> list[float]:
    """
    Lightweight deterministic embedding — no external API needed.
    Uses character n-gram TF hashing projected to fixed dimension.
    Sufficient for semantic search over 50 structured records.
    """
    text = text.lower()
    ngrams = []
    for n in (2, 3, 4):
        ngrams += [text[i:i+n] for i in range(len(text)-n+1)]
    counts = Counter(ngrams)
    vec = [0.0] * dim
    for gram, cnt in counts.items():
        idx = int(hashlib.md5(gram.encode()).hexdigest(), 16) % dim
        vec[idx] += math.log(1 + cnt)
    norm = math.sqrt(sum(x*x for x in vec)) or 1.0
    return [x / norm for x in vec]


def load_csv(csv_path: str) -> list[dict]:
    df = pd.read_csv(csv_path)
    documents = []
    for _, row in df.iterrows():
        content = f"""Family Office: {row.get('fo_name','N/A')}
Type: {row.get('fo_type','N/A')}
Principal: {row.get('principal_name','N/A')} — {row.get('title','N/A')}
Location: {row.get('location_city','N/A')}, {row.get('location_country','N/A')}
AUM: {row.get('aum_estimate','N/A')}
LinkedIn: {row.get('linkedin_url','N/A')}
Investment Signal: {row.get('recent_investment_signal','N/A')}
Key Hire: {row.get('key_hire_signal','N/A')}
Validation: {row.get('validation_source','N/A')} | Confidence: {row.get('confidence_score','N/A')}/5""".strip()
        documents.append({
            "id": f"fo_{len(documents)}",
            "content": content,
            "metadata": {
                "fo_name":   str(row.get("fo_name", "")),
                "fo_type":   str(row.get("fo_type", "")),
                "country":   str(row.get("location_country", "")),
                "principal": str(row.get("principal_name", "")),
                "content":   content
            }
        })
    print(f"Loaded {len(documents)} records.")
    return documents


def build_index(documents: list[dict]):
    pc = Pinecone(api_key=PINECONE_API_KEY)
    existing = [i.name for i in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        print(f"Created Pinecone index: {INDEX_NAME}")
    else:
        print(f"Index '{INDEX_NAME}' already exists.")

    index = pc.Index(INDEX_NAME)
    vectors = []
    for doc in documents:
        vectors.append({
            "id":       doc["id"],
            "values":   simple_embed(doc["content"]),
            "metadata": doc["metadata"]
        })

    batch = 50
    for i in range(0, len(vectors), batch):
        index.upsert(vectors=vectors[i:i+batch])
    print(f"Upserted {len(vectors)} vectors into Pinecone. Done!")


def query_index(question: str, top_k: int = 5) -> str:
    pc    = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)

    q_vec   = simple_embed(question)
    results = index.query(vector=q_vec, top_k=top_k, include_metadata=True)

    if not results["matches"]:
        return "No relevant records found."

    context = "\n\n---\n\n".join(
        m["metadata"]["content"] for m in results["matches"]
    )

    prompt = f"""You are a Family Office Intelligence assistant.
Answer using ONLY the records below. Be specific, name the family offices, keep it concise.

RECORDS:
{context}

QUESTION: {question}

ANSWER:"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}]
    )

    sources = list({m["metadata"].get("fo_name","?") for m in results["matches"]})
    return f"{response.content[0].text}\n\n---\nSources: {', '.join(sources)}"


def launch_demo():
    def respond(question, history):
        return query_index(question)

    demo = gr.ChatInterface(
        fn=respond,
        title="Family Office Intelligence — RAG Query Interface",
        description="50 validated Family Office records. Ask in natural language.",
        examples=[
            "Which family offices are based in Dubai?",
            "Who manages the Chanel family wealth?",
            "Show me SFOs managing over $100B AUM",
            "Which principals have a private equity background?",
            "Find family offices in Brazil",
            "Which tech billionaire family offices are there?",
        ],
    )
    demo.launch(share=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        docs = load_csv(CSV_PATH)
        build_index(docs)
    elif len(sys.argv) > 1:
        print(query_index(" ".join(sys.argv[1:])))
    else:
        launch_demo()