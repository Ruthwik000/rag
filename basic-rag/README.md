# 📦 Basic RAG — From Scratch

> **Level:** Beginner · **No LLM Required** · Pure retrieval only

## What This Project Does

This is the **starting point** of the entire RAG learning journey. It implements the simplest possible Retrieval-Augmented Generation pipeline **from scratch** — no frameworks, no databases, no LLM. Just raw Python, embeddings, and cosine similarity.

Given a text file (`data.txt`), it:
1. **Chunks** the text by paragraphs
2. **Embeds** each chunk into a 384-dimensional vector using `all-MiniLM-L6-v2`
3. **Retrieves** the most relevant chunk for a given query using cosine similarity

## Concepts Covered

| Concept | Description |
|---|---|
| **Text Chunking** | Splitting raw text into smaller, meaningful pieces (by paragraph) |
| **Sentence Embeddings** | Converting text into numerical vectors that capture semantic meaning |
| **Cosine Similarity** | Measuring how "close" two vectors are in meaning (not just keywords) |
| **Semantic Search** | Finding relevant content based on meaning rather than exact word matches |

## How It Works

```
data.txt → Split into chunks → Embed each chunk
                                        ↓
Query → Embed query → Cosine similarity against all chunks → Best match
```

## Key Code Walkthrough

```python
# 1. Load and chunk text
with open("data.txt", "r") as f:
    text = f.read()
chunks = text.split("\n\n")  # split by paragraphs

# 2. Generate embeddings
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = model.encode(chunks)

# 3. Retrieve best match
query = "What is supervised learning?"
query_embedding = model.encode([query])[0]
scores = [cosine_similarity(query_embedding, emb) for emb in chunk_embeddings]
best_chunk = chunks[np.argmax(scores)]
```

## Files

| File | Purpose |
|---|---|
| `main.ipynb` | Jupyter notebook with the complete pipeline |
| `data.txt` | Sample text data about machine learning |

## Prerequisites

```bash
pip install sentence-transformers numpy
```

## Key Takeaway

> **RAG retrieval is just semantic search.** You convert text and queries into vectors, then find the closest match. No magic — just math.
