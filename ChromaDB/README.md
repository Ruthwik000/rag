# 🗃️ ChromaDB — Vector Database for RAG

> **Level:** Intermediate · **Builds on:** `basic+realllm` · **New concept:** Vector Database

## What This Project Does

This project replaces the manual cosine similarity search with **ChromaDB**, an open-source vector database purpose-built for AI applications. Instead of writing your own similarity search, ChromaDB handles storage, indexing, and querying of embeddings automatically.

## Why Use a Vector Database?

| Manual Approach (basic-rag) | ChromaDB |
|---|---|
| Store embeddings in a NumPy array | Store in a persistent, queryable database |
| Write your own cosine similarity | Built-in similarity search |
| Doesn't scale to large datasets | Handles thousands/millions of vectors |
| Lost when script ends | Persistent storage across sessions |
| No metadata support | Attach metadata to each document |

## Concepts Covered

| Concept | Description |
|---|---|
| **Vector Database** | A database optimized for storing and querying high-dimensional vectors |
| **Collections** | ChromaDB's equivalent of a "table" — a named group of embeddings |
| **`collection.add()`** | Storing documents, embeddings, and IDs together |
| **`collection.query()`** | Retrieving the top-N most similar documents to a query |
| **Top-K Retrieval** | Getting multiple relevant results instead of just the single best match |

## How It Works

```
Text → Chunk → Embed → Store in ChromaDB Collection
                                    ↓
Query → Embed → collection.query(n_results=2) → Top matches
                                    ↓
                    Build prompt → Send to Gemini → Answer
```

## Key Code

```python
import chromadb

# Create client and collection
client = chromadb.Client()
collection = client.get_or_create_collection(name="my_rag_db")

# Store chunks with embeddings
collection.add(
    documents=chunks,
    embeddings=embeddings.tolist(),
    ids=[str(i) for i in range(len(chunks))]
)

# Query — returns the top 2 most similar chunks
results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=2
)
```

## Files

| File | Purpose |
|---|---|
| `main.ipynb` | Full pipeline using ChromaDB for storage and retrieval |

## Prerequisites

```bash
pip install chromadb sentence-transformers numpy google-genai
```

## Key Takeaway

> **Vector databases replace your hand-written search.** ChromaDB gives you persistent, scalable, metadata-aware vector storage with a simple API. It's the standard approach for production RAG.
