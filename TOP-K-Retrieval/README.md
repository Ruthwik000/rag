# 🔝 Top-K Retrieval

> **Level:** Intermediate · **Builds on:** `basic+realllm` · **Focus:** Multi-chunk retrieval

## What This Project Does

Instead of retrieving just the **single best chunk**, this project retrieves the **top K most relevant chunks** and combines them into a richer context for the LLM. This leads to more complete, accurate answers.

## Why Top-K Matters

| Single Retrieval | Top-K Retrieval |
|---|---|
| Only 1 chunk sent to LLM | K chunks sent to LLM |
| May miss important context | Captures context from multiple relevant sections |
| Simple but limited | More robust and accurate |

## Concepts Covered

| Concept | Description |
|---|---|
| **Top-K Selection** | Using `np.argsort()` to rank all chunks by similarity and pick the top K |
| **Context Aggregation** | Joining multiple chunks into a single context string |
| **Relevance Ranking** | Understanding that similarity scores create a ranked list of results |
| **Retrieval vs. Generation** | Embeddings retrieve; the LLM generates — each has a distinct role |

## How It Works

```
Text → Chunk → Embed all chunks
                    ↓
Query → Embed → Score all chunks → Sort by similarity
                    ↓
          Pick top K chunks → Join into context
                    ↓
         Build prompt → Send to Gemini → Answer
```

## Key Code

```python
scores = [cosine_similarity(query_embedding, emb) for emb in chunk_embeddings]
k = 3  # retrieve top 3 chunks

top_k_indices = np.argsort(scores)[-k:][::-1]  # indices of top K
top_k_chunks = [chunks[i] for i in top_k_indices]
context = "\n\n".join(top_k_chunks)
```

## Files

| File | Purpose |
|---|---|
| `main.ipynb` | Full pipeline with top-K retrieval and Gemini LLM |

## Prerequisites

```bash
pip install sentence-transformers numpy google-genai
```

## Key Takeaway

> **More context = better answers.** Retrieving multiple relevant chunks gives the LLM a broader view, leading to more grounded, complete responses with fewer hallucinations.
