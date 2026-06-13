# 📄 PDF-Based RAG

> **Level:** Intermediate · **Builds on:** `ChromaDB` · **New concept:** Real document ingestion

## What This Project Does

This project moves from toy text files to **real PDF documents**. It extracts text from a PDF (the Deep Learning textbook by Goodfellow et al.), chunks it with overlapping windows, stores embeddings in ChromaDB, and answers questions using Gemini.

## What's New

| Previous Projects | This Project |
|---|---|
| Small `data.txt` with a few sentences | Full PDF book (~3,800 chunks) |
| Simple paragraph splitting | Sliding window chunking with overlap |
| Minimal data | Real-world document at scale |

## Concepts Covered

| Concept | Description |
|---|---|
| **PDF Text Extraction** | Using `pypdf` to extract raw text from PDF pages |
| **Sliding Window Chunking** | Fixed-size chunks (500 chars) with overlap (100 chars) to avoid cutting sentences |
| **Overlap Strategy** | Chunks overlap so that context at boundaries isn't lost |
| **Scale** | Processing thousands of chunks from a real book |
| **ChromaDB at Scale** | Storing and querying large numbers of embeddings efficiently |

## How It Works

```
PDF File → Extract text from all pages → Sliding window chunking
                                                    ↓
Chunks → Embed with all-MiniLM-L6-v2 → Store in ChromaDB
                                                    ↓
Query → Embed → ChromaDB query (top 3) → Build context
                                                    ↓
                              Prompt → Gemini → Answer
```

## Key Code — Sliding Window Chunking

```python
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks
```

This creates **overlapping windows** so content near chunk boundaries appears in multiple chunks, preventing information loss.

## Files

| File | Purpose |
|---|---|
| `main.ipynb` | Complete pipeline: PDF → chunk → embed → store → query → answer |
| `sample.pdf` | The Deep Learning textbook used as the knowledge source |

## Prerequisites

```bash
pip install pypdf chromadb sentence-transformers google-genai
```

## Key Takeaway

> **RAG on real documents requires thoughtful chunking.** Sliding window with overlap ensures no information is lost at chunk boundaries. This is the standard approach for document-based RAG systems.
