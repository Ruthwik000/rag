# 🦜🔗 LangChain RAG — Framework-Based Approach

> **Level:** Advanced · **Builds on:** `fastapibackend-pdfRAG` · **New concept:** LangChain framework

## What This Project Does

This project **refactors the manual RAG pipeline** using **LangChain** — the industry-standard framework for building LLM-powered applications. Instead of manually writing PDF loading, chunking, embedding, and retrieval code, LangChain provides production-ready abstractions for each step.

## Manual RAG vs. LangChain RAG

| Step | Manual (fastapibackend) | LangChain (this project) |
|---|---|---|
| **Load PDFs** | `PdfReader` + custom loop | `PyPDFDirectoryLoader` |
| **Chunk text** | Custom `chunk_text()` function | `RecursiveCharacterTextSplitter` |
| **Embeddings** | `SentenceTransformer` directly | `HuggingFaceEmbeddings` wrapper |
| **Vector DB** | `chromadb.PersistentClient` | `Chroma.from_documents()` |
| **Retrieval** | `collection.query()` | `vectorstore.as_retriever()` |
| **LLM** | `genai.Client()` directly | `ChatGoogleGenerativeAI` |
| **Full chain** | Manual prompt building | `RetrievalQA.from_chain_type()` |

## Concepts Covered

| Concept | Description |
|---|---|
| **LangChain Loaders** | `PyPDFDirectoryLoader` — loads all PDFs from a directory automatically |
| **Text Splitters** | `RecursiveCharacterTextSplitter` — intelligent splitting with multiple separators |
| **LangChain Embeddings** | `HuggingFaceEmbeddings` — wraps sentence-transformers for LangChain compatibility |
| **LangChain VectorStores** | `Chroma` — LangChain's ChromaDB integration with `.from_documents()` |
| **Retrievers** | `vectorstore.as_retriever()` — converts any vector store into a retriever |
| **Chains** | `RetrievalQA` — combines retriever + LLM into a single callable chain |
| **Chain Types** | `"stuff"` strategy — stuffs all retrieved docs into a single prompt |

## The LangChain Pipeline

```
PDFs/ folder
    ↓  PyPDFDirectoryLoader
Documents (with page metadata)
    ↓  RecursiveCharacterTextSplitter
Chunks (500 chars, 100 overlap)
    ↓  HuggingFaceEmbeddings
Vectors
    ↓  Chroma.from_documents()
VectorStore
    ↓  .as_retriever(k=5)
Retriever
    ↓  RetrievalQA.from_chain_type()
QA Chain ← ChatGoogleGenerativeAI (Gemini)
    ↓
Answer with source documents
```

## Project Structure

```
langchain/
├── main.py              # FastAPI application (same endpoints as fastapibackend)
├── rag_core.py          # LangChain-based RAG engine
├── requirements.txt     # Python + LangChain dependencies
├── test_langchain.py    # Test script for the LangChain pipeline
├── .env.example         # Template for environment variables
├── .gitignore           # Git ignore rules
├── pdfs/                # Drop PDF files here
├── chroma_data/         # Persistent vector storage
└── frontend/            # React chat interface (shared with fastapibackend)
```

## How to Run

```bash
cd langchain
pip install -r requirements.txt

# Set up your API key
cp .env.example .env
# Edit .env and add your Gemini API key

# Add PDFs to the pdfs/ folder, then:
uvicorn main:app --reload
```

## Prerequisites

```bash
pip install langchain langchain-community langchain-google-genai chromadb sentence-transformers fastapi uvicorn
```

## Key Takeaway

> **LangChain replaces boilerplate with composable abstractions.** Each step of the RAG pipeline (load → split → embed → store → retrieve → generate) becomes a single, configurable component. This is how production RAG systems are built in industry.
