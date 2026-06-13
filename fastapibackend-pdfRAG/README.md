# 🚀 FastAPI Backend — PDF RAG API

> **Level:** Advanced · **Builds on:** `PDF-based-RAG` · **New concepts:** REST API, Frontend, Multi-PDF, Sessions

## What This Project Does

This is the **production-grade evolution** of the PDF RAG pipeline. It wraps the entire RAG system in a **FastAPI REST API** with a **React frontend**, supporting multi-PDF ingestion, conversation memory, session management, and a polished chat interface.

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                  React Frontend (Vite)               │
│              Chat UI · PDF list · Sessions            │
└─────────────────────┬────────────────────────────────┘
                      │ HTTP (REST API)
┌─────────────────────▼────────────────────────────────┐
│                FastAPI Backend (main.py)              │
│     /ask · /pdfs · /health · /reindex · /session     │
└─────────────────────┬────────────────────────────────┘
                      │
┌─────────────────────▼────────────────────────────────┐
│              RAG Core (rag_core.py)                   │
│   PDF extraction · Chunking · Embedding · Retrieval  │
└─────────────────────┬────────────────────────────────┘
                      │
         ┌────────────┼────────────┐
         ▼            ▼            ▼
   ChromaDB      SentenceT.    Gemini API
  (persistent)   (embeddings)   (generation)
```

## Concepts Covered

| Concept | Description |
|---|---|
| **FastAPI** | High-performance Python web framework for building REST APIs |
| **REST API Design** | Structured endpoints (`/ask`, `/pdfs`, `/health`, `/reindex`) |
| **CORS Middleware** | Allowing the React frontend to communicate with the backend |
| **Multi-PDF Ingestion** | Processing all PDFs from a folder, with per-PDF source tracking |
| **Persistent ChromaDB** | Using `PersistentClient` so embeddings survive server restarts |
| **Cache Validation** | MD5 hash of PDFs to skip re-indexing when files haven't changed |
| **Conversation Memory** | In-memory session-based chat history for multi-turn conversations |
| **Batch Embedding** | Processing embeddings in batches of 5,000 for large document sets |
| **Source Diversity** | Retrieving chunks from multiple PDFs to give diverse answers |
| **React Frontend** | Vite + React chat interface with real-time API communication |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check — confirms API is running |
| `POST` | `/ask` | Ask a question (with optional session ID for memory) |
| `GET` | `/pdfs` | List all indexed PDF files |
| `GET` | `/health` | Detailed health check with RAG system status |
| `POST` | `/reindex` | Force re-index all PDFs (clears cache) |
| `POST` | `/clear_session` | Clear conversation history for a session |
| `GET` | `/session/{id}` | Get conversation history for a session |

## Project Structure

```
fastapibackend-pdfRAG/
├── main.py              # FastAPI application with all endpoints
├── rag_core.py          # RAG engine: PDF processing, embeddings, retrieval
├── requirements.txt     # Python dependencies
├── .env.example         # Template for environment variables
├── .gitignore           # Git ignore rules
├── pdfs/                # Drop PDF files here for indexing
├── chroma_data/         # Persistent ChromaDB storage (auto-generated)
└── frontend/            # React chat interface
    ├── src/
    │   ├── App.jsx      # Main chat component
    │   ├── App.css      # Styles
    │   ├── main.jsx     # Entry point
    │   └── index.css    # Global styles
    ├── index.html
    ├── package.json
    └── vite.config.js
```

## How to Run

### 1. Backend

```bash
cd fastapibackend-pdfRAG
pip install -r requirements.txt

# Set up your API key
cp .env.example .env
# Edit .env and add your Gemini API key

# Add PDFs to the pdfs/ folder
# Then start the server:
uvicorn main:app --reload
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

The frontend runs on `http://localhost:3000` and the API on `http://localhost:8000`.

## Prerequisites

```bash
pip install fastapi uvicorn pypdf chromadb sentence-transformers google-genai python-dotenv
```

You'll need a **Gemini API key** from [Google AI Studio](https://aistudio.google.com/app/apikey).

## Key Takeaway

> **This is what production RAG looks like.** A clean API layer separating the RAG engine from the UI, persistent vector storage, multi-document support, and session-based conversation memory.
