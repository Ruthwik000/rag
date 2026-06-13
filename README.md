# 🧠 RAG (Retrieval-Augmented Generation) — From Scratch to Production

A **hands-on learning journey** through Retrieval-Augmented Generation (RAG), starting from raw Python fundamentals and progressing to a full-stack production application with LangChain.

Each sub-project builds on the previous one, introducing **one new concept at a time** — so you understand not just *how* to build RAG, but *why* each piece exists.

---

## 🤔 What is RAG?

**Retrieval-Augmented Generation (RAG)** is a technique that enhances Large Language Models (LLMs) by giving them access to external knowledge at query time.

Instead of relying on the LLM's training data (which can be outdated or incomplete), RAG:

1. **Retrieves** relevant information from your own documents
2. **Augments** the LLM's prompt with that context
3. **Generates** an answer grounded in real data

```
User Question
      ↓
 ┌─────────────────────────────────┐
 │         RETRIEVAL               │
 │  Embed query → Search vectors   │
 │  → Find relevant chunks         │
 └───────────────┬─────────────────┘
                 ↓
 ┌─────────────────────────────────┐
 │         AUGMENTATION            │
 │  Build prompt with retrieved    │
 │  context + user question        │
 └───────────────┬─────────────────┘
                 ↓
 ┌─────────────────────────────────┐
 │         GENERATION              │
 │  LLM generates answer using     │
 │  only the provided context      │
 └───────────────┬─────────────────┘
                 ↓
          Grounded Answer
```

---

## 📚 Project Roadmap

The projects are ordered by complexity. Each one introduces new concepts while building on what came before.

| # | Project | Level | Key Concept |
|---|---|---|---|
| 1 | [`basic-rag`](./basic-rag/) | 🟢 Beginner | Embeddings, cosine similarity, semantic search |
| 2 | [`basic+realllm`](./basic+realllm/) | 🟢 Beginner | Adding a real LLM (Gemini) for generation |
| 3 | [`TOP-K-Retrieval`](./TOP-K-Retrieval/) | 🟡 Intermediate | Retrieving multiple chunks for better context |
| 4 | [`ChromaDB`](./ChromaDB/) | 🟡 Intermediate | Vector database for scalable storage & search |
| 5 | [`PDF-based-RAG`](./PDF-based-RAG/) | 🟡 Intermediate | Real document ingestion with sliding window chunking |
| 6 | [`fastapibackend-pdfRAG`](./fastapibackend-pdfRAG/) | 🔴 Advanced | Full-stack API + React frontend + multi-PDF support |
| 7 | [`langchain`](./langchain/) | 🔴 Advanced | Production RAG with LangChain framework |

---

## 🔑 Core Concepts Explained

### Embeddings

Embeddings convert text into **dense numerical vectors** (arrays of numbers) that capture semantic meaning. Similar texts produce similar vectors, enabling meaning-based search.

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
vector = model.encode("What is machine learning?")  # → [0.023, -0.041, 0.089, ...]  (384 dimensions)
```

This project uses the **`all-MiniLM-L6-v2`** model — a lightweight, fast model producing 384-dimensional vectors.

### Cosine Similarity

Measures the angle between two vectors. Values range from -1 (opposite) to 1 (identical meaning).

```python
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

### Chunking

Large documents must be split into smaller pieces for embedding. Two strategies are used:

| Strategy | Used In | How It Works |
|---|---|---|
| **Paragraph split** | `basic-rag`, `basic+realllm`, `TOP-K-Retrieval` | Split on `\n\n` |
| **Sliding window** | `PDF-based-RAG`, `fastapibackend`, `langchain` | Fixed-size chunks (500 chars) with overlap (100 chars) |

### Vector Database (ChromaDB)

A database optimized for storing and querying embeddings. ChromaDB handles:
- Persistent storage of vectors
- Fast similarity search
- Metadata attachment (e.g., which PDF a chunk came from)

### Prompt Engineering for RAG

The core RAG prompt pattern:

```
You are a helpful assistant.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{retrieved_chunks}

Question:
{user_question}
```

This pattern **grounds** the LLM in your data and reduces hallucinations.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| **Python 3.13** | Core language |
| **Sentence Transformers** | Text embedding model (`all-MiniLM-L6-v2`) |
| **ChromaDB** | Vector database for storing and querying embeddings |
| **Google Gemini** | LLM for answer generation |
| **FastAPI** | REST API framework |
| **React + Vite** | Frontend chat interface |
| **LangChain** | Production RAG framework |
| **pypdf** | PDF text extraction |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- A [Gemini API key](https://aistudio.google.com/app/apikey) (free tier available)

### Quick Start

```bash
# Clone the repo
git clone https://github.com/Ruthwik000/rag.git
cd rag

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install sentence-transformers numpy chromadb pypdf google-genai

# Start with the basics
cd basic-rag
jupyter notebook main.ipynb
```

### For the Full-Stack App

```bash
cd fastapibackend-pdfRAG

# Install backend dependencies
pip install -r requirements.txt

# Set up your API key
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY

# Add PDFs to the pdfs/ folder

# Start backend
uvicorn main:app --reload

# In a new terminal — start frontend
cd frontend
npm install
npm run dev
```

---

## 📖 Learning Path

If you're learning RAG from scratch, follow this order:

1. **Start with `basic-rag`** — Understand embeddings and similarity search
2. **Move to `basic+realllm`** — See how an LLM turns retrieved text into answers
3. **Try `TOP-K-Retrieval`** — Learn why multiple chunks beat a single match
4. **Explore `ChromaDB`** — Upgrade from manual search to a real vector database
5. **Build `PDF-based-RAG`** — Work with real documents and proper chunking
6. **Deploy `fastapibackend-pdfRAG`** — See the full production architecture
7. **Refactor with `langchain`** — Use industry-standard abstractions

Each project has its own README with detailed explanations and code walkthroughs.

---

## 📂 Project Structure

```
rag/
├── README.md                    ← You are here
├── basic-rag/                   ← Step 1: Pure retrieval from scratch
│   ├── main.ipynb
│   └── data.txt
├── basic+realllm/               ← Step 2: Add Gemini LLM
│   └── main.ipynb
├── TOP-K-Retrieval/             ← Step 3: Multi-chunk retrieval
│   └── main.ipynb
├── ChromaDB/                    ← Step 4: Vector database
│   └── main.ipynb
├── PDF-based-RAG/               ← Step 5: Real document RAG
│   ├── main.ipynb
│   └── sample.pdf
├── fastapibackend-pdfRAG/       ← Step 6: Full-stack app
│   ├── main.py
│   ├── rag_core.py
│   ├── requirements.txt
│   └── frontend/
└── langchain/                   ← Step 7: LangChain refactor
    ├── main.py
    ├── rag_core.py
    ├── requirements.txt
    └── frontend/
```

---

## 📝 License

This project is for educational purposes. Feel free to use and modify.

---

## 👤 Author

**Ruthwik** — [GitHub](https://github.com/Ruthwik000)

Built as a learning journey through RAG concepts, from fundamentals to production.
