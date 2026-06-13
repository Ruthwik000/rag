# 🤖 Basic RAG + Real LLM (Gemini)

> **Level:** Beginner · **Builds on:** `basic-rag` · **LLM:** Google Gemini

## What This Project Does

This project extends the basic RAG pipeline by **adding a real LLM** (Google Gemini) to generate human-readable answers from the retrieved context. Instead of just returning the raw chunk, the LLM reasons over it and provides a coherent response.

## What's New vs. Basic RAG

| Basic RAG | This Project |
|---|---|
| Returns the raw matching chunk | Sends chunk to Gemini for a polished answer |
| No language model involved | Uses `gemini-3-flash-preview` for generation |
| Output = raw text snippet | Output = natural language answer |

## Concepts Covered

| Concept | Description |
|---|---|
| **Prompt Engineering** | Crafting a structured prompt with context + question + instructions |
| **Context Injection** | Inserting retrieved chunks into the LLM prompt as grounding context |
| **Grounded Generation** | The LLM answers using ONLY the provided context, reducing hallucinations |
| **Google GenAI SDK** | Using the `google-genai` Python package to call Gemini |

## How It Works

```
data.txt → Chunk → Embed → Retrieve best chunk
                                    ↓
                        Build prompt with context
                                    ↓
                    Send to Gemini → Get answer
```

## The Prompt Template

```python
prompt = f"""
You are a helpful assistant.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{best_chunk}

Question:
{query}

Answer:
"""
```

This is the core pattern of RAG — **retrieve first, then generate with context**.

## Files

| File | Purpose |
|---|---|
| `main.ipynb` | Complete pipeline: embed → retrieve → prompt → LLM answer |

## Prerequisites

```bash
pip install sentence-transformers numpy google-genai
```

You'll also need a **Gemini API key** from [Google AI Studio](https://aistudio.google.com/app/apikey).

## Key Takeaway

> **RAG = Retrieval + Generation.** The retrieval step grounds the LLM in real data. The LLM's job is to reason over that data, not to recall facts from its training.
