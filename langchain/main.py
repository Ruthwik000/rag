from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_core import retrieve_context, initialize_rag, get_indexed_pdfs
import os
from google import genai
from dotenv import load_dotenv
from typing import List, Optional
from datetime import datetime
import uuid
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()

app = FastAPI(title="PDF RAG API", description="Query PDF documents using natural language")

# In-memory conversation storage (use Redis/DB for production)
conversations = {}

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Preload RAG system on startup
@app.on_event("startup")
async def startup_event():
    """Initialize RAG system when server starts"""
    print("\n" + "="*60)
    print("🚀 Starting PDF RAG API Server...")
    print("="*60)
    try:
        initialize_rag()
        print("="*60)
        print("✅ Server ready! RAG system preloaded and ready for fast queries.")
        print("="*60 + "\n")
    except Exception as e:
        print(f"❌ Failed to initialize RAG system: {e}")
        print("Server will start but queries will fail until this is fixed.")
        print("="*60 + "\n")

class Message(BaseModel):
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: Optional[str] = None

class Question(BaseModel):
    query: str
    session_id: Optional[str] = None
    conversation_history: Optional[List[Message]] = None

class Answer(BaseModel):
    question: str
    context_used: str
    answer: str
    session_id: str
    sources: List[str] = []

@app.get("/")
def read_root():
    return {
        "message": "PDF RAG API is running! Go to /docs to test the API",
        "status": "ready",
        "rag_initialized": True
    }

@app.post("/ask", response_model=Answer)
def ask_question(data: Question):
    """
    Ask a question about the PDF document with conversation memory
    
    - **query**: Your question about the document
    - **session_id**: Optional session ID to maintain conversation context
    - **conversation_history**: Optional list of previous messages
    """
    try:
        # Generate or use existing session ID
        session_id = data.session_id or str(uuid.uuid4())
        
        # Initialize conversation history for this session
        if session_id not in conversations:
            conversations[session_id] = []
        
        print(f"\n📥 Session: {session_id[:8]}... | Question: {data.query}")
        
        # Retrieve relevant context from PDFs
        context, sources = retrieve_context(data.query)
        print(f"✅ Retrieved context from {len(sources)} PDFs: {sources}")

        # Build conversation history for prompt
        history_text = ""
        if conversations[session_id]:
            history_text = "\n\nPrevious Conversation:\n"
            for msg in conversations[session_id][-6:]:  # Last 3 exchanges (6 messages)
                role = "User" if msg["role"] == "user" else "Assistant"
                history_text += f"{role}: {msg['content']}\n"
        
        prompt = f"""
You are a helpful AI assistant answering questions about a PDF document.
Use the context provided and the conversation history to answer the current question.
If the answer is not in the context, say "I don't know based on the document."
{history_text}

Context from PDF:
{context}

Current Question:
{data.query}

Answer:"""

        # Use Gemini API to generate answer
        api_key = os.environ.get("GEMINI_API_KEY")
        
        if not api_key:
            # No API key - return context only
            print("⚠️ No GEMINI_API_KEY found, returning context only")
            answer = f"[No API key configured - showing context only]\n\n{context[:300]}..."
        else:
            try:
                os.environ["GEMINI_API_KEY"] = api_key
                
                client = genai.Client()
                # Try gemini-1.5-flash first (more stable free tier)
                try:
                    response = client.models.generate_content(
                       model="gemini-3-flash-preview", 
                        contents=prompt
                    )
                except Exception as e1:
                    # Fallback to gemini-1.5-flash if 3-flash fails
                    print(f"⚠️ gemini-3-flash-preview failed, trying gemini-1.5-flash: {e1}")
                    response = client.models.generate_content(
                        model="gemini-1.5-flash", 
                        contents=prompt
                    )
                
                answer = response.text
                print(f"✅ Generated answer (length: {len(answer)})")
            except Exception as e:
                print(f"⚠️ LLM Error: {e}")
                answer = f"LLM Error: {str(e)}. Using context only:\n\n{context[:300]}..."

        # Store conversation in memory
        conversations[session_id].append({
            "role": "user",
            "content": data.query,
            "timestamp": datetime.now().isoformat()
        })
        conversations[session_id].append({
            "role": "assistant",
            "content": answer,
            "timestamp": datetime.now().isoformat()
        })
        
        # Keep only last 20 messages per session (10 exchanges)
        if len(conversations[session_id]) > 20:
            conversations[session_id] = conversations[session_id][-20:]
        
        print(f"💾 Stored conversation (total messages: {len(conversations[session_id])})")

        return {
            "question": data.query,
            "context_used": context[:500] + "..." if len(context) > 500 else context,
            "answer": answer,
            "session_id": session_id,
            "sources": sources
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error processing question: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

@app.get("/health")
def health_check():
    """Check if the API is healthy"""
    from rag_core import _initialized
    return {
        "status": "healthy", 
        "rag_system": "operational" if _initialized else "not initialized",
        "ready": _initialized,
        "active_sessions": len(conversations)
    }

@app.get("/pdfs")
def list_pdfs():
    """Get list of indexed PDF files"""
    try:
        pdfs = get_indexed_pdfs()
        return {
            "pdfs": pdfs,
            "count": len(pdfs)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/clear_session")
def clear_session(session_id: str):
    """Clear conversation history for a specific session"""
    if session_id in conversations:
        del conversations[session_id]
        return {"message": f"Session {session_id} cleared", "success": True}
    return {"message": "Session not found", "success": False}

@app.post("/reindex")
def force_reindex():
    """Force re-indexing of all PDFs (clears cache)"""
    try:
        from rag_core import CHROMA_DIR
        import shutil
        
        # Clear ChromaDB cache
        if os.path.exists(CHROMA_DIR):
            shutil.rmtree(CHROMA_DIR)
            logger.info("Cleared ChromaDB cache")
        
        # Reset initialization flag
        import rag_core
        rag_core._initialized = False
        rag_core.collection = None
        
        # Re-initialize
        initialize_rag()
        
        return {
            "message": "Re-indexing complete",
            "success": True,
            "pdfs": get_indexed_pdfs()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/session/{session_id}")
def get_session_history(session_id: str):
    """Get conversation history for a specific session"""
    if session_id in conversations:
        return {"session_id": session_id, "messages": conversations[session_id]}
    return {"session_id": session_id, "messages": []}
