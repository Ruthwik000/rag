# ============================================================================
# LangChain-based RAG Core
# Using production-ready abstractions: Loaders → Splitters → Embeddings → VectorStore → Retriever
# ============================================================================

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import logging
import glob

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables
vectorstore = None
retriever = None
qa_chain = None
_initialized = False

# Persistent ChromaDB directory
CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_data")
os.makedirs(CHROMA_DIR, exist_ok=True)

# PDF folder path
PDF_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdfs")
os.makedirs(PDF_FOLDER, exist_ok=True)

def initialize_rag():
    """Initialize RAG system using LangChain abstractions"""
    global vectorstore, retriever, qa_chain, _initialized
    
    if _initialized:
        logger.info("RAG system already initialized")
        return
    
    try:
        logger.info("🔄 Initializing LangChain RAG system...")
        
        # Check for PDFs
        pdf_files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))
        if not pdf_files:
            logger.warning(f"⚠️ No PDF files found in {PDF_FOLDER}")
            raise FileNotFoundError(f"No PDF files in {PDF_FOLDER}")
        
        logger.info(f"📚 Found {len(pdf_files)} PDF files")
        
        # Step 1: LOADER - Load PDFs from directory
        logger.info("📄 Loading PDFs with PyPDFDirectoryLoader...")
        loader = PyPDFDirectoryLoader(PDF_FOLDER)
        documents = loader.load()
        logger.info(f"✅ Loaded {len(documents)} pages from PDFs")
        
        # Step 2: SPLITTER - Chunk documents
        logger.info("✂️ Splitting documents into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        logger.info(f"✅ Created {len(chunks)} chunks")
        
        # Step 3: EMBEDDINGS - Initialize embedding model
        logger.info("🧠 Loading HuggingFace embeddings...")
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Step 4: VECTORSTORE - Create/load Chroma vector database
        logger.info("💾 Creating ChromaDB vectorstore...")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_DIR,
            collection_name="langchain_pdf_collection"
        )
        logger.info(f"✅ Vectorstore created with {len(chunks)} chunks")
        
        # Step 5: RETRIEVER - Create retriever from vectorstore
        logger.info("🔍 Creating retriever...")
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )
        
        # Step 6: LLM - Initialize Gemini
        logger.info("🤖 Initializing Gemini LLM...")
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            logger.warning("⚠️ No GEMINI_API_KEY found")
            llm = None
        else:
            llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                google_api_key=api_key,
                temperature=0.3
            )
        
        # Step 7: CHAIN - Create RetrievalQA chain
        if llm:
            logger.info("⛓️ Creating RetrievalQA chain...")
            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True
            )
        
        _initialized = True
        
        # Log summary
        pdf_counts = {}
        for chunk in chunks:
            source = chunk.metadata.get("source", "Unknown")
            pdf_name = os.path.basename(source)
            pdf_counts[pdf_name] = pdf_counts.get(pdf_name, 0) + 1
        
        logger.info("="*60)
        logger.info("📊 LangChain RAG Indexing Summary:")
        for pdf, count in pdf_counts.items():
            logger.info(f"  • {pdf}: {count} chunks")
        logger.info(f"✅ Total: {len(pdf_files)} PDFs, {len(chunks)} chunks")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize RAG system: {e}")
        raise

def retrieve_context(query, k=5):
    """Retrieve relevant chunks using LangChain retriever"""
    try:
        if not _initialized:
            initialize_rag()
        
        logger.info(f"Retrieving context for query: {query[:50]}...")
        
        # Use LangChain retriever (updated API)
        docs = retriever.invoke(query)
        
        if not docs:
            logger.warning("No documents found")
            return "No relevant context found.", []
        
        # Build context with source attribution
        context_parts = []
        sources = []
        seen_sources = set()
        
        for doc in docs[:k]:
            source = os.path.basename(doc.metadata.get("source", "Unknown"))
            content = doc.page_content
            context_parts.append(f"[Source: {source}]\n{content}")
            
            if source not in seen_sources:
                sources.append(source)
                seen_sources.add(source)
        
        context = "\n\n".join(context_parts)
        logger.info(f"Retrieved {len(context_parts)} chunks from {len(sources)} PDFs: {sources}")
        
        return context, sources
        
    except Exception as e:
        logger.error(f"Error retrieving context: {e}")
        raise

def get_indexed_pdfs():
    """Get list of currently indexed PDF files"""
    pdf_files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))
    return [os.path.basename(f) for f in pdf_files]
