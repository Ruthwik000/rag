from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import os
import logging
import hashlib
import glob

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables
model = None
collection = None
_initialized = False

# Persistent ChromaDB directory
CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_data")
os.makedirs(CHROMA_DIR, exist_ok=True)

# PDF folder path
PDF_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdfs")
os.makedirs(PDF_FOLDER, exist_ok=True)

def chunk_text(text, size=500, overlap=100):
    """Split text into overlapping chunks"""
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start+size])
        start += size - overlap
    return chunks

def get_folder_hash(pdf_folder):
    """Get hash of all PDFs in folder to detect changes"""
    pdf_files = sorted(glob.glob(os.path.join(pdf_folder, "*.pdf")))
    if not pdf_files:
        return None
    
    hash_md5 = hashlib.md5()
    for pdf_file in pdf_files:
        # Hash filename and file content
        hash_md5.update(os.path.basename(pdf_file).encode())
        with open(pdf_file, 'rb') as f:
            hash_md5.update(f.read())
    return hash_md5.hexdigest()

def process_pdf(pdf_path):
    """Extract text from a single PDF"""
    try:
        reader = PdfReader(pdf_path)
        text = "".join([p.extract_text() for p in reader.pages])
        return text
    except Exception as e:
        logger.error(f"Failed to process {pdf_path}: {e}")
        return ""

def initialize_rag():
    """Initialize RAG system with multiple PDFs from folder"""
    global model, collection, _initialized
    
    if _initialized:
        logger.info("RAG system already initialized")
        return
    
    try:
        logger.info("🔄 Initializing RAG system...")
        
        # Load embedding model
        logger.info("🧠 Loading embedding model...")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Initialize persistent ChromaDB
        logger.info("💾 Connecting to ChromaDB...")
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        
        # Get all PDFs from folder
        pdf_files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))
        
        if not pdf_files:
            logger.warning(f"⚠️ No PDF files found in {PDF_FOLDER}")
            logger.info(f"Please add PDF files to: {PDF_FOLDER}")
            raise FileNotFoundError(f"No PDF files in {PDF_FOLDER}")
        
        logger.info(f"📚 Found {len(pdf_files)} PDF files")
        
        # Get folder hash for cache validation
        folder_hash = get_folder_hash(PDF_FOLDER)
        collection_name = f"multi_pdf_{folder_hash[:8]}"
        
        # Check if collection exists
        try:
            collection = client.get_collection(collection_name)
            doc_count = collection.count()
            if doc_count > 0:
                logger.info(f"✅ Using cached collection: {doc_count} documents")
                _initialized = True
                return
        except Exception:
            logger.info(f"Creating new collection: {collection_name}")
            collection = client.create_collection(collection_name)
        
        # Process all PDFs
        all_chunks = []
        all_metadatas = []
        
        for pdf_path in pdf_files:
            pdf_name = os.path.basename(pdf_path)
            logger.info(f"📄 Processing: {pdf_name}")
            
            text = process_pdf(pdf_path)
            if not text:
                logger.warning(f"  ⚠️ No text extracted from {pdf_name}")
                continue
            
            chunks = chunk_text(text)
            logger.info(f"  ✅ Created {len(chunks)} chunks from {pdf_name}")
            
            # Add chunks with metadata
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadatas.append({
                    "source": pdf_name,
                    "pdf_path": pdf_path
                })
        
        if not all_chunks:
            raise ValueError("No content extracted from PDFs")
        
        logger.info(f"⚡ Generating embeddings for {len(all_chunks)} chunks...")
        embeddings = model.encode(all_chunks, show_progress_bar=False)
        
        logger.info("📥 Storing in ChromaDB...")
        
        # ChromaDB has a batch size limit, so we need to insert in batches
        BATCH_SIZE = 5000
        total_chunks = len(all_chunks)
        
        for i in range(0, total_chunks, BATCH_SIZE):
            end_idx = min(i + BATCH_SIZE, total_chunks)
            batch_chunks = all_chunks[i:end_idx]
            batch_embeddings = embeddings[i:end_idx].tolist() if hasattr(embeddings, 'tolist') else embeddings[i:end_idx]
            batch_metadatas = all_metadatas[i:end_idx]
            batch_ids = [str(j) for j in range(i, end_idx)]
            
            logger.info(f"  Inserting batch {i//BATCH_SIZE + 1}: chunks {i+1}-{end_idx} of {total_chunks}")
            
            collection.add(
                documents=batch_chunks,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas,
                ids=batch_ids
            )
        
        _initialized = True
        
        # Log summary by PDF
        pdf_chunk_counts = {}
        for meta in all_metadatas:
            source = meta["source"]
            pdf_chunk_counts[source] = pdf_chunk_counts.get(source, 0) + 1
        
        logger.info("="*60)
        logger.info("📊 Indexing Summary:")
        for pdf, count in pdf_chunk_counts.items():
            logger.info(f"  • {pdf}: {count} chunks")
        logger.info(f"✅ Total: {len(pdf_files)} PDFs, {len(all_chunks)} chunks")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize RAG system: {e}")
        raise

def retrieve_context(query, k=5):
    """Retrieve top k most relevant chunks with source information"""
    try:
        if not _initialized:
            initialize_rag()
        
        logger.info(f"Retrieving context for query: {query[:50]}...")
        q_emb = model.encode([query], show_progress_bar=False)
        
        # Retrieve more chunks to ensure diversity across PDFs
        results = collection.query(
            query_embeddings=q_emb.tolist(),
            n_results=min(k * 2, 10)  # Get more results for diversity
        )
        
        if not results["documents"] or not results["documents"][0]:
            logger.warning("No documents found in query results")
            return "No relevant context found.", []
        
        # Build context with source attribution and diversity
        context_parts = []
        sources = []
        seen_sources = set()
        
        # First pass: prioritize diversity (one chunk per PDF)
        for i, (doc, metadata) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
            source = metadata.get("source", "Unknown")
            if source not in seen_sources and len(context_parts) < k:
                context_parts.append(f"[Source: {source}]\n{doc}")
                seen_sources.add(source)
                if source not in sources:
                    sources.append(source)
        
        # Second pass: fill remaining slots with best matches
        for i, (doc, metadata) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
            if len(context_parts) >= k:
                break
            source = metadata.get("source", "Unknown")
            chunk_text = f"[Source: {source}]\n{doc}"
            if chunk_text not in context_parts:
                context_parts.append(chunk_text)
                if source not in sources:
                    sources.append(source)
        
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
