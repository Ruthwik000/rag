"""
Quick test script to verify LangChain RAG implementation
Run: python test_langchain.py
"""

from rag_core import initialize_rag, retrieve_context, get_indexed_pdfs
from dotenv import load_dotenv
import os

load_dotenv()

def test_rag():
    print("\n" + "="*60)
    print("🧪 Testing LangChain RAG Implementation")
    print("="*60 + "\n")
    
    # Test 1: Initialize
    print("Test 1: Initializing RAG system...")
    try:
        initialize_rag()
        print("✅ Initialization successful\n")
    except Exception as e:
        print(f"❌ Initialization failed: {e}\n")
        return
    
    # Test 2: List PDFs
    print("Test 2: Listing indexed PDFs...")
    try:
        pdfs = get_indexed_pdfs()
        print(f"✅ Found {len(pdfs)} PDFs:")
        for pdf in pdfs:
            print(f"   • {pdf}")
        print()
    except Exception as e:
        print(f"❌ Failed to list PDFs: {e}\n")
    
    # Test 3: Retrieve context
    print("Test 3: Testing retrieval...")
    test_query = "What are the main topics in these documents?"
    try:
        context, sources = retrieve_context(test_query, k=3)
        print(f"✅ Retrieved context from {len(sources)} sources:")
        for source in sources:
            print(f"   • {source}")
        print(f"\nContext preview (first 200 chars):")
        print(f"{context[:200]}...\n")
    except Exception as e:
        print(f"❌ Retrieval failed: {e}\n")
    
    print("="*60)
    print("✅ All tests completed!")
    print("="*60 + "\n")
    
    print("💡 Next steps:")
    print("   1. Start the API: uvicorn main:app --reload")
    print("   2. Test at: http://localhost:8000/docs")
    print("   3. Start frontend: cd frontend && npm run dev")

if __name__ == "__main__":
    test_rag()
