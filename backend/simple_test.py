#!/usr/bin/env python3
"""Simple test script for RAG Agentic AI backend"""
import sys
import os

# Add the backend directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("Testing RAG Service initialization...")

try:
    from services.rag_service import RAGService
    print("✅ RAGService imported successfully")
    
    # Initialize RAG service
    rag_service = RAGService()
    print("✅ RAGService initialized successfully")
    
    # Test health check
    health = rag_service.is_healthy()
    print(f"✅ RAGService health check: {health}")
    
    # Add a test document
    test_doc_id = "test_doc_1"
    test_content = "This is a test document for the RAG Agentic AI system."
    test_metadata = {"source": "test", "type": "document"}
    
    rag_service.add_document(test_doc_id, test_content, test_metadata)
    print(f"✅ Added test document: {test_doc_id}")
    
    # Search for documents
    query = "test document"
    results = rag_service.search_documents(query, n_results=3)
    print(f"✅ Found {len(results)} documents for query: '{query}'")
    
    for i, doc in enumerate(results):
        print(f"  Document {i+1}: Score={doc['score']:.2f}, Source={doc['source']}")
    
    print("\n✅ All tests passed!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()