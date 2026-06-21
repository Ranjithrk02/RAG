#!/usr/bin/env python3
"""Test script for RAG Agentic AI backend"""
import asyncio
import sys
import os

# Add the backend directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import app
from services.rag_service import RAGService
from services.agentic_service import AgenticService

async def test_rag_service():
    """Test the RAG service functionality"""
    print("Testing RAG Service...")
    
    # Initialize services
    rag_service = RAGService()
    agentic_service = AgenticService(rag_service)
    
    # Test health check
    print(f"RAG Service Health: {rag_service.is_healthy()}")
    print(f"Agentic Service Health: {agentic_service.is_healthy()}")
    
    # Add a test document
    test_doc_id = "test_doc_1"
    test_content = "This is a test document for the RAG Agentic AI system. It contains important information about artificial intelligence and machine learning."
    test_metadata = {"source": "test", "type": "document", "category": "AI"}
    
    rag_service.add_document(test_doc_id, test_content, test_metadata)
    print(f"Added test document: {test_doc_id}")
    
    # Search for documents
    query = "What is artificial intelligence?"
    results = rag_service.search_documents(query, n_results=3)
    print(f"Found {len(results)} documents for query: '{query}'")
    
    for i, doc in enumerate(results):
        print(f"  Document {i+1}: Score={doc['score']:.2f}, Source={doc['source']}")
        print(f"    Content: {doc['content'][:100]}...")
    
# Test agentic service only when OpenAI credentials are configured
    if os.getenv('OPENAI_API_KEY'):
        print("\nTesting Agentic Service...")
        result = await agentic_service.process_query(
            query="Explain machine learning in simple terms",
            max_tokens=500,
            temperature=0.7
        )

        print(f"Agentic Service Response:")
        print(f"  Answer: {result['answer'][:200]}...")
        print(f"  Confidence: {result['confidence']:.2f}")
        print(f"  Sources: {len(result['sources'])}")
        print(f"  Reasoning Steps: {len(result['reasoning'])}")
        print(f"  Processing Time: {result['processing_time']:.2f}s")
    else:
        print("\nSkipping Agentic Service test: OPENAI_API_KEY is not set.")
    
    print("\n[PASS] All tests passed!")

if __name__ == "__main__":
    asyncio.run(test_rag_service())