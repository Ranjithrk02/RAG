#!/usr/bin/env python3
"""Debug script to check ChromaDB state and env configuration."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))
os.environ.setdefault('CHROMADB_TELEMETRY', 'FALSE')

from dotenv import load_dotenv
load_dotenv()

print("=" * 60)
print("ENVIRONMENT CHECK")
print("=" * 60)
api_key = os.getenv('OPENAI_API_KEY', '')
print(f"  OPENAI_API_KEY set: {bool(api_key)}")
print(f"  OPENAI_API_KEY prefix: {api_key[:15]}..." if api_key else "  OPENAI_API_KEY: NOT SET")
print(f"  OPENAI_API_BASE: {os.getenv('OPENAI_API_BASE', 'NOT SET')}")
print(f"  LLM_MODEL: {os.getenv('LLM_MODEL', 'NOT SET')}")
print()

print("=" * 60)
print("CHROMADB CHECK")
print("=" * 60)
from services.rag_service import RAGService
rag = RAGService()
count = rag.collection.count()
print(f"  Collection name: {rag.collection_name}")
print(f"  Document count: {count}")
print(f"  llm_use_openai_client: {rag.llm_use_openai_client}")
print()

if count > 0:
    print("=" * 60)
    print("SEARCH TEST: 'What is RAG?'")
    print("=" * 60)
    docs = rag.search_documents("What is RAG?", n_results=3)
    print(f"  Found {len(docs)} documents")
    for d in docs:
        print(f"    - [{d['source']}] score={d['score']:.4f}  content={d['content'][:80]}...")
    print()

    print("=" * 60)
    print("LLM GENERATION TEST")
    print("=" * 60)
    try:
        answer = rag.generate_response("What is RAG?", context=docs, max_tokens=200)
        print(f"  Answer (first 300 chars): {answer[:300]}")
    except Exception as e:
        print(f"  LLM ERROR: {e}")
else:
    print("  WARNING: No documents in collection! Run seed_documents.py first.")

print()
print("Done.")
