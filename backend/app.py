from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
from typing import List, Optional
import uvicorn
import sys
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Add backend directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.base import QueryRequest, QueryResponse, IngestRequest
from services.ragflow_adapter import RagflowAdapter
from services.agentic_service import AgenticService

app = FastAPI(
    title="RAG Agentic AI Model",
    description="A Retrieval-Augmented Generation agentic AI model with document processing and reasoning capabilities",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://localhost:8000", "http://localhost:8001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services using the advanced adapter
rag_adapter = RagflowAdapter()
rag_service = rag_adapter.rag
agentic_service = AgenticService(rag_service)

# Mount static files using absolute path
backend_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(backend_dir, 'static')
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Serve built UI (if built) under /ui
ui_static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'frontend', 'ragflow_ui', 'dist'))
if os.path.isdir(ui_static_dir):
    app.mount("/ui", StaticFiles(directory=ui_static_dir), name="ui")

@app.get("/")
async def root():
    index_path = os.path.join(backend_dir, '..', 'frontend', 'index.html')
    return FileResponse(index_path)

# ---------------------------------------------------------------------------
# Ingestion endpoint
# ---------------------------------------------------------------------------

@app.post("/ingest")
async def ingest(request: IngestRequest):
    """Bulk ingest documents into the ChromaDB collection.

    The request body must contain a ``documents`` list where each element has
    the keys ``id`` (unique identifier), ``content`` (raw text), and optional
    ``metadata`` (a free‑form dictionary). The endpoint adds each document to
    the RAG service and returns a simple status payload.
    """
    try:
        total_chunks = 0
        for doc in request.documents:
            doc_id = doc.get("id")
            content = doc.get("content")
            metadata = doc.get("metadata", {})
            if not doc_id or not content:
                raise ValueError("Each document must contain 'id' and 'content'.")
            
            # Use RagflowAdapter's ingest_document to chunk content correctly
            chunks_created = rag_adapter.ingest_document(
                source=doc_id,
                content=content,
                metadata=metadata
            )
            total_chunks += chunks_created
            
        return {"status": "ok", "ingested_documents": len(request.documents), "total_chunks_created": total_chunks}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query(request: QueryRequest) -> QueryResponse:
    """Process a query through the RAG system with agentic reasoning"""
    try:
        # Process through agentic service
        result = await agentic_service.process_query(
            query=request.query,
            context=request.context,
            max_tokens=request.max_tokens,
            temperature=request.temperature
        )
        
        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            confidence=result["confidence"],
            reasoning=result["reasoning"],
            tools_used=result["tools_used"],
            processing_time=result.get("processing_time", 0.0)
        )
    except Exception as e:
        # Log the full traceback for debugging
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents")
async def list_documents():
    """List all documents currently stored in ChromaDB"""
    try:
        results = rag_service.collection.get(include=["metadatas", "documents"])
        documents = []
        if results and "ids" in results:
            for idx, doc_id in enumerate(results["ids"]):
                metadata = results["metadatas"][idx] if results["metadatas"] and idx < len(results["metadatas"]) else {}
                content = results["documents"][idx] if results["documents"] and idx < len(results["documents"]) else ""
                documents.append({
                    "id": doc_id,
                    "content": content,
                    "metadata": metadata,
                    "source": metadata.get("source", doc_id) if metadata else doc_id
                })
        return {"status": "ok", "documents": documents}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document from ChromaDB by ID"""
    try:
        # Delete document chunks associated with this source/ID from collection
        # Note: If they are chunked, the source is typically stored in the metadata.
        # Let's check how ingestion works:
        # rag_adapter.ingest_document stores chunk ids as source_chunkindex.
        # But we can delete either by id, or delete chunks matching metadata['source'].
        # Let's delete both the exact id and any items that have metadata source matching doc_id.
        rag_service.collection.delete(ids=[doc_id])
        # Also delete where source metadata matches the doc_id to clear all chunks
        try:
            rag_service.collection.delete(where={"source": doc_id})
        except Exception:
            pass # ignore if where clause is unsupported or fails
            
        return {"status": "ok", "deleted": doc_id}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "rag_service": rag_service.is_healthy(),
        "agentic_service": agentic_service.is_healthy()
    }

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)