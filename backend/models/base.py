from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime

class QueryRequest(BaseModel):
    query: str
    context: Optional[str] = None
    max_tokens: Optional[int] = 1000
    temperature: Optional[float] = 0.7
    session_id: Optional[str] = None

class SourceDocument(BaseModel):
    id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    document_type: str
    source: str

class ReasoningStep(BaseModel):
    step: int
    thought: str
    action: str
    result: str
    confidence: float

class ToolCall(BaseModel):
    name: str
    parameters: Dict[str, Any]
    result: Any

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceDocument]
    confidence: float
    reasoning: List[ReasoningStep]
    tools_used: List[ToolCall]
    processing_time: float
    session_id: Optional[str] = None

class Document(BaseModel):
    id: str
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None
    created_at: datetime = datetime.now()
    updated_at: datetime = datetime.now()

class ChatMessage(BaseModel):
    role: str  # "user", "assistant", "system"
    content: str
    timestamp: datetime = datetime.now()
    metadata: Dict[str, Any] = {}

# New model for ingesting documents via the API
class IngestRequest(BaseModel):
    """Payload for bulk document ingestion.

    ``documents`` is a list where each item contains an ``id`` (unique identifier),
    ``content`` (the raw text), and optional ``metadata`` (a free‑form dict).
    """
    documents: List[Dict[str, Any]]