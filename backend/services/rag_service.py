import os
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import openai
from services.llm_service import LLMService
import httpx
import os
from sentence_transformers import SentenceTransformer
import time

class RAGService:
    def __init__(self):
        # Disable ChromaDB telemetry to avoid noisy errors in the console.
        # The library respects the CHROMADB_TELEMETRY environment variable.
        os.environ.setdefault("CHROMADB_TELEMETRY", "FALSE")
        # Use a persistent local directory so documents survive server restarts
        # and are shared across processes (seed scripts, server, tests).
        persist_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'chroma_data')
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
        self.collection = None
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.llm_api_key = os.getenv('OPENAI_API_KEY')
        self.llm_base_url = os.getenv('OPENAI_API_BASE', 'https://api.openai.com/v1')
        self.llm_use_openai_client = bool(self.llm_api_key)
        self.llm_service = LLMService()
        if self.llm_use_openai_client:
            self.llm_client = openai.OpenAI(api_key=self.llm_api_key, base_url=self.llm_base_url)
        self.llm_model = os.getenv('LLM_MODEL', 'gpt-3.5-turbo')
        self.collection_name = "rag_documents"
        self._ensure_collection()
    
    def _ensure_collection(self):
        """Ensure the ChromaDB collection exists"""
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "RAG documents for agentic AI"}
        )
    
    def add_document(self, document_id: str, content: str, metadata: Dict[str, Any] = None):
        """Add a document to the knowledge base"""
        if metadata is None:
            metadata = {}
        
        embedding = self.embedding_model.encode(content).tolist()
        
        self.collection.add(
            ids=[document_id],
            documents=[content],
            metadatas=[metadata],
            embeddings=[embedding]
        )
    
    def search_documents(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Search for relevant documents using semantic similarity"""
        query_embedding = self.embedding_model.encode(query).tolist()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=['documents', 'metadatas', 'distances']
        )
        
        documents = []
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        )):
            documents.append({
                'id': f"doc_{i}",
                'content': doc,
                'metadata': metadata,
                'score': 1.0 - distance,  # Convert distance to similarity score
                'source': metadata.get('source', 'unknown')
            })
        
        return documents
    
    def _request_completion(self, messages: List[Dict[str, str]], max_tokens: int, temperature: float) -> Any:
        if self.llm_use_openai_client:
            return self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )

        request_url = f"{self.llm_base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.llm_api_key:
            headers["Authorization"] = f"Bearer {self.llm_api_key}"

        response = httpx.post(
            request_url,
            json={
                "model": self.llm_model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature
            },
            headers=headers,
            timeout=120.0
        )
        response.raise_for_status()
        return response.json()

    def generate_response(self, query: str, context: List[Dict[str, Any]], max_tokens: int = 1000, temperature: float = 0.7) -> str:
        """Generate a response using the LLM with context, or provide a summary if no LLM is configured"""
        context_text = "\n\n".join([doc['content'] for doc in context])
        
        # If no LLM is configured, provide a context-aware fallback response
        if not self.llm_use_openai_client:
            summary = context_text[:500] + "..." if len(context_text) > 500 else context_text
            return f"Based on the retrieved documents:\n\n{summary}\n\nFor a full LLM-generated response, please configure OPENAI_API_KEY environment variable."
        
        if context_text.strip():
            prompt = f"""You are a helpful AI assistant. Use the following context to answer the user's question. If the context is not relevant, answer using your general knowledge or ask for clarification.

Context:
{context_text}

Question: {query}

Answer:"""
            system_prompt = "You are a helpful AI assistant that answers questions based on the provided context."
        else:
            prompt = f"""You are a helpful AI assistant. 

Question: {query}

Answer:"""
            system_prompt = "You are a helpful conversational AI assistant."

        # Attempt to get a response from the LLM; if it fails, fall back to a context-only answer
        try:
            response = self.llm_service.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response

        except Exception as e:
            # Log the error and return a fallback response using the retrieved context
            print(f"LLM generation failed: {e}")
            summary = context_text[:500] + "..." if len(context_text) > 500 else context_text
            return f"Based on the retrieved documents:\n\n{summary}\n\n(LLM generation failed – please check your OPENAI_API_KEY and model configuration.)"
    
    def is_healthy(self) -> bool:
        """Check if the RAG service is healthy"""
        try:
            # Test basic functionality using a single embedding vector
            test_embedding = self.embedding_model.encode("health check")
            if isinstance(test_embedding, list) and len(test_embedding) > 0 and isinstance(test_embedding[0], (list, tuple)):
                test_embedding = test_embedding[0]
            test_embedding = [float(x) for x in test_embedding]

            self.collection.add(
                ids=["health_check"],
                documents=["health check"],
                embeddings=[test_embedding]
            )
            
            results = self.collection.query(
                query_embeddings=[test_embedding],
                n_results=1,
                include=['documents', 'distances']
            )
            
            # Clean up test document
            self.collection.delete(ids=["health_check"])
            
            return True
        except Exception as e:
            print(f"RAG service health check failed: {e}")
            return False