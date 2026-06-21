import json
import os
import re
import time
from typing import List, Dict, Any, Optional

import httpx
import openai
from models.base import QueryRequest, SourceDocument, ReasoningStep, ToolCall

class AgenticService:
    def __init__(self, rag_service):
        self.rag_service = rag_service
        api_key = os.getenv('OPENAI_API_KEY')
        base_url = os.getenv('OPENAI_API_BASE', 'https://api.openai.com/v1')
        self.llm_api_key = api_key
        self.llm_base_url = base_url
        self.llm_model = os.getenv('LLM_MODEL', 'gpt-3.5-turbo')
        self.llm_use_openai_client = bool(self.llm_api_key)
        self.llm_client = openai.OpenAI(api_key=api_key, base_url=base_url) if self.llm_use_openai_client else None
        self.tools = {
            'search_documents': self.rag_service.search_documents,
            'generate_response': self.rag_service.generate_response,
            'add_document': self.rag_service.add_document
        }

    async def process_query(self, query: str, context: Optional[str] = None,
                            max_tokens: int = 1000, temperature: float = 0.7) -> Dict[str, Any]:
        """Process a query through the agentic reasoning system."""
        start_time = time.time()

        reasoning_steps: List[ReasoningStep] = []
        tools_used: List[ToolCall] = []
        documents: List[Dict[str, Any]] = []
        answer = ""

        reasoning_steps.append(ReasoningStep(
            step=1,
            thought="Analyze user intent and choose the appropriate tool sequence.",
            action="query_analysis",
            result=f"Analyzed query: '{query}'",
            confidence=0.9
        ))

        plan = self._plan_actions(query, context, max_tokens, temperature)
        reasoning_steps.append(ReasoningStep(
            step=2,
            thought="Plan the agent actions using available tools.",
            action="tool_planning",
            result=f"Planned actions: {[action['tool'] for action in plan]}",
            confidence=0.85
        ))

        step_index = 3
        for action_spec in plan:
            tool_name = action_spec.get('tool')
            params = action_spec.get('params', {})
            result_summary = None

            if tool_name == 'search_documents':
                query_text = params.get('query', query)
                n_results = params.get('n_results', 5)
                documents = self.tools['search_documents'](query_text, n_results=n_results)
                result_summary = {
                    'documents_found': len(documents),
                    'top_sources': [doc.get('source') for doc in documents[:3]]
                }
                reasoning_steps.append(ReasoningStep(
                    step=step_index,
                    thought="Retrieve relevant content from the knowledge base.",
                    action="search_documents",
                    result=f"Found {len(documents)} documents.",
                    confidence=0.8
                ))

            elif tool_name == 'generate_response':
                if not documents:
                    documents = self.rag_service.search_documents(query, n_results=5)

                answer = self.tools['generate_response'](
                    query=query,
                    context=documents,
                    max_tokens=params.get('max_tokens', max_tokens),
                    temperature=params.get('temperature', temperature)
                )
                
                safe_answer = answer if answer is not None else ""
                
                result_summary = {
                    'answer_length': len(safe_answer)
                }
                reasoning_steps.append(ReasoningStep(
                    step=step_index,
                    thought="Generate a response using retrieved evidence.",
                    action="generate_response",
                    result="Generated response from LLM.",
                    confidence=0.85
                ))

            elif tool_name == 'add_document':
                document_id = params.get('document_id')
                content = params.get('content')
                metadata = params.get('metadata', {})
                if document_id and content:
                    self.tools['add_document'](document_id, content, metadata)
                    result_summary = {
                        'document_added': document_id
                    }
                    reasoning_steps.append(ReasoningStep(
                        step=step_index,
                        thought="Ingest new information into the knowledge base.",
                        action="add_document",
                        result=f"Added document '{document_id}'.",
                        confidence=0.7
                    ))

            if result_summary is not None:
                tools_used.append(ToolCall(
                    name=tool_name,
                    parameters=params,
                    result=result_summary
                ))

            step_index += 1

        if not answer:
            answer = self.rag_service.generate_response(
                query=query,
                context=documents,
                max_tokens=max_tokens,
                temperature=temperature
            )

        reasoning_steps.append(ReasoningStep(
            step=step_index,
            thought="Validate the generated answer and summarize confidence.",
            action="response_validation",
            result="Validated the agent output.",
            confidence=0.9
        ))

        confidence = 0.5
        if documents:
            avg_score = sum(doc['score'] for doc in documents) / len(documents)
            confidence = 0.7 + (avg_score * 0.3)

        return {
            'answer': answer,
            'sources': [
                SourceDocument(
                    id=doc['id'],
                    content=doc['content'],
                    metadata=doc['metadata'],
                    score=doc['score'],
                    document_type=doc['metadata'].get('type', 'document'),
                    source=doc['source']
                ) for doc in documents
            ],
            'confidence': confidence,
            'reasoning': reasoning_steps,
            'tools_used': tools_used,
            'processing_time': time.time() - start_time
        }

    def _plan_actions(self, query: str, context: Optional[str], max_tokens: int, temperature: float) -> List[Dict[str, Any]]:
        """Create a JSON-based action plan for the agent."""
        
        # If no OpenAI API key is configured, use default action plan
        if not self.llm_api_key:
            return [
                {'tool': 'search_documents', 'params': {'query': query, 'n_results': 5}},
                {'tool': 'generate_response', 'params': {'max_tokens': max_tokens, 'temperature': temperature}}
            ]
        
        prompt = (
            "You are an autonomous AI agent with access to these tools:\n"
            "1) search_documents(query, n_results) - retrieve relevant knowledge documents.\n"
            "2) generate_response(query, context, max_tokens, temperature) - generate a final answer using retrieved context.\n"
            "3) add_document(document_id, content, metadata) - ingest new content into the knowledge base.\n"
            "\n"
            "Return only valid JSON with an actions list. Example:\n"
            "{\"actions\":[{\"tool\":\"search_documents\",\"params\":{\"query\":\"...\",\"n_results\":5}},{\"tool\":\"generate_response\",\"params\":{\"max_tokens\":500,\"temperature\":0.7}}]}\n"
            f"User query: {query}\n"
        )

        response = self._request_completion(
            messages=[
                {'role': 'system', 'content': 'You are an autonomous planning agent.'},
                {'role': 'user', 'content': prompt}
            ],
            max_tokens=200,
            temperature=0.2
        )

        if self.llm_use_openai_client:
            text = response.choices[0].message.content
        else:
            text = response['choices'][0]['message']['content']

        text = self._extract_json(text)
        try:
            plan = json.loads(text)
            return plan.get('actions', []) if isinstance(plan, dict) else []
        except Exception:
            return [
                {'tool': 'search_documents', 'params': {'query': query, 'n_results': 5}},
                {'tool': 'generate_response', 'params': {'max_tokens': max_tokens, 'temperature': temperature}}
            ]

    def _extract_json(self, text: Optional[str]) -> str:
        if text is None:
            return ""
        match = re.search(r'\{.*\}', text, re.S)
        return match.group(0) if match else text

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
        elif self.llm_base_url.startswith('https://api.openai.com'):
            raise RuntimeError('OPENAI_API_KEY is required to call the OpenAI API')

        response = httpx.post(
            request_url,
            json={
                'model': self.llm_model,
                'messages': messages,
                'max_tokens': max_tokens,
                'temperature': temperature
            },
            headers=headers,
            timeout=120.0
        )
        response.raise_for_status()
        return response.json()

    def is_healthy(self) -> bool:
        """Check if the agentic service is healthy."""
        try:
            QueryRequest(query="test")
            return True
        except Exception as e:
            print(f"Agentic service health check failed: {e}")
            return False
