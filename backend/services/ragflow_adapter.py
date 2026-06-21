"""
RAGFlow-Inspired Adapter Module
================================

Wraps and extends the existing RAGService with features inspired by the
ragflow-main codebase:

  - **Query decomposition** – Break complex queries into sub-questions and
    merge results (inspired by ragflow ``agent/component/llm.py``).
  - **Hybrid scoring** – Combine ChromaDB cosine-similarity with BM25-style
    keyword overlap (inspired by ragflow ``rag/nlp/query.py``).
  - **Citation extraction** – Return traceable citation snippets alongside
    the generated answer (inspired by ragflow citation grounding).
  - **Document chunking helper** – Utility to split large documents before
    ingestion (inspired by ragflow ``rag/flow/chunker``).
"""

from __future__ import annotations

import math
import re
import textwrap
import time
import uuid
from collections import Counter
from typing import Any, Dict, List, Optional

from services.rag_service import RAGService
from services.llm_service import LLMService


# ---------------------------------------------------------------------------
# Utility: lightweight BM25-style keyword scorer
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    """Lowercase split on non-alphanumeric boundaries."""
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) > 1]


def bm25_score(query_tokens: List[str], doc_tokens: List[str],
               k1: float = 1.5, b: float = 0.75, avg_dl: float = 200.0) -> float:
    """Simple single-document BM25 relevance score."""
    dl = len(doc_tokens)
    tf_map = Counter(doc_tokens)
    score = 0.0
    for qt in query_tokens:
        tf = tf_map.get(qt, 0)
        if tf == 0:
            continue
        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * dl / max(avg_dl, 1))
        score += numerator / denominator
    return score


# ---------------------------------------------------------------------------
# Utility: document chunker (inspired by ragflow flow/chunker)
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> List[str]:
    """Split *text* into overlapping chunks of roughly *chunk_size* characters.

    Each chunk overlaps with the previous one by *overlap* characters so that
    context is not lost at boundaries.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        # Try to break at a sentence boundary within the last 20 % of the chunk
        cutoff = int(chunk_size * 0.8)
        last_period = chunk.rfind(".", cutoff)
        if last_period > cutoff:
            end = start + last_period + 1
            chunk = text[start:end]

        chunks.append(chunk.strip())
        start = end - overlap  # slide back by overlap
        if start < 0:
            start = 0
        if end >= len(text):
            break
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Citation extractor
# ---------------------------------------------------------------------------

def extract_citations(answer: str, sources: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
    """Return the *top_k* source documents most relevant to *answer*.

    Each returned citation dict contains:
      - ``source``: the human-readable source name
      - ``snippet``: the first ~200 chars of the document
      - ``relevance``: a 0-1 keyword-overlap score vs the answer
    """
    answer_toks = set(_tokenize(answer))
    scored: List[tuple] = []
    for src in sources:
        doc_toks = set(_tokenize(src.get("content", "")))
        if not doc_toks:
            continue
        overlap = len(answer_toks & doc_toks)
        relevance = overlap / max(len(answer_toks), 1)
        scored.append((relevance, src))

    scored.sort(key=lambda x: x[0], reverse=True)
    citations = []
    for rel, src in scored[:top_k]:
        content = src.get("content", "")
        citations.append({
            "source": src.get("source", src.get("metadata", {}).get("source", "unknown")),
            "snippet": (content[:200] + "…") if len(content) > 200 else content,
            "relevance": round(rel, 4),
        })
    return citations


# ---------------------------------------------------------------------------
# Main adapter class
# ---------------------------------------------------------------------------

class RagflowAdapter:
    """High-level façade that adds ragflow-inspired capabilities on top of
    the existing ``RAGService`` and ``LLMService``.
    """

    def __init__(self, rag_service: RAGService | None = None):
        self.rag = rag_service or RAGService()
        self.llm = LLMService()

    # ------------------------------------------------------------------ #
    # 1. Hybrid search: vector similarity + keyword scoring
    # ------------------------------------------------------------------ #

    def hybrid_search(self, query: str, n_results: int = 5,
                      vector_weight: float = 0.7,
                      keyword_weight: float = 0.3) -> List[Dict[str, Any]]:
        """Retrieve documents using a weighted blend of vector cosine
        similarity and BM25-style keyword scores.

        The *score* field in each returned document is the combined score.
        """
        # Vector retrieval from ChromaDB (existing path)
        vector_docs = self.rag.search_documents(query, n_results=n_results)

        query_tokens = _tokenize(query)

        for doc in vector_docs:
            doc_tokens = _tokenize(doc.get("content", ""))
            kw_score = bm25_score(query_tokens, doc_tokens)
            # Normalise keyword score to 0-1 range (simple sigmoid-like)
            kw_norm = 1 - (1 / (1 + kw_score))
            # Combine
            vec_score = doc.get("score", 0.0)
            doc["vector_score"] = vec_score
            doc["keyword_score"] = round(kw_norm, 4)
            doc["score"] = round(vec_score * vector_weight + kw_norm * keyword_weight, 4)

        # Re-sort by combined score descending
        vector_docs.sort(key=lambda d: d["score"], reverse=True)
        return vector_docs

    # ------------------------------------------------------------------ #
    # 2. Query decomposition (inspired by ragflow agent/component/llm)
    # ------------------------------------------------------------------ #

    def decompose_query(self, query: str) -> List[str]:
        """Use the LLM to break a complex query into 2-4 simpler sub-questions.

        Falls back to just the original query if the LLM is unavailable or
        the query is already simple enough.
        """
        if len(query.split()) < 6:
            return [query]

        prompt = textwrap.dedent(f"""\
            Break the following complex question into 2-4 simpler, independent
            sub-questions that can each be answered separately. Return ONLY a
            JSON array of strings, nothing else.

            Question: {query}
        """)

        try:
            raw = self.llm.chat_completion(
                messages=[
                    {"role": "system", "content": "You decompose questions into sub-questions. Reply with a JSON array of strings only."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=300,
                temperature=0.2,
            )
            # Try to parse JSON array
            import json
            match = re.search(r"\[.*\]", raw, re.S)
            if match:
                subs = json.loads(match.group(0))
                if isinstance(subs, list) and all(isinstance(s, str) for s in subs):
                    return subs[:4]
        except Exception:
            pass

        return [query]

    # ------------------------------------------------------------------ #
    # 3. Agentic RAG pipeline (the main entry point)
    # ------------------------------------------------------------------ #

    def agentic_query(self, query: str, *,
                      max_tokens: int = 1000,
                      temperature: float = 0.7,
                      use_decomposition: bool = True,
                      n_results: int = 5) -> Dict[str, Any]:
        """Full agentic RAG pipeline:

        1. (Optional) Decompose the query into sub-questions.
        2. For each sub-question run hybrid search.
        3. Merge and deduplicate retrieved documents.
        4. Generate a unified answer with citations.
        5. Return answer, sources, citations, and metadata.
        """
        start = time.time()

        # Step 1 – decompose
        sub_queries = self.decompose_query(query) if use_decomposition else [query]

        # Step 2 – retrieve per sub-query
        all_docs: Dict[str, Dict[str, Any]] = {}  # keyed by doc id to dedup
        for sq in sub_queries:
            docs = self.hybrid_search(sq, n_results=n_results)
            for d in docs:
                did = d.get("id", str(uuid.uuid4()))
                if did not in all_docs or d["score"] > all_docs[did]["score"]:
                    all_docs[did] = d

        merged_docs = sorted(all_docs.values(), key=lambda x: x["score"], reverse=True)[:n_results]

        # Step 3 – generate answer
        context_text = "\n\n---\n\n".join(
            f"[Source: {d.get('source', 'unknown')}]\n{d['content']}"
            for d in merged_docs
        )

        system_prompt = (
            "You are a precise, citation-aware RAG assistant. "
            "Answer the user's question using ONLY the provided context. "
            "If the context is insufficient, say so. "
            "Include inline references like [Source: …] when quoting."
        )
        user_prompt = f"Context:\n{context_text}\n\n---\nQuestion: {query}\n\nAnswer:"

        try:
            answer = self.llm.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as e:
            summary = context_text[:600] + "…" if len(context_text) > 600 else context_text
            answer = (
                f"Based on the retrieved documents:\n\n{summary}\n\n"
                f"(LLM generation failed: {e})"
            )

        # Step 4 – extract citations
        citations = extract_citations(answer, merged_docs, top_k=3)

        elapsed = time.time() - start

        return {
            "answer": answer,
            "sources": merged_docs,
            "citations": citations,
            "sub_queries": sub_queries,
            "processing_time": round(elapsed, 3),
        }

    # ------------------------------------------------------------------ #
    # 4. Bulk ingest with automatic chunking
    # ------------------------------------------------------------------ #

    def ingest_document(self, source: str, content: str,
                        metadata: Optional[Dict[str, Any]] = None,
                        chunk_size: int = 512, overlap: int = 64) -> int:
        """Chunk *content* and ingest every chunk into ChromaDB.

        Returns the number of chunks created.
        """
        metadata = metadata or {}
        metadata["source"] = source

        chunks = chunk_text(content, chunk_size=chunk_size, overlap=overlap)
        for i, chunk in enumerate(chunks):
            doc_id = f"{source.replace(' ', '_').lower()}_{uuid.uuid4().hex[:8]}_chunk{i}"
            chunk_meta = {**metadata, "chunk_index": i, "total_chunks": len(chunks)}
            self.rag.add_document(document_id=doc_id, content=chunk, metadata=chunk_meta)

        return len(chunks)
