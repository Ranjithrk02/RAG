#!/usr/bin/env python3
"""Seed the RAG system with sample documents"""
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from services.rag_service import RAGService

def seed_documents():
    """Add sample documents to the knowledge base"""
    rag_service = RAGService()
    
    documents = [
        {
            "id": "doc_ai_basics",
            "content": "Artificial Intelligence (AI) is the simulation of human intelligence processes by machines, especially computer systems. These processes include learning, reasoning, and self-correction. AI has applications in healthcare, finance, transportation, and many other fields. Machine learning and deep learning are subsets of AI that enable systems to learn from data without explicit programming.",
            "metadata": {"source": "AI Basics", "type": "educational", "category": "AI"}
        },
        {
            "id": "doc_rag_systems",
            "content": "Retrieval-Augmented Generation (RAG) systems combine the power of retrieval-based search with generative language models. RAG systems first retrieve relevant documents from a knowledge base based on a user query, then use those documents as context for a language model to generate accurate and contextually grounded responses. This approach reduces hallucinations and improves factual accuracy in AI systems.",
            "metadata": {"source": "RAG Overview", "type": "technical", "category": "Systems"}
        },
        {
            "id": "doc_machine_learning",
            "content": "Machine Learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed. There are three main types: supervised learning (with labeled data), unsupervised learning (finding patterns in unlabeled data), and reinforcement learning (learning through interactions and rewards). Common algorithms include decision trees, neural networks, and support vector machines.",
            "metadata": {"source": "Machine Learning Guide", "type": "educational", "category": "ML"}
        },
        {
            "id": "doc_deep_learning",
            "content": "Deep Learning is a specialized subset of machine learning based on neural networks with multiple layers. These neural networks, called deep neural networks, can learn complex patterns in large amounts of data. Deep learning powers many modern applications including image recognition, natural language processing, and speech recognition. Convolutional Neural Networks (CNNs) and Recurrent Neural Networks (RNNs) are common architectures.",
            "metadata": {"source": "Deep Learning Fundamentals", "type": "technical", "category": "DL"}
        },
        {
            "id": "doc_nlp",
            "content": "Natural Language Processing (NLP) is a branch of AI focused on enabling computers to understand, interpret, and generate human language in a meaningful way. Key NLP tasks include sentiment analysis, named entity recognition, machine translation, and question answering. Large language models like GPT and BERT have revolutionized NLP by achieving state-of-the-art performance on various language understanding tasks.",
            "metadata": {"source": "NLP Essentials", "type": "technical", "category": "NLP"}
        },
        {
            "id": "doc_transformers",
            "content": "Transformers are a type of neural network architecture introduced in 2017 that revolutionized natural language processing. The key innovation is the attention mechanism, which allows the model to focus on relevant parts of the input sequence. Transformer-based models like BERT, GPT, and T5 have achieved state-of-the-art results on numerous NLP benchmarks and are the foundation of modern large language models.",
            "metadata": {"source": "Transformer Architecture", "type": "technical", "category": "Architecture"}
        }
    ]
    
    print("Seeding RAG system with sample documents...")
    for doc in documents:
        try:
            rag_service.add_document(
                document_id=doc["id"],
                content=doc["content"],
                metadata=doc["metadata"]
            )
            print(f"[+] Added: {doc['metadata']['source']}")
        except Exception as e:
            print(f"[-] Failed to add {doc['id']}: {e}")
    
    print("\n[SUCCESS] All documents added to the knowledge base!")

if __name__ == "__main__":
    seed_documents()
