# RAG Agentic AI Model

A Retrieval-Augmented Generation (RAG) agentic AI model with Python backend and web interface.

## Overview

This project implements a RAG system that combines retrieval from knowledge bases with generative AI capabilities. The system includes:

- **Backend**: Python-based RAG engine with document processing, vector storage, and LLM integration
- **Frontend**: Web interface for interacting with the RAG system
- **Agentic Features**: Autonomous reasoning and tool usage capabilities

## Project Structure

```
RAG-Agentic-AI/
├── backend/
│   ├── app.py              # Main FastAPI application
│   ├── models/            # Data models
│   ├── services/          # Core RAG services
│   ├── utils/             # Utility functions
│   └── static/            # Static files
├── frontend/
│   ├── public/            # Static assets
│   ├── src/              # Source code
│   │   ├── components/   # React components
│   │   ├── pages/        # Page components
│   │   ├── services/     # API services
│   │   └── hooks/        # Custom hooks
│   └── index.html         # Main entry point
└── requirements.txt       # Python dependencies
└── package.json          # Node.js dependencies
```

## Features

- Document ingestion and processing
- Vector database integration (ChromaDB)
- LLM integration (OpenAI/Anthropic)
- Agentic reasoning capabilities
- Web-based chat interface
- Real-time document search
- Context-aware responses

## Installation

1. Clone the repository
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the application:
   ```bash
   cd backend && python app.py
   ```

## Usage

Start the RAG system with:
```bash
python backend/app.py
```

Open your browser and navigate to `http://localhost:8000` to access the web interface.

## Configuration

Environment variables:
- `OPENAI_API_KEY`: OpenAI API key (optional)
- `OPENAI_API_BASE`: Base URL for OpenAI-compatible API (optional)
- `LLM_MODEL`: Model name for chat completions (optional)
- `ANTHROPIC_API_KEY`: Anthropic API key (optional)
- `CHROMA_DB_PATH`: Path to ChromaDB storage
- `EMBEDDING_MODEL`: Model for text embeddings

To use a local NVIDIA NIM endpoint, set:
- `OPENAI_API_BASE=http://0.0.0.0:8000/v1`
- `LLM_MODEL=moonshotai/kimi-k2.6`

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test your changes
5. Submit a pull request

## License

This project is licensed under the MIT License.