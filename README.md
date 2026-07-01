# RAG Document Pipeline

A production-ready Retrieval-Augmented Generation (RAG) pipeline built with Python, ChromaDB, and Claude (Anthropic). Upload documents, ask questions in natural language, and get grounded answers with source attribution.

## Architecture

```
Documents (.txt / .pdf)
        |
   [ ingest.py ]
        |
  ChromaDB (local vector store)
        |
   [ search.py ]  <-- query embedding + similarity search
        |
  Claude Haiku  <-- grounded generation with retrieved context
        |
   [ api.py ]  <-- FastAPI HTTP layer
        |
  /search  /upload  /ingest
```

## Features

- **Document ingestion**: chunks text files into overlapping segments, embeds with sentence-transformers, stores in ChromaDB
- **Semantic search**: retrieves top-K most relevant chunks per query using cosine similarity
- **Grounded answers**: Claude generates responses using *only* the retrieved context — no hallucination
- **Source attribution**: every answer includes which document(s) it came from
- **REST API**: FastAPI endpoints for ingestion, file upload, and querying
- **Multi-tenant ready**: collection-per-tenant isolation pattern included in design

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| API | FastAPI + Uvicorn |
| Vector DB | ChromaDB (local, persistent) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| LLM | Claude Haiku (Anthropic) |
| Config | python-dotenv |

## Setup

### 1. Clone and install

```bash
git clone https://github.com/daniel-guerrero-ai-dev/rag-document-pipeline.git
cd rag-document-pipeline
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Add your Anthropic API key to .env
```

### 3. Ingest documents

```bash
python ingest.py
```

### 4. Ask a question (CLI)

```bash
python search.py
# Question: What is RAG?
```

### 5. Run the API

```bash
uvicorn api:app --reload
# API docs: http://localhost:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | System status |
| POST | `/ingest` | Re-index all docs in sample_docs/ |
| POST | `/upload` | Upload a .txt file and re-index |
| POST | `/search` | Ask a question, get a grounded answer |

### Example request

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between RAG and fine-tuning?"}'
```

### Example response

```json
{
  "answer": "RAG retrieves relevant documents at query time to ground the model's response, while fine-tuning bakes knowledge into the model's weights during training. RAG is preferred when the knowledge base changes frequently or when source attribution is required.",
  "sources": ["ai_knowledge_base.txt"],
  "chunks_retrieved": 3
}
```

## Key Design Decisions

- **ChromaDB local**: zero-infrastructure setup for demos; swap for Pinecone/Weaviate in production
- **Chunk overlap**: 50-char overlap between chunks prevents cutting sentences mid-thought
- **Strict grounding prompt**: Claude is instructed to answer *only* from context, preventing hallucination
- **Collection reset on ingest**: avoids duplicate chunks when documents are updated

## Author

Daniel Guerrero — AI Systems Builder  
LinkedIn: https://www.linkedin.com/in/danielguerrero-warrior-agency  
GitHub: https://github.com/daniel-guerrero-ai-dev
