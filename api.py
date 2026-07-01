"""
FastAPI layer: exposes the RAG pipeline as HTTP endpoints.

Run:
    uvicorn api:app --reload

Endpoints:
    GET  /health        → system status
    POST /ingest        → re-index all docs in sample_docs/
    POST /upload        → upload a .txt file and re-index
    POST /search        → ask a question against the knowledge base
"""

import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ingest import ingest_folder
from search import search as rag_search

load_dotenv()

app = FastAPI(title="RAG Document Pipeline", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.post("/ingest")
def ingest_documents():
    """Re-index every document in the sample_docs/ folder."""
    try:
        ingest_folder()
        return {"status": "ok", "message": "Documents ingested successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a .txt file into the knowledge base and re-index."""
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files are supported.")

    dest = Path("sample_docs") / file.filename
    dest.parent.mkdir(exist_ok=True)

    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    ingest_folder()
    return {"status": "ok", "file": file.filename}


@app.post("/search")
def query_knowledge_base(body: QueryRequest):
    """Ask a question. Returns a grounded answer + source documents."""
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return rag_search(body.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
