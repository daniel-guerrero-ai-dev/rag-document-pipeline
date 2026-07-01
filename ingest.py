"""
Ingestion pipeline: reads .txt documents, splits them into chunks,
and stores vector embeddings in a local ChromaDB collection.

Run once (or whenever you add new documents):
    python ingest.py
"""

import chromadb
from pathlib import Path

DOCS_FOLDER = "sample_docs"
COLLECTION_NAME = "knowledge_base"
CHUNK_SIZE = 500      # characters per chunk
CHUNK_OVERLAP = 50    # overlap between consecutive chunks


def chunk_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end].strip())
        start = end - CHUNK_OVERLAP
    return [c for c in chunks if c]


def ingest_folder(folder: str = DOCS_FOLDER):
    client = chromadb.PersistentClient(path=".chromadb")

    # Reset collection on each run to avoid duplicate chunks
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    doc_count = 0
    chunk_count = 0

    for filepath in Path(folder).glob("**/*.txt"):
        text = filepath.read_text(encoding="utf-8")
        chunks = chunk_text(text)

        ids = [f"{filepath.stem}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"source": filepath.name, "chunk_index": i} for i in range(len(chunks))]

        collection.add(documents=chunks, ids=ids, metadatas=metadatas)
        doc_count += 1
        chunk_count += len(chunks)
        print(f"  ✓ {filepath.name} → {len(chunks)} chunks")

    print(f"\nDone: {doc_count} documents · {chunk_count} chunks stored in ChromaDB.")


if __name__ == "__main__":
    print(f"Reading documents from '{DOCS_FOLDER}/' ...\n")
    ingest_folder()
