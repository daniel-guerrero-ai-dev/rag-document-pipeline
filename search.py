"""
Core RAG logic:
  1. Embed the question via ChromaDB's default embedding model
  2. Retrieve the TOP_K most relevant chunks from the vector store
  3. Send chunks + question to Claude
  4. Return the grounded answer

Usage (standalone):
    python search.py
"""

import os
import anthropic
import chromadb
from dotenv import load_dotenv

load_dotenv()

COLLECTION_NAME = "knowledge_base"
TOP_K = 3   # chunks to retrieve per query
MODEL = "claude-haiku-4-5-20251001"


def search(question: str) -> dict:
    # ── Step 1: vector search ──────────────────────────────────────────────
    client = chromadb.PersistentClient(path=".chromadb")
    collection = client.get_collection(COLLECTION_NAME)

    results = collection.query(query_texts=[question], n_results=TOP_K)
    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]

    if not chunks:
        return {"answer": "No relevant information found in the knowledge base.", "sources": []}

    # ── Step 2: build grounded prompt ─────────────────────────────────────
    context = "\n\n---\n\n".join(chunks)

    prompt = f"""You are a helpful assistant. Answer the question using ONLY the context provided below.
If the answer is not contained in the context, say exactly: "I don't have that information in my knowledge base."
Do not make up information.

Context:
{context}

Question: {question}
Answer:"""

    # ── Step 3: ask Claude ────────────────────────────────────────────────
    claude = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    response = claude.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )

    return {
        "answer": response.content[0].text,
        "sources": list(set(sources)),
        "chunks_retrieved": len(chunks),
    }


if __name__ == "__main__":
    print("RAG Search — type your question (Ctrl+C to exit)\n")
    while True:
        try:
            question = input("Question: ").strip()
            if not question:
                continue
            result = search(question)
            print(f"\nAnswer: {result['answer']}")
            print(f"Sources: {result['sources']}\n")
        except KeyboardInterrupt:
            break
