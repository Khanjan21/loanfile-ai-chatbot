"""Embed chatbot/dataset/chunks.jsonl with BAAI/bge-m3 and store them in a persistent Chroma collection.

Run with the chatbot venv:  .venv\\Scripts\\python.exe ingestion\\embed_to_chroma.py
Re-running rebuilds the collection from scratch, so it always matches chunks.jsonl.
The model is loaded from chatbot/embedding_model/bge-m3 (run ingestion/download_model.py once to fetch it, ~2.3 GB).
"""
import json
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer

CHATBOT    = Path(__file__).resolve().parents[1]
CHUNKS     = CHATBOT / "dataset" / "chunks.jsonl"
DB_PATH    = CHATBOT / "vectorstore" / "chroma"
COLLECTION = "loan_documents"
MODEL_NAME = "BAAI/bge-m3"
MODEL_DIR  = CHATBOT / "embedding_model" / "bge-m3"  # downloaded by ingestion/download_model.py
BATCH      = 16

META_FIELDS = ("heading", "method", "lender", "lender_type", "doc_type", "status",
               "page", "source_file", "source_url", "collected_date", "word_count")


def load_chunks() -> list[dict]:
    with CHUNKS.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from {CHUNKS}")

    use_gpu = torch.cuda.is_available()
    # fp16 halves VRAM (~1.1 GB for bge-m3), which fits a 4 GB RTX 2050
    model = SentenceTransformer(str(MODEL_DIR), device="cuda" if use_gpu else "cpu",
                                model_kwargs={"torch_dtype": torch.float16} if use_gpu else {})
    model.max_seq_length = 1024  # chunks are <=800 words; caps memory use
    print(f"Embedding on {'GPU: ' + torch.cuda.get_device_name(0) if use_gpu else 'CPU'}")
    # heading is prepended so a chunk's topic counts toward its meaning, e.g. "Pre-payment charges" + clause text
    docs = [f"{c['heading']}\n{c['text']}" for c in chunks]
    vectors = model.encode(docs, batch_size=BATCH, normalize_embeddings=True, show_progress_bar=True)

    client = chromadb.PersistentClient(path=str(DB_PATH))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine", "embedding_model": MODEL_NAME})

    col.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors.tolist(),
        metadatas=[{k: c[k] for k in META_FIELDS} for c in chunks],
    )
    print(f"Stored {col.count()} vectors in {DB_PATH} (collection '{COLLECTION}', dim={vectors.shape[1]})")


if __name__ == "__main__":
    main()
