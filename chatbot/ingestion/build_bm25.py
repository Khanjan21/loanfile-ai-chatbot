"""Build the BM25 keyword index over chatbot/dataset/chunks.jsonl and save it to chatbot/vectorstore/bm25.pkl.

Run with the chatbot venv after chunking:  .venv\\Scripts\\python.exe ingestion\\build_bm25.py
BM25 scores a chunk by how many of the question's words it contains, weighting rare words (e.g. "KFS")
far above common ones (e.g. "loan"). It needs no model, so it complements the bge-m3 vectors.
"""
import json
import pickle
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi

CHATBOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CHATBOT))
from retrieval.hybrid import tokenize  # noqa: E402  (same tokenizer at build and query time)

CHUNKS = CHATBOT / "dataset" / "chunks.jsonl"
OUT = CHATBOT / "vectorstore" / "bm25.pkl"


def main() -> None:
    chunks = [json.loads(line) for line in CHUNKS.open(encoding="utf-8") if line.strip()]
    corpus = [tokenize(f"{c['heading']}\n{c['text']}") for c in chunks]
    index = BM25Okapi(corpus)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("wb") as f:
        pickle.dump({"index": index, "ids": [c["chunk_id"] for c in chunks]}, f)
    vocab = len({t for doc in corpus for t in doc})
    print(f"BM25 index: {len(chunks)} chunks, {vocab} distinct terms -> {OUT}")


if __name__ == "__main__":
    main()
