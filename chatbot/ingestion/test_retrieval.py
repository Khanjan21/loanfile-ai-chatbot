"""Smoke-test retrieval: run sample loan questions against the Chroma collection and print the top hits.

Run with the chatbot venv:  .venv\\Scripts\\python.exe ingestion\\test_retrieval.py
"""
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer

CHATBOT    = Path(__file__).resolve().parents[1]
DB_PATH    = CHATBOT / "vectorstore" / "chroma"
COLLECTION = "loan_documents"
MODEL_DIR  = CHATBOT / "embedding_model" / "bge-m3"
TOP_K      = 3

# (question, optional metadata filter)
QUESTIONS = [
    ("Can a bank charge a prepayment penalty on a floating rate personal loan?", None),
    ("What is the processing fee for an HDFC personal loan?", {"lender": "HDFC Bank"}),
    ("What penal charges does SBI apply for delayed EMI payment?", {"lender": "SBI"}),
    ("Must an NBFC give the borrower a Key Facts Statement?", {"lender_type": "regulator"}),
    ("What are the foreclosure charges for ICICI personal loan?", None),
    ("Which documents should I read before signing a loan agreement?", None),
    ("Bajaj Finance bounce charges", {"lender": "Bajaj Finance"}),
    ("Can a digital lending app access my phone contacts?", None),
    ("personal loan par processing fee kitni hoti hai?", None),  # Hinglish
    ("What is the Annual Percentage Rate (APR) in a loan?", None),
]


def main() -> None:
    use_gpu = torch.cuda.is_available()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda" if use_gpu else "cpu",
                                model_kwargs={"torch_dtype": torch.float16} if use_gpu else {})
    col = chromadb.PersistentClient(path=str(DB_PATH)).get_collection(COLLECTION)
    print(f"Collection '{COLLECTION}': {col.count()} vectors\n")

    for q, where in QUESTIONS:
        qv = model.encode([q], normalize_embeddings=True).tolist()
        res = col.query(query_embeddings=qv, n_results=TOP_K, where=where)
        print("=" * 100)
        print(f"Q: {q}" + (f"   [filter: {where}]" if where else ""))
        for rank, (doc, meta, dist) in enumerate(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), 1):
            snippet = " ".join(doc.split())[:160]
            print(f"  {rank}. score={1 - dist:.3f} | {meta['lender']} | {meta['doc_type']} | {meta['status']} | p{meta['page']}")
            print(f"     heading: {meta['heading'][:80]}")
            print(f"     {snippet}")
    print("=" * 100)


if __name__ == "__main__":
    main()
