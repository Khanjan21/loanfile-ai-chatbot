"""Query the Chroma collection from the command line and print the top hits with full headings.

Usage: .venv\\Scripts\\python.exe ingestion\\ask.py "question" [top_k] [lender=SBI] [lender_type=regulator] [status=current]
"""
import sys
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer

CHATBOT = Path(__file__).resolve().parents[1]
MODEL_DIR = CHATBOT / "embedding_model" / "bge-m3"

question = sys.argv[1]
rest = sys.argv[2:]
top_k = int(rest[0]) if rest and rest[0].isdigit() else 5
filters = dict(a.split("=", 1) for a in rest if "=" in a)
where = None
if len(filters) == 1:
    where = filters
elif filters:
    where = {"$and": [{k: v} for k, v in filters.items()]}

use_gpu = torch.cuda.is_available()
model = SentenceTransformer(str(MODEL_DIR), device="cuda" if use_gpu else "cpu",
                            model_kwargs={"torch_dtype": torch.float16} if use_gpu else {})
col = chromadb.PersistentClient(path=str(CHATBOT / "vectorstore" / "chroma")).get_collection("loan_documents")
res = col.query(query_embeddings=model.encode([question], normalize_embeddings=True).tolist(), n_results=top_k, where=where)

print(f"\nQ: {question}   filter={where}\n")
for i, (doc, m, d) in enumerate(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), 1):
    print(f"{i}. score={1 - d:.3f} | {m['lender']} | {m['doc_type']} | {m['status']} | p{m['page']} | {m['source_file'].split('/')[-1]}")
    print(f"   heading: {m['heading']}")
    print(f"   {' '.join(doc.split())[:200]}\n")
