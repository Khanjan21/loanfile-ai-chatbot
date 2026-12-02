"""Download the models the chatbot uses into project folders, so the pipeline loads them from disk.

Run once with the chatbot venv:
  .venv\\Scripts\\python.exe ingestion\\download_model.py            (both models)
  .venv\\Scripts\\python.exe ingestion\\download_model.py reranker   (just one)
Skips the ONNX copies and images (not needed by sentence-transformers) to save space; safe to re-run, it resumes.
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

CHATBOT = Path(__file__).resolve().parents[1]
MODELS = {  # key -> (Hugging Face repo, local folder)
    "embedding": ("BAAI/bge-m3", CHATBOT / "embedding_model" / "bge-m3"),
    "reranker": ("BAAI/bge-reranker-v2-m3", CHATBOT / "reranker_model" / "bge-reranker-v2-m3"),
}

if __name__ == "__main__":
    for key in sys.argv[1:] or MODELS:
        repo, target = MODELS[key]
        target.mkdir(parents=True, exist_ok=True)
        path = snapshot_download(repo, local_dir=str(target), ignore_patterns=["onnx/*", "*.onnx*", "imgs/*"])
        size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 1e9
        print(f"{repo} saved to {path} ({size:.2f} GB)")
