"""One-time: convert embedding_model/bge-m3/pytorch_model.bin to model.safetensors (same fp32 weights).

Why: a .bin file is copied fully into RAM (~2.2 GB) before use, which crashes the chatbot on a low-RAM laptop
when the reranker is also loaded. safetensors is memory-mapped, so loading needs far less RAM.
The original file is kept as pytorch_model.bin.bak.

Usage: .venv\\Scripts\\python.exe scripts\\convert_embedder_safetensors.py
"""
from pathlib import Path

import torch
from safetensors.torch import save_file

MODEL_DIR = Path(__file__).resolve().parents[1] / "embedding_model" / "bge-m3"
src, dst = MODEL_DIR / "pytorch_model.bin", MODEL_DIR / "model.safetensors"

if dst.exists():
    print(f"{dst.name} already exists; nothing to do")
else:
    state = torch.load(src, map_location="cpu", mmap=True, weights_only=True)  # mmap: don't copy into RAM
    state = {k: v.contiguous() for k, v in state.items()}
    save_file(state, str(dst), metadata={"format": "pt"})
    print(f"wrote {dst.name}: {len(state)} tensors, {dst.stat().st_size / 2**20:.0f} MB")
    del state
    src.rename(src.with_name(src.name + ".bak"))  # keep the original; loaders now pick model.safetensors
    print(f"kept original as {src.name}.bak")
