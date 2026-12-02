"""One-time: rewrite both model weight files in fp16 (half the size: ~1.1 GB each instead of ~2.2 GB).

Why: the chatbot always runs both models in 16-bit (reranker fp16 on GPU, embedder bf16 on CPU), so fp32 files only
waste memory. On a laptop with ~8 GB RAM and a small page file, mapping two 2.2 GB files fails with
"The paging file is too small" (os error 1455). Tensors are converted one at a time to keep RAM use low.

Backups: the reranker's original is kept as model.safetensors.fp32.bak; the embedder's original is already kept as
pytorch_model.bin.bak (by convert_embedder_safetensors.py).

Usage: .venv\\Scripts\\python.exe scripts\\convert_models_fp16.py
"""
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

CHATBOT = Path(__file__).resolve().parents[1]
TARGETS = [
    (CHATBOT / "reranker_model" / "bge-reranker-v2-m3" / "model.safetensors", True),   # keep fp32 backup
    (CHATBOT / "embedding_model" / "bge-m3" / "model.safetensors", False),              # .bin.bak already exists
]


def to_fp16(path: Path, keep_backup: bool) -> None:
    with safe_open(str(path), framework="pt") as f:
        first = f.get_tensor(next(iter(f.keys())))
        if first.dtype == torch.float16:
            print(f"{path.parent.name}: already fp16, skipping")
            return
        tensors = {k: (t.half() if t.is_floating_point() else t).contiguous()
                   for k in f.keys() for t in [f.get_tensor(k)]}
    tmp = path.with_suffix(".fp16.tmp")
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    del tensors
    if keep_backup:
        path.rename(path.with_name(path.name + ".fp32.bak"))
    else:
        path.unlink()
    tmp.rename(path)
    print(f"{path.parent.name}: wrote fp16 {path.name} ({path.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    for p, backup in TARGETS:
        to_fp16(p, backup)
