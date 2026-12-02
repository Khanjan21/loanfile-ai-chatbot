"""Hybrid retriever: vector search (bge-m3) + BM25 keyword search -> Reciprocal Rank Fusion -> reranker -> top N.

    from retrieval.hybrid import HybridRetriever
    r = HybridRetriever()
    hits = r.search("Must an NBFC give a KFS?", where={"lender_type": "regulator"})

Each hit is a dict with chunk_id, text, metadata, and the scores from every stage, so answers can cite sources
and the pipeline can be debugged stage by stage.
"""
import csv
import gc
import os
import pickle
import re
from pathlib import Path

import chromadb
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

CHATBOT      = Path(__file__).resolve().parents[1]
EMBED_DIR    = CHATBOT / "embedding_model" / "bge-m3"
RERANK_DIR   = CHATBOT / "reranker_model" / "bge-reranker-v2-m3"
CHROMA_DIR   = CHATBOT / "vectorstore" / "chroma"
BM25_PATH    = CHATBOT / "vectorstore" / "bm25.pkl"
COLLECTION   = "loan_documents"

PER_RETRIEVER = 20   # candidates taken from each of vector and BM25
CANDIDATES    = 30   # fused candidates sent to the reranker
RRF_K         = 60   # standard Reciprocal Rank Fusion constant; dampens the gap between rank 1 and rank 2

# Status-aware ranking: the reranker only judges relevance, so a withdrawn RBI rule can outrank the current one.
# final_score = rerank_score * STATUS_WEIGHT. A current chunk wins over a slightly more relevant withdrawn or
# unverified one, but a withdrawn chunk that is the only relevant source still stays near the top (and is flagged).
STATUS_WEIGHT = {"current": 1.0, "unverified": 0.9, "withdrawn": 0.6}

# What the answer must tell the user when it relies on a chunk with this status (passed to the LLM with the chunk)
STATUS_NOTE = {
    "current": "",
    "unverified": "Source is a lender blog/guide page or not checked against an official document; "
                  "say figures may have changed and the user should confirm with the lender.",
    "withdrawn": "RBI has marked this direction as WITHDRAWN (superseded by newer rules); do not present it as the "
                 "current rule - say it may be outdated and the user should check the latest RBI guidelines.",
}


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers; keeps tokens like 'kfs', '2.5', '700', 'emi'."""
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def _matches(meta: dict, where: dict | None) -> bool:
    """Apply the same simple equality filters to BM25 hits that Chroma applies to vector hits."""
    if not where:
        return True
    conds = where.get("$and", [where])
    return all(meta.get(k) == v for c in conds for k, v in c.items())


def reranker_enabled() -> bool:
    """LOANFILE_RERANKER=off (in .env) runs a lite mode without the reranker: ~2 GB less memory and no CUDA, for
    machines that cannot hold both models (on Windows, GPU memory also counts against the system commit limit)."""
    return os.getenv("LOANFILE_RERANKER", "on").strip().lower() not in ("off", "0", "false", "no")


class HybridRetriever:
    def __init__(self, use_reranker: bool | None = None) -> None:
        self.use_reranker = reranker_enabled() if use_reranker is None else use_reranker
        # Windows keeps part of a laptop GPU's memory for the display: on the 4 GB RTX 2050 only one of the two
        # models fits. The reranker does the heavy work (30 long pairs per question) so it gets the GPU; the
        # embedder only encodes one short question, which takes ~0.3 s on CPU in bfloat16 (~1.1 GB RAM).
        # Its vectors match the GPU fp16 vectors stored in Chroma (cosine ~0.999).
        # Load order matters on a low-RAM laptop: on Windows a GPU allocation fails when system RAM is tight, and
        # bge-m3 ships as pytorch_model.bin, which briefly needs ~2.2 GB of RAM to load. So the reranker goes onto
        # the GPU first, while RAM is free, and the embedder loads after.
        self.reranker = None
        if self.use_reranker:
            gpu = torch.cuda.is_available()
            self.reranker = CrossEncoder(str(RERANK_DIR), device="cuda" if gpu else "cpu", max_length=1024,
                                         model_kwargs={"torch_dtype": torch.float16} if gpu else {})
            gc.collect()
        self.embedder = SentenceTransformer(str(EMBED_DIR), device="cpu", model_kwargs={"torch_dtype": torch.bfloat16})
        gc.collect()
        self.col = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION)
        with BM25_PATH.open("rb") as f:
            bm = pickle.load(f)
        self.bm25, self.bm25_ids = bm["index"], bm["ids"]
        everything = self.col.get(include=["documents", "metadatas"])
        self.store = {i: {"text": d, "meta": m}
                      for i, d, m in zip(everything["ids"], everything["documents"], everything["metadatas"])}

    def vector_search(self, query: str, where: dict | None, k: int) -> list[str]:
        qv = self.embedder.encode([query], normalize_embeddings=True).tolist()
        return self.col.query(query_embeddings=qv, n_results=k, where=where)["ids"][0]

    def bm25_search(self, query: str, where: dict | None, k: int) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in ranked:
            if scores[i] <= 0:
                break
            cid = self.bm25_ids[i]
            if _matches(self.store[cid]["meta"], where):
                out.append(cid)
                if len(out) == k:
                    break
        return out

    def search(self, query: str, where: dict | None = None, top_n: int = 5) -> list[dict]:
        vec = self.vector_search(query, where, PER_RETRIEVER)
        kw = self.bm25_search(query, where, PER_RETRIEVER)

        # Reciprocal Rank Fusion: a chunk ranked high by either retriever gets a high fused score
        fused: dict[str, float] = {}
        for ranking in (vec, kw):
            for rank, cid in enumerate(ranking, 1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        candidates = sorted(fused, key=lambda c: -fused[c])[:CANDIDATES]

        if self.reranker is not None:
            # Reranker reads (question, chunk) together and scores relevance 0..1
            pairs = [(query, f"{self.store[c]['meta']['heading']}\n{self.store[c]['text']}") for c in candidates]
            scores = self.reranker.predict(pairs, batch_size=8, show_progress_bar=False) if pairs else []
        else:
            # Lite mode: the fused rank is the relevance, scaled so a chunk ranked 1st by both retrievers scores 1.0.
            # Not comparable to reranker scores, so answer.py skips its "not found" cutoff in this mode.
            scores = [fused[c] / (2.0 / (RRF_K + 1)) for c in candidates]

        # Status-aware ordering: down-weight withdrawn / unverified sources
        final = [float(scores[i]) * STATUS_WEIGHT.get(self.store[c]["meta"]["status"], 0.9)
                 for i, c in enumerate(candidates)]
        order = sorted(range(len(candidates)), key=lambda i: -final[i])[:top_n]

        return [{
            "chunk_id": candidates[i],
            "text": self.store[candidates[i]]["text"],
            "meta": self.store[candidates[i]]["meta"],
            "rerank_score": float(scores[i]),
            "final_score": final[i],
            "status_note": STATUS_NOTE.get(self.store[candidates[i]]["meta"]["status"], STATUS_NOTE["unverified"]),
            "vector_rank": vec.index(candidates[i]) + 1 if candidates[i] in vec else None,
            "bm25_rank": kw.index(candidates[i]) + 1 if candidates[i] in kw else None,
        } for i in order]


APPLIES_TO_TEXT = {  # neutral wording: "not banks" made the LLM conclude banks are exempt from the rule
    "nbfcs": "NBFCs (this source says nothing about banks)",
    "banks": "banks (this source says nothing about NBFCs)",
    "banks+nbfcs": "both banks and NBFCs",
    "lender-specific": "only this lender's own products",
}
_applies_to: dict[str, str] | None = None


def applies_to(source_file: str) -> str:
    """Who a document's rules cover, from dataset/metadata.csv (e.g. the NBFC directions cover NBFCs only)."""
    global _applies_to
    if _applies_to is None:
        with (CHATBOT / "dataset" / "metadata.csv").open(encoding="utf-8") as f:
            _applies_to = {r["file"]: r["applies_to"] for r in csv.DictReader(f)}
    raw = _applies_to.get(source_file, "")
    return APPLIES_TO_TEXT.get(raw, raw or "unknown")


def format_context(hits: list[dict]) -> str:
    """Render hits as numbered sources for the LLM prompt, each with its citation, scope and status warning."""
    blocks = []
    for n, h in enumerate(hits, 1):
        m = h["meta"]
        lines = [f"[Source {n}] {m['lender']} | {m['doc_type']} | status: {m['status']} | page {m['page']}",
                 f"Applies to: {applies_to(m['source_file'])}",
                 f"Section: {m['heading']}",
                 f"URL: {m['source_url']} (collected {m['collected_date']})"]
        if h["status_note"]:
            lines.append(f"WARNING: {h['status_note']}")
        lines.append(h["text"])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
