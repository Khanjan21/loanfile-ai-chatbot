# LoanFile AI

LoanFile AI is a planned personal-loan assistant and marketplace for India. Customers will be able to learn
about loan products, compare offers from banks and NBFCs, and find lenders that fit their profile, while staying
in control of the decision.

This repository holds **phase 1: the RAG chatbot** (`chatbot/`). It answers questions about personal loans,
lender fees and RBI rules from a curated set of official documents, cites its sources, and says when it does
not know.

## How the chatbot works

```
question
  ├─► vector search (BAAI/bge-m3, Chroma) ─┐
  └─► BM25 keyword search ─────────────────┴─► merge (RRF) → ~30 candidates
        → reranker (BAAI/bge-reranker-v2-m3) → status-aware ranking → top 5 chunks
        → LLM (openai/gpt-oss-120b on Groq) → answer with [Source n] citations
```

- **Data:** 27 PDFs in `chatbot/dataset/pdfs/`: RBI directions, bank documents (SBI, HDFC, ICICI, Axis,
  Kotak, Bank of Baroda, IDFC FIRST) and NBFC documents (Bajaj Finance, Tata Capital).
- **Source status** (`chatbot/dataset/metadata.csv`): each document is tagged `current`, `unverified`
  (lender blog or guide page) or `withdrawn` (RBI marked it superseded). Withdrawn and unverified sources are
  ranked lower, and the answer warns when it relies on them.
- **Chunking:** RBI directions are split by chapter, section and paragraph; fee tables are kept whole; web
  pages are split by their own section headings.

## Project layout

| Path | What it is |
|---|---|
| `chatbot/app.py` | Streamlit chat UI |
| `chatbot/rag/answer.py` | Answer step: retrieval + Groq LLM with citation and safety rules |
| `chatbot/retrieval/hybrid.py` | Hybrid retriever: vector + BM25 + reranker + status-aware ranking |
| `chatbot/ingestion/` | Pipeline: extract text, build metadata, chunk, embed, build BM25, tests |
| `chatbot/scripts/` | Data collection (web pages to PDF), model download/conversion, Groq model list |
| `chatbot/dataset/` | Source PDFs, extracted text, chunks, metadata |

## Setup (Windows)

Not in the repository (too large or secret): the Python environment, the two models (~1.1 GB each), the
vector store and your API key. Recreate them like this, from the `chatbot` folder:

```powershell
# 1. Python environment (Python 3.12)
python -m venv .venv
# PyTorch: CUDA build for an NVIDIA GPU (use the cpu index URL instead if you have none)
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt

# 2. Models: download, then convert to fp16 safetensors (needs less RAM to load)
.venv\Scripts\python ingestion\download_model.py
.venv\Scripts\python scripts\convert_embedder_safetensors.py
.venv\Scripts\python scripts\convert_models_fp16.py

# 3. Build the search indexes from the dataset
.venv\Scripts\python ingestion\extract_text.py
.venv\Scripts\python ingestion\build_metadata.py
.venv\Scripts\python ingestion\chunk_documents.py
.venv\Scripts\python ingestion\embed_to_chroma.py
.venv\Scripts\python ingestion\build_bm25.py

# 4. Groq API key: create chatbot\.env containing
#    GROQ_API_KEY=your_key_here
#    (optional) GROQ_MODEL=openai/gpt-oss-120b
#    (optional) GROQ_REASONING_EFFORT=low
#    (optional) LOANFILE_RERANKER=off   lite mode for low-memory machines: skips the reranker (~1.5 GB less,
#               no CUDA); the top 5 chunks come from the fused vector + BM25 ranking instead

# 5. Run the chat UI
.venv\Scripts\streamlit run app.py
```

Tests: `ingestion\test_hybrid.py` compares vector-only with hybrid retrieval; `rag\test_answers.py` asks
8 questions end to end (on Groq's free tier, about 4 minutes because of the 8,000 tokens/minute limit).

## Known limitations

- Two RBI directions in the dataset (Digital Lending 2025, Pre-payment Charges 2025) are marked withdrawn;
  their replacements and the RBI directions for banks still need to be added. RBI blocks automated downloads,
  so they are saved from a browser.
- Lender rates and fees change often; figures are only as current as each source's collected date.
- Answers are information, not financial advice.
- The prompt fix for questions about banks when the sources only cover NBFCs is not verified yet.

## Roadmap

Web search for up-to-date information, conversation memory, RAG evaluation, LangChain/LangGraph agentic routing,
lender comparison, then document processing (OCR for PAN, Aadhaar, salary slips, bank statements) and the
borrower, lender and admin portals.
