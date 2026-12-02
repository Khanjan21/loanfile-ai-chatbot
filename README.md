# LoanFile AI: personal-loan assistant for India

LoanFile AI is a chatbot that answers questions about personal loans in India: lender fees and charges, penal
interest, prepayment, Key Facts Statements and RBI rules. It answers only from a curated set of official
documents, cites the source of every fact, warns when a source may be outdated, and says so when it does not
know.

This repository is **phase 1** of a larger plan (a loan marketplace with document processing and lender portals,
see [Potential improvements](#7-potential-improvements)). Detailed technical documentation is in
[DOCUMENTATION.md](DOCUMENTATION.md).

**Contents:**
1. [Business problem](#1-business-problem)
2. [Solution](#2-solution)
3. [Solution architecture](#3-solution-architecture)
4. [Technology stack](#4-technology-stack)
5. [Execution instructions](#5-execution-instructions)
6. [Limitations](#6-limitations)
7. [Potential improvements](#7-potential-improvements)
8. [Question: one improvement I would make, and why](#8-question-one-improvement-i-would-make-and-why)

---

## 1. Business problem

Personal loans are one of the fastest-growing kinds of retail credit in India, but borrowers make decisions with
poor information:

- **Costs are hard to find and compare.** Interest is only part of the price. Processing fees, penal charges,
  foreclosure charges, stamp duty and GST are spread across fee pages, Key Facts Statements (KFS), Most Important
  Terms and Conditions (MITC) documents and loan agreements. Every lender formats them differently.
- **The rules are technical and they change.** RBI directions decide what a lender may charge and must disclose,
  such as the KFS requirement or limits on prepayment charges. They are long legal documents, they are replaced
  over time, and some apply only to NBFCs, not to banks.
- **Generic chatbots are risky here.** A general-purpose LLM answers from memory. It can invent a fee, quote a
  withdrawn rule as current, or apply an NBFC rule to a bank. For money decisions, a confident wrong answer is
  worse than no answer.

**Who needs this:** borrowers comparing lenders before they sign, and, in later phases, the marketplace that
matches them with lenders.

## 2. Solution

A **retrieval-augmented generation (RAG)** chatbot. Instead of answering from memory, it first searches a
knowledge base of official documents, then has an LLM write an answer **only from the passages it found**,
with a `[Source n]` citation for each fact.

What makes it suitable for financial questions:

| Need | How the chatbot handles it |
|---|---|
| Accurate figures | Fee and interest tables are kept whole during indexing, so an amount is never separated from what it is for |
| Exact terms (â‚¹ amounts, "KFS", "penal") | Keyword search (BM25) runs next to meaning-based search, so exact terms are not missed |
| Outdated rules | Each document is tagged `current`, `unverified` or `withdrawn`. Withdrawn and unverified sources rank lower, and the answer warns the user when it relies on one |
| Bank vs NBFC rules | Each source tells the LLM who it applies to, and the LLM must not apply an NBFC-only rule to banks |
| Questions it cannot answer | Off-topic or uncovered questions get a clear "I couldn't find this" answer, not a guess |
| Indian users | It answers in the user's language, including Hinglish, and gives information, not financial advice |

## 3. Solution architecture

The system has two parts. An **offline ingestion pipeline** builds the knowledge base once. The **online
question-answering flow** runs for every question.

```
 OFFLINE: build the knowledge base (run once, re-run when documents change)

  Official sources            Ingestion pipeline (chatbot/ingestion)
  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€            â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  RBI directions   â”€â”         1. extract_text      PDF -> text, one block per page, noise removed
  Bank KFS / MITC   â”œâ”€ PDFs â”€â–º 2. build_metadata    lender, doc type, who it applies to, status, URL, date
  NBFC fee pages    â”‚         3. chunk_documents   structure-aware chunks (417)
  Lender web pages â”€â”˜         4. embed_to_chroma   bge-m3 vectors â”€â”€â”€â”€â”€â”€â”€â”€â”€â–º Chroma vector store
  (scraped to PDF)            5. build_bm25        keyword index â”€â”€â”€â”€â”€â”€â”€â”€â”€â–º BM25 index


 ONLINE: answer a question (chatbot/app.py -> rag/answer.py -> retrieval/hybrid.py)

  User question (Streamlit chat, optional lender filter)
        â”‚
        â”œâ”€â–º Vector search (bge-m3 + Chroma) â”€â”€â”€ top 20 â”€â”
        â”‚                                                â”œâ”€â–º Reciprocal Rank Fusion â”€â–º 30 candidates
        â””â”€â–º Keyword search (BM25) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ top 20 â”€â”˜
                                                                     â”‚
                                  Reranker (bge-reranker-v2-m3) scores each (question, chunk) pair
                                  [skipped in lite mode: fused rank is used instead]
                                                                     â”‚
                                  Status-aware ranking: current Ã—1.0, unverified Ã—0.9, withdrawn Ã—0.6
                                                                     â”‚
                                                             top 5 chunks
                                                                     â”‚
                  best score too low? â”€â”€ yes â”€â–º "I couldn't find this in my knowledge base"
                                                                     â”‚ no
                                  LLM (gpt-oss-120b on Groq) with rules: answer only from sources,
                                  cite [Source n], respect "applies to", warn on withdrawn/unverified
                                                                     â”‚
                                  Answer + expandable source list (lender, status, page, link)
```

### Knowledge base

| | |
|---|---|
| Documents | 27 PDFs: 4 RBI directions, 19 bank documents (SBI, HDFC, ICICI, Axis, Kotak, Bank of Baroda, IDFC FIRST), 4 NBFC documents (Bajaj Finance, Tata Capital) |
| Document types | regulations, KFS, MITC, loan agreement, terms, fee pages, lender guides, fair practices code |
| Status | 9 `current` (official), 16 `unverified` (lender blogs/guides), 2 `withdrawn` (RBI marked them superseded) |
| Chunks | 417: 213 by topic or chapter, 61 whole fee/interest tables, 143 sliding-window chunks for guide pages |

## 4. Technology stack

| Layer | Technology | Why it was chosen |
|---|---|---|
| Language | Python 3.12 | Standard for ML and RAG tooling |
| Data collection | requests, BeautifulSoup, fpdf2 | Scrape lender web pages and save them as PDFs, with section headings kept for chunking |
| PDF text extraction | pypdfium2 | Fast and accurate on bank and RBI PDFs |
| Embeddings | **BAAI/bge-m3** (sentence-transformers) | Strong open multilingual model (English and Hindi/Hinglish), long input, runs locally for free |
| Vector store | **Chroma** | Local and persistent, filters by metadata (lender, status), no server needed |
| Keyword search | **rank-bm25** | Catches exact terms (amounts, "KFS", lender names) that vector search can miss |
| Fusion | Reciprocal Rank Fusion | Simple, robust way to merge two rankings without tuning score scales |
| Reranker | **BAAI/bge-reranker-v2-m3** (cross-encoder) | Reads question and chunk together, so it ranks far more precisely than vector similarity |
| LLM | **openai/gpt-oss-120b on Groq** | Open-weight model, very fast (about 1â€“2 s per answer), free tier available |
| UI | **Streamlit** | Chat UI in about 100 lines of Python |
| Hardware | PyTorch 2.6 with CUDA 12.4 | Reranker on GPU (tested on a 4 GB RTX 2050), embedder on CPU |

## 5. Execution instructions

**Requirements:** Windows 10/11 (the commands are for PowerShell; on Linux/macOS use `.venv/bin/` paths),
Python 3.12, about 6 GB of disk space, and a free Groq API key from https://console.groq.com. An NVIDIA GPU
is optional.

**Not in the repository** (too large, generated, or secret): the Python environment, the two models (about
1.1 GB each), the vector store and the API key. The steps below recreate them. Run everything from the
`chatbot` folder.

```powershell
cd chatbot

# 1. Python environment
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124   # no NVIDIA GPU: use .../whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt

# 2. Models: download, then convert to fp16 safetensors (loads with less RAM)
.venv\Scripts\python ingestion\download_model.py
.venv\Scripts\python scripts\convert_embedder_safetensors.py
.venv\Scripts\python scripts\convert_models_fp16.py

# 3. Build the knowledge base from the PDFs in dataset\pdfs
.venv\Scripts\python ingestion\extract_text.py
.venv\Scripts\python ingestion\build_metadata.py
.venv\Scripts\python ingestion\chunk_documents.py
.venv\Scripts\python ingestion\embed_to_chroma.py
.venv\Scripts\python ingestion\build_bm25.py
```

**4. Configuration:** create `chatbot\.env`:

```ini
GROQ_API_KEY=your_key_here
# optional
GROQ_MODEL=openai/gpt-oss-120b
GROQ_REASONING_EFFORT=low
LOANFILE_RERANKER=off      # lite mode for machines with little free memory, see below
```

**5. Run the chat UI:**

```powershell
.venv\Scripts\streamlit run app.py
```

Open http://localhost:8501. The first question takes about a minute while the models load; after that,
answers take a few seconds. Use the sidebar to search one lender only, and open **Sources** under an answer
to see the documents it used.

**Full mode or lite mode:**

| Mode | Setting | Memory | Ranking |
|---|---|---|---|
| Full (default) | `LOANFILE_RERANKER` not set or `on` | about 4.6 GB, GPU recommended | reranker picks the best 5 of 30 chunks |
| Lite | `LOANFILE_RERANKER=off` | about 3.1 GB, CPU only | fused vector + keyword rank picks the 5 |

**Command-line tools and tests:**

```powershell
.venv\Scripts\python ingestion\ask.py "What is the HDFC processing fee?"   # vector search only, shows the top chunks
.venv\Scripts\python ingestion\test_hybrid.py                              # vector-only vs hybrid retrieval, 10 questions
.venv\Scripts\python rag\test_answers.py                                   # 8 questions end to end with the LLM
```

## 6. Limitations

- **Coverage gaps.** The knowledge base has no RBI directions written for banks, and two RBI directions it holds
  (Digital Lending 2025, Prepayment Charges 2025) are withdrawn, with their replacements not yet added.
  Questions about bank rules can therefore only be answered from bank documents. RBI blocks automated downloads,
  so its documents must be saved from a browser.
- **Freshness.** Fees and rates change often. Each answer is only as current as the source's collected date
  (November 2026), and 16 of the 27 documents are lender blogs or guides tagged `unverified`.
- **Small scope.** 9 lenders and personal loans only; no home, gold or business loans.
- **Bank vs NBFC reasoning is not fully verified.** The model once concluded that banks may charge a
  prepayment penalty because the only sources covered NBFCs. The prompt was fixed, but that case has not been
  retested.
- **Lite mode is less precise.** Without the reranker, the 5 chunks are chosen by rank fusion only. Unrelated
  sources may also be listed under a refused question, because there is no relevance score to filter them.
- **No conversation memory.** Each question is answered on its own; follow-ups like "and for SBI?" are not
  understood.
- **Hardware and rate limits.** Full mode needs about 4.6 GB of free memory (on Windows, GPU memory also counts
  against system memory). Groq's free tier allows 8,000 tokens per minute and each answer uses about 4,000, so
  rapid questions are slowed down by automatic retries.
- **Not financial advice.** The assistant explains documents; it does not recommend a lender or decide
  eligibility.

## 7. Potential improvements

| Improvement | Benefit |
|---|---|
| Automated source-freshness pipeline (see section 8) | Keeps fees and rules current without manual work |
| Add RBI bank directions and the replacement directions | Closes the biggest coverage gap |
| Live web search for the newest information | Answers about changes not yet in the knowledge base, clearly marked as web results |
| Conversation memory | Natural follow-up questions |
| Evaluation set with automatic scoring (faithfulness, citation accuracy) | Measures every change instead of spot checks |
| LangChain / LangGraph agent routing | Different paths for fee lookups, rule questions, comparisons and EMI calculations |
| Lender comparison and EMI calculator | Compares the total cost of a loan across lenders, not just the interest rate |
| Smaller or quantized models | Full mode on low-memory machines |
| Later phases | OCR for PAN, Aadhaar, salary slips and bank statements; borrower, lender and admin portals |

## 8. Question: one improvement I would make, and why

**If you could make only one improvement, what would it be, and why?**

**An automated source-freshness pipeline.** On a schedule, it would re-download every source, detect what
changed (new fees, a direction marked withdrawn, a replacement published), update the document's status and
collected date, and re-index only the changed documents.

**Why this one:** for a loan assistant, the answer can only be as good as its sources. Retrieval quality is
already strong: hybrid search found the right chunk for 10 of 10 test questions. The main risk is now stale
data:

- 16 of 27 documents are unverified lender pages whose fees change without notice.
- 2 RBI directions are already withdrawn, and their replacements had to be added by hand.
- A stale fee quoted with a confident citation looks trustworthy, which is worse than no answer.

Today, keeping the data current is a manual chore that does not scale beyond 9 lenders. An automated pipeline
turns it into a routine job, makes the status warnings reliable, and is the foundation the marketplace needs:
comparing lenders is only fair if every lender's data is equally fresh.
