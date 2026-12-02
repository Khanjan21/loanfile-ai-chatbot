# LoanFile AI: technical documentation

This document explains how the phase 1 chatbot is built and why. For a project overview and setup steps, see
the [README](README.md).

**Contents:**
1. [Business problem](#1-business-problem)
2. [Solution architecture](#2-solution-architecture)
3. [Component details](#3-component-details)
4. [Technology stack](#4-technology-stack)
5. [Execution instructions](#5-execution-instructions)
6. [Testing and results](#6-testing-and-results)
7. [Limitations](#7-limitations)
8. [Potential improvements](#8-potential-improvements)
9. [Question: one improvement I would make, and why](#9-question-one-improvement-i-would-make-and-why)
10. [File reference](#10-file-reference)

---

## 1. Business problem

A borrower comparing personal loans in India must read several documents per lender to find the real cost:

| Document | What it contains |
|---|---|
| Key Facts Statement (KFS) | Standard summary of the loan: APR, all fees, the repayment schedule. Required by RBI |
| MITC (Most Important Terms and Conditions) | Key terms: penal charges, foreclosure, default handling |
| Fee / charges page | Processing fee, stamp duty, cheque bounce, foreclosure charges, usually in tables |
| Loan agreement | Legally binding terms |
| RBI directions | What lenders may charge and must disclose. Some cover NBFCs only, some banks and NBFCs |

The problems:

- **Hard to compare:** every lender uses a different format and spreads charges across documents.
- **Rules change:** RBI replaces directions over time (two in this dataset are already withdrawn).
- **Scope traps:** a rule for NBFCs says nothing about banks, and vice versa.
- **Unreliable general chatbots:** an LLM answering from memory may invent or misdate a fee, and a wrong
  figure with a confident tone can cost the borrower money.

**Goal of phase 1:** a question-answering assistant that is grounded (every fact comes from a document),
transparent (every fact is cited, with status and date), and honest (it says when it does not know).

---

## 2. Solution architecture

### 2.1 Overview

```
            â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ OFFLINE: ingestion (run once) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
            â”‚                                                                                â”‚
 sources â”€â”€â–ºâ”‚ scrape_to_pdf â”€â–º extract_text â”€â–º build_metadata â”€â–º chunk_documents â”€â”¬â”€â–º embed_to_chroma â”€â–º Chroma
            â”‚ (web â†’ PDF)      (PDF â†’ text)    (metadata.csv)    (chunks.jsonl)  â””â”€â–º build_bm25 â”€â”€â”€â”€â”€â”€â–º bm25.pkl
            â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜

            â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ ONLINE: per question â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
            â”‚                                                                                â”‚
 question â”€â–ºâ”‚ app.py (Streamlit) â”€â–º LoanAssistant.ask (rag/answer.py)                        â”‚
            â”‚                         â”‚                                                      â”‚
            â”‚                         â”œâ”€â–º HybridRetriever.search (retrieval/hybrid.py)       â”‚
            â”‚                         â”‚     vector top 20 + BM25 top 20 â†’ RRF â†’ 30           â”‚
            â”‚                         â”‚     â†’ reranker (full mode) â†’ status weight â†’ top 5   â”‚
            â”‚                         â”‚                                                      â”‚
            â”‚                         â”œâ”€â–º no-answer check (full mode)                        â”‚
            â”‚                         â””â”€â–º Groq LLM with system rules + formatted sources     â”‚
            â”‚                                                                                â”‚
 answer  â—„â”€â”€â”‚ answer text with [Source n] + source list (lender, status, page, URL, score)   â”‚
            â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
```

### 2.2 Request flow, step by step

1. The user types a question in the Streamlit chat, optionally limiting the search to one lender.
2. **Vector search:** bge-m3 turns the question into a 1024-dimension vector. Chroma returns the 20 nearest
   chunks by cosine similarity, filtered by lender if one is selected.
3. **Keyword search:** BM25 scores every chunk on exact word overlap and returns the top 20.
4. **Fusion:** Reciprocal Rank Fusion gives each chunk `Î£ 1 / (60 + rank)` over both lists. The best 30 are
   the candidates.
5. **Reranking (full mode):** the cross-encoder reads each (question, chunk) pair and gives a relevance score
   from 0 to 1.
6. **Status-aware ranking:** the score is multiplied by the source's status weight (current 1.0, unverified
   0.9, withdrawn 0.6), and the top 5 are kept.
7. **No-answer check (full mode):** if the best score is below 0.05, the bot replies that it could not find
   the answer, without calling the LLM.
8. **Generation:** the 5 chunks are formatted as numbered sources, each with lender, who it applies to,
   section, URL, collected date and any status warning. They go to the LLM with the system rules.
9. The answer and its sources are shown. The source list shows a status badge: ðŸŸ¢ current, ðŸŸ¡ unverified,
   ðŸ”´ withdrawn.

---

## 3. Component details

### 3.1 Data collection

- **Downloaded PDFs:** RBI directions, KFS, MITC, agreements and fee schedules from official lender and RBI
  websites. RBI blocks automated downloads, so its PDFs were saved manually from a browser.
- **Scraped web pages** (`scripts/scrape_to_pdf.py`): lender fee pages and guides are fetched, decoded as
  UTF-8, and saved as PDFs. A JSON sidecar file keeps the page's real section headings, used later for
  chunking.
- Layout: `chatbot/dataset/pdfs/<section>/<lender>/<file>.pdf`.

| Section | Files |
|---|---|
| `rbi_regulations` | 4 |
| `bank_documents` (Axis 3, Bank of Baroda 2, HDFC 3, ICICI 3, IDFC FIRST 2, Kotak 4, SBI 2) | 19 |
| `nbfc_documents` (Bajaj Finance 3, Tata Capital 1) | 4 |
| **Total** | **27** |

### 3.2 Text extraction (`ingestion/extract_text.py`)

pypdfium2 extracts each page into `dataset/extracted/*.txt` with `=== Page N ===` markers, so every chunk keeps
its page number. Noise lines are removed: Devanagari headers of bilingual RBI documents, "Withdrawn"
watermarks, and RBI caution and telephone lines.

### 3.3 Metadata (`ingestion/build_metadata.py` â†’ `dataset/metadata.csv`)

| Field | Meaning | Example |
|---|---|---|
| `lender` | Who published it | SBI, RBI |
| `lender_type` | bank / nbfc / regulator | regulator |
| `doc_type` | regulation, kfs, mitc, agreement, terms, fee_page, guide, policy | mitc |
| `applies_to` | Who the rules cover: `nbfcs`, `banks+nbfcs`, `lender-specific` | nbfcs |
| `status` | `current` (official, no sign of replacement), `unverified` (blog/guide, not checked against an official document), `withdrawn` (RBI marked it superseded) | current |
| `source_url`, `collected_date` | Where and when it was collected | 2026-11-18 |

Status distribution: 9 current, 16 unverified, 2 withdrawn.

### 3.4 Chunking (`ingestion/chunk_documents.py` â†’ `dataset/chunks.jsonl`)

Each type of document gets its own chunking method, because one fixed size would break tables and legal
paragraphs.

| Method | Used for | How | Chunks |
|---|---|---|---|
| `topic` | RBI directions, MITC, agreements, KFS | Split by structure (Chapter â†’ Section â†’ numbered paragraph), with the full heading path attached. Long sections are split at about 350 words, short ones merged | 213 |
| `table` | Fee and interest tables | Each table is kept as one chunk with its heading. Only tables containing â‚¹ or % count, which filters out layout tables | 61 |
| `sliding` | Lender guides and overview pages | Split by the page's own section headings, then 500-word windows with 100-word overlap | 143 |
| | | **Total** | **417** |

Each chunk stores its text, heading, page and all of its document's metadata, so answers can cite them.

### 3.5 Embeddings and vector store

- Model: **BAAI/bge-m3**, 1024 dimensions, normalized, multilingual. Stored locally in `embedding_model/` and
  converted to fp16 safetensors to load with less RAM.
- Chunks are embedded on the GPU in fp16 (`ingestion/embed_to_chroma.py`) into the Chroma collection
  `loan_documents` (`vectorstore/chroma`, cosine distance).
- At question time the embedder runs on the CPU in bfloat16. Its vectors match the stored GPU vectors (cosine
  similarity about 0.999).

### 3.6 Hybrid retrieval and reranking (`retrieval/hybrid.py`)

| Setting | Value | Reason |
|---|---|---|
| Candidates per retriever | 20 | Enough recall for fusion |
| RRF constant k | 60 | Standard value; reduces the gap between rank 1 and rank 2 |
| Candidates to the reranker | 30 | Balances recall against reranking time |
| Reranker | BAAI/bge-reranker-v2-m3, fp16 on GPU, max 1024 tokens | Cross-encoders are much more precise than vector similarity |
| Status weights | current 1.0, unverified 0.9, withdrawn 0.6 | A current source beats a slightly more relevant outdated one, but a withdrawn source that is the only match still appears, with a warning |
| Final chunks to the LLM | 5 | Fits Groq's free-tier token limit |

**Lite mode** (`LOANFILE_RERANKER=off`): the reranker is not loaded and CUDA is never started, which cuts the
process from about 4.6 GB to 3.1 GB. The 30 candidates are ordered by their fused score instead, scaled to
0â€“1. The no-answer cutoff is skipped, because it is calibrated on reranker scores; the LLM's
"answer only from the sources" rule handles uncovered questions instead.

### 3.7 Answer generation (`rag/answer.py`)

- **LLM:** `openai/gpt-oss-120b` on Groq, temperature 0.2, reasoning effort `low`, with up to 6 automatic
  retries when the rate limit is hit.
- **Source format given to the LLM:** `[Source n]`, lender, "Applies to" line, section, URL with collected date,
  any WARNING, then the text.
- **System prompt rules:**
  1. Use only facts stated in the sources; say clearly when the answer is not there.
     - 1a. Never conclude anything from what the sources do *not* say.
     - 1b. Respect "Applies to": an NBFC rule says nothing about banks. Includes a worked right/wrong example.
  2. Cite every fact as `[Source n]`.
  3. Follow the status warnings: say when a direction is withdrawn or a figure comes from an unverified page.
  4. When sources disagree, prefer the official (`current`) one and mention the difference.
  5. Mention the collected date when quoting a rate or fee, and never any other date.
  6. Information, not financial advice.
  7. Reply in the user's language and script (English, Hindi or Hinglish), concisely.

### 3.8 User interface (`app.py`)

Streamlit chat with: a lender filter, a status legend, example questions, chat history, a **Sources** expander
under each answer (lender, status badge, page, relevance score, section, link), and a Clear chat button. Models
are loaded once and cached (`st.cache_resource`). Errors such as a rate limit or running out of memory are shown
as a friendly message, not a crash.

---

## 4. Technology stack

| Layer | Technology | Version |
|---|---|---|
| Language | Python | 3.12 |
| Deep learning | PyTorch (CUDA 12.4 build) | 2.6.0 |
| Model library | sentence-transformers / transformers | 6.3.0 / 5.23.0 |
| Embedding model | BAAI/bge-m3 | |
| Reranker | BAAI/bge-reranker-v2-m3 | |
| Vector store | chromadb | 1.5.9 |
| Keyword search | rank-bm25 | 0.2.2 |
| LLM API | groq (model `openai/gpt-oss-120b`) | 1.7.0 |
| UI | streamlit | 1.68.0 |
| PDF and scraping | pypdfium2, fpdf2, requests, beautifulsoup4 | 5.15.2, 2.9.0, 2.34.2, 4.15.0 |
| Configuration | python-dotenv | 1.2.4 |

Development hardware: Windows 11 laptop, 7.7 GB RAM, NVIDIA RTX 2050 with 4 GB VRAM.

---

## 5. Execution instructions

The full setup is in the [README](README.md#5-execution-instructions). In short:

1. Create the venv, install PyTorch (CUDA or CPU build), then `pip install -r requirements.txt`.
2. Download and convert the models: `download_model.py`, `convert_embedder_safetensors.py`,
   `convert_models_fp16.py`.
3. Build the knowledge base, in this order: `extract_text` â†’ `build_metadata` â†’ `chunk_documents` â†’
   `embed_to_chroma` â†’ `build_bm25`.
4. Create `chatbot/.env` with `GROQ_API_KEY` (and `LOANFILE_RERANKER=off` on a low-memory machine).
5. Run `streamlit run app.py` and open http://localhost:8501.

**Configuration reference** (`chatbot/.env`):

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (required) | Groq API key. Never commit it: `.env` is in `.gitignore` |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | LLM used for answers |
| `GROQ_REASONING_EFFORT` | `low` | Reasoning effort of the model; low keeps answers fast and within token limits |
| `LOANFILE_RERANKER` | `on` | `off` = lite mode without the reranker |

**Adding a document:** put the PDF in the right `dataset/pdfs/` folder, add its metadata in
`build_metadata.py`, and rerun the five ingestion steps.

**Troubleshooting:**

| Symptom | Cause and fix |
|---|---|
| "The paging file is too small", "Memory allocation failure", CUDA out of memory with free VRAM | Not enough system memory. On Windows, GPU memory counts against the system commit limit too. Close other programs, use lite mode, or increase the Windows paging file and restart |
| HTTP 429 from Groq | Free-tier limit of 8,000 tokens per minute; the client retries automatically, so the answer just takes longer |
| Model download fails with a Xet error | Set `HF_HUB_DISABLE_XET=1` and rerun `download_model.py` |

---

## 6. Testing and results

| Test | What it checks | Result |
|---|---|---|
| `ingestion/test_hybrid.py` | 10 questions with known answer text: does the answer chunk appear in the results? | Hybrid: **10 / 10**; vector only: 9 / 10 |
| `rag/test_answers.py` | 8 end-to-end questions: fees, penal charges, KFS rule, digital lending, Hinglish, a bank-vs-NBFC question, a lender with no data (PNB), an off-topic question | Correct: HDFC fee (up to â‚¹6,500 + GST), SBI penal charges, NBFC KFS requirement, digital-lending contact (with withdrawn warning), PNB "not found", off-topic refusal. Not yet re-verified after prompt fixes: the bank-vs-NBFC question and the Hinglish reply |
| Streamlit headless test (lite mode) | UI renders; one loan question and one off-topic question | SBI penal charges answered correctly with citation in 10 s; cricket question correctly declined. Process memory 3.1 GB |

Speed: retrieval about 2 s, LLM about 1â€“2 s when not rate-limited.

---

## 7. Limitations

| Area | Limitation | Impact |
|---|---|---|
| Coverage | No RBI directions for banks; the two withdrawn RBI directions have no replacements in the dataset | Bank-rule questions rely on bank documents only |
| Freshness | Data collected 18â€“19 November 2026; 16 of 27 sources are unverified lender pages | Fees may be out of date; answers say so |
| Scope | 9 lenders, personal loans only | Other lenders and loan types are not covered |
| Reasoning | The bank-vs-NBFC prompt fix is not retested | Possible wrong scope on rare questions |
| Lite mode | No reranker; no relevance cutoff | Slightly less precise ranking; unrelated sources may appear under a refusal |
| Conversation | No memory between questions | Follow-up questions must be complete |
| Hardware | Full mode needs about 4.6 GB of free memory | Low-memory machines must use lite mode |
| Rate limits | Groq free tier: 8,000 tokens per minute, about 4,000 per answer | About 2 answers per minute |
| Text quality | Some PDFs extract with broken spacing ("RATE OF I NTEREST") | Slightly weaker keyword matching on those chunks |
| Advice | Information only | Does not recommend lenders or check eligibility |

---

## 8. Potential improvements

**Short term (phase 1):**
- Automated source-freshness pipeline (see section 9).
- Add the RBI directions for banks and the replacements of the withdrawn directions.
- Evaluation set of about 50 questions with automatic scoring of faithfulness, citation accuracy and refusals.
- Re-verify the bank-vs-NBFC and Hinglish behaviour.
- Hide the source list when the answer is a refusal.
- Fix broken spacing in extracted text before chunking.

**Medium term:**
- Live web search for recent changes, with results clearly marked as web sources.
- Conversation memory (rewrite follow-up questions into standalone ones before retrieval).
- LangChain / LangGraph agent routing: fee lookup, rule explanation, lender comparison, EMI calculation.
- Smaller or quantized models (int8, ONNX), or a hosted embedding/reranking API, so full mode runs on any
  machine.

**Later phases of LoanFile AI:**
- Lender comparison by total cost (APR, fees) for the user's profile.
- OCR document processing: PAN, Aadhaar, salary slips, bank statements.
- Borrower, lender and admin portals for the marketplace.

---

## 9. Question: one improvement I would make, and why

**If you could make only one improvement, what would it be, and why?**

**An automated source-freshness pipeline.**

**What it does:**
1. On a schedule (for example weekly), re-download every source in `metadata.csv`.
2. Compare each document with the stored version (hash of the extracted text) to detect what changed.
3. For RBI directions, check RBI's withdrawn and superseded notices and update `status`; flag new replacement
   directions for review.
4. Update `collected_date`, re-chunk and re-embed **only the changed documents**, and log a change report:
   which fees changed, which rules were withdrawn.
5. Mark a source `unverified` automatically if it cannot be re-checked for longer than a set period.

**Why this one, over the alternatives:**
- **Retrieval is no longer the weak point.** Hybrid search found the right chunk for 10 of 10 test questions,
  and the prompt rules handle citations and refusals. The largest remaining source of wrong answers is stale
  data.
- **The data goes stale fast.** 16 of the 27 sources are lender pages whose fees change without notice, and 2 of
  the 4 RBI directions in the dataset are already marked withdrawn.
- **Stale answers are the most dangerous kind.** A wrong fee quoted with a citation and a date looks
  trustworthy, so the user has no reason to double-check it.
- **It is the foundation for the product.** The marketplace will compare lenders, which is only fair if every
  lender's data is equally current. Manual updates do not scale beyond a handful of lenders.
- **It makes existing features reliable.** The status warnings and collected dates are only as good as the
  process that maintains them.

---

## 10. File reference

| Path | Purpose |
|---|---|
| `chatbot/app.py` | Streamlit chat UI |
| `chatbot/rag/answer.py` | `LoanAssistant`: retrieval, no-answer check, Groq call, system prompt |
| `chatbot/rag/test_answers.py` | End-to-end answer tests (8 questions) |
| `chatbot/retrieval/hybrid.py` | `HybridRetriever`: vector + BM25 + RRF + reranker + status weighting; source formatting |
| `chatbot/ingestion/extract_text.py` | PDF â†’ text with page markers and noise removal |
| `chatbot/ingestion/build_metadata.py` | Builds `dataset/metadata.csv` |
| `chatbot/ingestion/chunk_documents.py` | Topic, table and sliding-window chunking â†’ `dataset/chunks.jsonl` |
| `chatbot/ingestion/embed_to_chroma.py` | Embeds chunks into Chroma |
| `chatbot/ingestion/build_bm25.py` | Builds the BM25 index |
| `chatbot/ingestion/download_model.py` | Downloads bge-m3 and bge-reranker-v2-m3 |
| `chatbot/ingestion/ask.py`, `inspect_chunks.py` | Command-line retrieval check, chunk inspection |
| `chatbot/ingestion/test_retrieval.py`, `test_hybrid.py` | Retrieval tests |
| `chatbot/scripts/scrape_to_pdf.py` | Scrapes lender web pages into PDFs with heading sidecars |
| `chatbot/scripts/convert_*.py` | Convert models to fp16 safetensors |
| `chatbot/scripts/list_groq_models.py` | Lists models available to the Groq key |
| `chatbot/dataset/` | Source PDFs, extracted text, chunks, metadata |
| `chatbot/requirements.txt` | Pinned Python dependencies (install PyTorch separately) |
