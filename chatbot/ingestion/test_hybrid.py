"""Compare vector-only retrieval against hybrid + reranker on the sample questions.

Run with the chatbot venv:  .venv\\Scripts\\python.exe ingestion\\test_hybrid.py
Each question has an `expect` regex describing the chunk that actually answers it (checked against
heading + text, case-insensitive). We report the rank where that chunk first appears in each method.
"""
import re
import sys
from pathlib import Path

CHATBOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CHATBOT))
from retrieval.hybrid import HybridRetriever  # noqa: E402

# (question, filter, regex that identifies a chunk which answers it)
CASES = [
    ("Can a bank charge a prepayment penalty on a floating rate personal loan?", None, r"shall not levy (any )?pre-?payment charges"),
    ("What is the processing fee for an HDFC personal loan?", {"lender": "HDFC Bank"}, r"processing (fee|charges).{0,80}(2\.5|6,500)"),  # blog says 2.5%, official page up to Rs 6,500 + GST
    ("What penal charges does SBI apply for delayed EMI payment?", {"lender": "SBI"}, r"penal interest"),
    ("Must an NBFC give the borrower a Key Facts Statement?", {"lender_type": "regulator"}, r"shall provide a KFS to all prospective borrowers"),
    ("What are the foreclosure charges for ICICI personal loan?", {"lender": "ICICI Bank"}, r"(fore|pre)[- ]?clos"),
    ("Which documents should I read before signing a loan agreement?", None, r"before signing"),
    ("Bajaj Finance bounce charges", {"lender": "Bajaj Finance"}, r"bounce charges.{0,40}Rs\.? ?700"),
    ("Can a digital lending app access my phone contacts?", None, r"contact list|call logs"),
    ("personal loan par processing fee kitni hoti hai?", None, r"processing fee"),
    ("What is the Annual Percentage Rate (APR) in a loan?", None, r"Annual Percentage Rate \(APR\) means"),
]
SHOW = 5


def first_hit(chunks: list[tuple[str, str]], pattern: str) -> int | None:
    rx = re.compile(pattern, re.I | re.S)
    return next((i for i, (h, t) in enumerate(chunks, 1) if rx.search(f"{h}\n{t}")), None)


def main() -> None:
    r = HybridRetriever()
    vec_hits = hyb_hits = 0
    rows = []
    for q, where, expect in CASES:
        vec_ids = r.vector_search(q, where, 30)
        vec = [(r.store[c]["meta"]["heading"], r.store[c]["text"]) for c in vec_ids]
        hits = r.search(q, where, top_n=SHOW)
        hyb = [(h["meta"]["heading"], h["text"]) for h in hits]
        v_rank, h_rank = first_hit(vec, expect), first_hit(hyb, expect)
        vec_hits += bool(v_rank and v_rank <= SHOW)
        hyb_hits += bool(h_rank)
        rows.append((q, v_rank, h_rank))

        print("=" * 110)
        print(f"Q: {q}" + (f"   [filter: {where}]" if where else ""))
        print(f"   answer chunk rank -> vector-only: {v_rank or '>30'} | hybrid+rerank: {h_rank or f'not in top {SHOW}'}")
        for i, h in enumerate(hits, 1):
            m = h["meta"]
            print(f"   {i}. final={h['final_score']:.3f} rerank={h['rerank_score']:.3f} "
                  f"(vec#{h['vector_rank'] or '-'}, bm25#{h['bm25_rank'] or '-'}) "
                  f"| {m['lender']} | {m['doc_type']} | {m['status']} | p{m['page']}")
            print(f"      {m['heading'][:120]}")

    print("=" * 110)
    print(f"\nAnswer chunk in top {SHOW}:  vector-only {vec_hits}/{len(CASES)}  |  hybrid+rerank {hyb_hits}/{len(CASES)}")
    print(f"{'question':70} {'vector':>8} {'hybrid':>8}")
    for q, v, h in rows:
        print(f"{q[:70]:70} {str(v or '>30'):>8} {str(h or '-'):>8}")


if __name__ == "__main__":
    main()
