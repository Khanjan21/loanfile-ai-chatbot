"""End-to-end test: ask the chatbot a set of questions and print the answers with their sources.

Run with the chatbot venv:  .venv\\Scripts\\python.exe rag\\test_answers.py
Covers: normal lookups, a withdrawn RBI rule, conflicting sources (HDFC blog vs official page),
Hinglish, a lender we have no data on, and an off-topic question.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.answer import MODEL, REASONING_EFFORT, LoanAssistant  # noqa: E402

QUESTIONS = [
    ("Can a bank charge a prepayment penalty on a floating rate personal loan?", None),
    ("What is the processing fee for an HDFC personal loan?", {"lender": "HDFC Bank"}),
    ("What penal charges does SBI apply if I miss an EMI?", {"lender": "SBI"}),
    ("Must an NBFC give the borrower a Key Facts Statement?", None),
    ("Can a digital lending app access my phone contacts?", None),
    ("personal loan par processing fee kitni hoti hai?", None),
    ("What is the personal loan interest rate at Punjab National Bank?", None),   # no PNB data
    ("Who won the cricket world cup in 2023?", None),                            # off-topic
]


def main() -> None:
    bot = LoanAssistant()
    print(f"Model: {MODEL} | reasoning effort: {REASONING_EFFORT}\n")
    for q, where in QUESTIONS:
        t = time.perf_counter()
        r = bot.ask(q, where)
        secs = time.perf_counter() - t
        print("=" * 100)
        print(f"Q: {q}" + (f"   [filter: {where}]" if where else ""))
        llm = f" (LLM {r['llm_seconds']:.1f}s)" if r.get("llm_seconds") else ""
        print(f"(top score {r['top_score']:.3f} | LLM called: {r['llm_called']} | {secs:.1f}s total{llm}"
              + (f" | {r['tokens']} tokens)" if r.get("tokens") else ")"))
        print("-" * 100)
        print(r["answer"])
        if r["sources"]:
            print("\nSources:")
            for s in r["sources"]:
                print(f"  [{s['n']}] {s['lender']} | {s['status']} | p{s['page']} | score {s['score']} | {s['section'][:80]}")
    print("=" * 100)


if __name__ == "__main__":
    main()
