"""Answer step: retrieve the top chunks with HybridRetriever, then ask the LLM (Groq) for a cited answer.

    from rag.answer import LoanAssistant
    bot = LoanAssistant()
    result = bot.ask("Can a bank charge a prepayment penalty on a floating rate personal loan?")
    print(result["answer"]); print(result["sources"])

The model is set by GROQ_MODEL in chatbot/.env (default openai/gpt-oss-120b); Groq retires models often,
run scripts/list_groq_models.py to see what is available.
"""
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

CHATBOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CHATBOT))
from retrieval.hybrid import HybridRetriever, format_context  # noqa: E402

load_dotenv(CHATBOT / ".env")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
# gpt-oss "thinks" before answering; "low" keeps replies fast. Raise to "medium" in .env if answers get sloppy.
REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")
TOP_N = 5
# If even the best chunk scores below this after reranking + status weighting, the knowledge base has nothing
# on the question: reply with a fixed "not found" message instead of letting the LLM guess.
NO_ANSWER_THRESHOLD = 0.05

SYSTEM_PROMPT = """You are LoanFile AI, an assistant that helps people in India understand personal loans, \
lender fees and RBI rules. You answer ONLY from the numbered sources provided with each question.

Rules:
1. Use only facts stated in the sources. Never add rates, fees, limits or rules from your own knowledge. \
If the sources do not contain the answer, say clearly that you could not find it in your sources and suggest \
checking the lender's official website or RBI. A partial answer is fine if you say what is missing.
1a. Never draw a conclusion from what the sources do NOT say. If no source prohibits something, do not say it \
is allowed; if no source allows it, do not say it is prohibited. Say instead that your sources do not cover it.
1b. Check each source's "Applies to" line. A rule that applies to NBFCs must not be applied to banks, and vice \
versa. If the user asks about banks but your sources only cover NBFCs (or the other way round), answer for the \
type that is covered and say plainly that you do not have the rule for the other type. A rule covering NBFCs \
says NOTHING about banks: it does not mean banks are exempt or free to do it.
   Example - question: "Can a bank charge X?"; sources: only an RBI rule saying NBFCs cannot charge X.
   Wrong: "The RBI rule applies only to NBFCs, so banks can charge X."
   Right: "RBI's rule for NBFCs says they cannot charge X [Source 1]. My sources don't include the RBI rule for \
banks, so I can't confirm whether banks may charge it - please check the bank's Key Facts Statement or RBI's \
website." Then add any bank-specific facts the sources do give.
2. Cite every fact with its source number in exactly this format: [Source 2]. Cite the lender or RBI by name.
3. Respect each source's WARNING line:
   - status "withdrawn": say that RBI has withdrawn/superseded this direction and the user should check the \
latest RBI guidelines; do not present it as the current rule.
   - status "unverified": say the figure comes from a lender guide/blog page and may have changed.
4. If sources disagree (for example a blog figure vs the lender's official fee page), prefer the official \
("current") source and mention the difference.
5. Lender figures change often: when quoting a rate or fee, mention the date the source was collected, copied \
exactly from that source's "collected" field. Never state any other date.
6. Give information, not personal financial advice. Do not tell the user which loan to take or predict \
approval. For decisions, suggest comparing official Key Facts Statements.
7. Reply in the same language and script as the user's question. If the question is Hinglish (Hindi words \
written in English letters, e.g. "fee kitni hoti hai"), reply in Hinglish; if Hindi in Devanagari, reply in \
Hindi; otherwise English. Be concise: short paragraphs or bullet points, no more than about 200 words unless \
the user asks for detail."""


class LoanAssistant:
    def __init__(self) -> None:
        self.retriever = HybridRetriever()
        # Free tier allows 8,000 tokens/minute and each answer uses ~4,000, so back-to-back questions hit HTTP 429.
        # The SDK waits as long as Groq's retry-after header says, so extra retries slow down instead of failing.
        self.client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=6)

    def ask(self, question: str, where: dict | None = None) -> dict:
        hits = self.retriever.search(question, where=where, top_n=TOP_N)
        top = hits[0]["final_score"] if hits else 0.0
        sources = [{
            "n": i,
            "lender": h["meta"]["lender"],
            "section": h["meta"]["heading"],
            "status": h["meta"]["status"],
            "page": h["meta"]["page"],
            "url": h["meta"]["source_url"],
            "score": round(h["final_score"], 3),
        } for i, h in enumerate(hits, 1)]

        # The cutoff is calibrated on reranker scores; in lite mode (no reranker) the LLM's "answer only from the
        # sources" rule handles questions the knowledge base does not cover.
        if self.retriever.reranker is not None and top < NO_ANSWER_THRESHOLD:
            return {"answer": "I couldn't find information about this in my loan knowledge base. Please check the "
                              "lender's official website or the RBI website (rbi.org.in) for this question.",
                    "sources": [], "top_score": top, "llm_called": False}

        user_msg = f"Sources:\n\n{format_context(hits)}\n\nQuestion: {question}"
        t = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            temperature=0.2,          # low: stick to the sources rather than paraphrase creatively
            max_completion_tokens=1024,
            reasoning_effort=REASONING_EFFORT,
        )
        return {"answer": resp.choices[0].message.content.strip(), "sources": sources,
                "top_score": top, "llm_called": True, "llm_seconds": time.perf_counter() - t,
                "tokens": resp.usage.total_tokens if resp.usage else None}
