"""LoanFile AI - Streamlit chat UI for the personal-loan RAG assistant.

Run from the chatbot folder with the venv:
    .venv\\Scripts\\streamlit run app.py
Needs chatbot/.env with GROQ_API_KEY, the two models in embedding_model/ and reranker_model/, and the built
vectorstore/ (see README.md).
"""
import streamlit as st

from rag.answer import MODEL, LoanAssistant
from retrieval.hybrid import reranker_enabled

st.set_page_config(page_title="LoanFile AI", page_icon="💬", layout="centered")

STATUS_BADGE = {"current": "🟢 current", "unverified": "🟡 unverified", "withdrawn": "🔴 withdrawn"}
LENDERS = ["All lenders", "RBI", "SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Mahindra Bank",
           "Bank of Baroda", "IDFC FIRST Bank", "Bajaj Finance", "Tata Capital"]
EXAMPLES = [
    "What is the processing fee for an HDFC personal loan?",
    "What penal charges does SBI apply if I miss an EMI?",
    "Must an NBFC give the borrower a Key Facts Statement?",
    "personal loan par processing fee kitni hoti hai?",
]


@st.cache_resource(show_spinner="Loading the search models (first start takes about a minute)...")
def load_assistant() -> LoanAssistant:
    return LoanAssistant()


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s['n']}] {s['lender']}** · {STATUS_BADGE.get(s['status'], s['status'])} · "
                        f"page {s['page']} · relevance {s['score']}  \n{s['section']}  \n[{s['url']}]({s['url']})")


# ── sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("LoanFile AI")
    st.caption("Ask about personal loans, lender fees and RBI rules in India.")
    lender = st.selectbox("Search only in", LENDERS)
    st.markdown("**Source status**  \n🟢 official, no sign of replacement  \n"
                "🟡 lender blog/guide, may be outdated  \n🔴 RBI marked it withdrawn")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    if not reranker_enabled():
        st.caption("Lite mode: reranker off to save memory (LOANFILE_RERANKER=off).")
    st.caption(f"Model: {MODEL} on Groq ·Information only, not financial advice. "
               "Always confirm with the lender's official Key Facts Statement.")

# ── chat ─────────────────────────────────────────────────────────────────────
st.title("💬 LoanFile AI")
if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown("Try one of these:")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources", []))

question = st.chat_input("Ask a question about personal loans...") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        where = None if lender == "All lenders" else {"lender": lender}
        try:
            bot = load_assistant()
            with st.spinner("Searching documents and writing an answer..."):
                result = bot.ask(question, where=where)
            answer, sources = result["answer"], result["sources"]
        except OSError as e:  # e.g. "paging file is too small" while loading the models on a low-RAM machine
            answer, sources = ("Sorry, the search models could not be loaded: not enough free memory "
                               f"(`{e}`). Close other programs and try again."), []
        except Exception as e:  # e.g. Groq rate limit or network error
            answer, sources = f"Sorry, something went wrong while answering: `{type(e).__name__}`. Please try again.", []
        st.markdown(answer)
        show_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
