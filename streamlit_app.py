import os
import streamlit as st
from dotenv import load_dotenv

from app.agent import ProcurementAgent
from app.utils import load_config

load_dotenv()

st.set_page_config(
    page_title="UK Procurement Tender Assistant",
    page_icon="📑",
    layout="wide",
)

config = load_config()
strategy = config["chunking"]["strategy"]


@st.cache_resource
def get_agent(selected_strategy):
    return ProcurementAgent(strategy=selected_strategy)


def source_text(sources):
    if not sources:
        return "No sources were returned."

    lines = []
    for item in sources:
        lines.append(
            f"- **{item.get('source', 'Unknown')}** "
            f"({item.get('doc_type', 'Unknown')}, "
            f"page {item.get('page', 'N/A')})"
        )
    return "\n".join(lines)


def show_scores(result):
    search = result.get("search_metrics", {})
    answer = result.get("answer_scores", {})

    st.subheader("Evaluation scores")

    if search:
        a, b, c, d = st.columns(4)
        a.metric("Precision", search.get("precision", "N/A"))
        b.metric("Recall", search.get("recall", "N/A"))
        c.metric("MRR", search.get("mrr", "N/A"))
        d.metric("NDCG", search.get("ndcg", "N/A"))

    if "grounding_pct" in answer:
        st.write(
            f"Grounding: **{answer['grounding_pct']}%** | "
            f"Supported claims: **{answer['tp_pct']}%** | "
            f"Unsupported claims: **{answer['fp_pct']}%** | "
            f"Relevance: **{answer['relevance']}**"
        )


st.title("📑 UK Public Procurement and Tender Assistant")
st.caption("Answers are based only on the documents in the project knowledge base.")

with st.sidebar:
    st.header("Project dashboard")
    st.write(f"Chunking strategy: **{strategy}**")
    st.write(f"Embedding model: `{config['embeddings']['model_name']}`")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is missing from your .env file.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                st.markdown(source_text(message["sources"]))

try:
    agent = get_agent(strategy)
except Exception as error:
    st.error("The vector index could not be loaded.")
    st.code(str(error))
    st.info(f"Run first: python app\\ingest.py {strategy}")
    st.stop()

question = st.chat_input(
    "Ask about eligibility, deadlines, deposits or evaluation criteria"
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching procurement documents..."):
            result = agent.query(question)

        st.markdown(result["answer"])

        if result.get("sources"):
            with st.expander("Sources", expanded=True):
                st.markdown(source_text(result["sources"]))

        show_scores(result)
        st.caption(
            f"Status: {result.get('status')} | "
            f"Search retries: {result.get('search_retries')} | "
            f"Answer retries: {result.get('answer_retries')}"
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result.get("sources", [])
    })
