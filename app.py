import os
from typing import Any
from uuid import uuid4

import streamlit as st

from chroma_store import MediAssistChromaStore
from pubmed import PubMedRetriever
from rag_pipeline import MediAssistRAGPipeline

# --------------------------------------------------
# 1. Page Configuration & Secrets/Env
# --------------------------------------------------

st.set_page_config(
    page_title="MediAssist-AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

for _secret_key in ("GROQ_API_KEY", "GROQ_MODEL", "EMBEDDING_MODEL"):
    if _secret_key in st.secrets or os.environ.get(_secret_key):
        os.environ[_secret_key] = str(st.secrets[_secret_key])

DEFAULT_SEARCH_TERM = (
    '("intermittent fasting" OR "time-restricted feeding" OR "alternate day fasting") '
    'AND ("obesity" OR "type 2 diabetes" OR "metabolic")'
)
DEFAULT_PERSIST_DIR = "./chroma_db"
MAX_PUBMED_ARTICLES = 300
DEFAULT_TOP_K = 5
MAX_ANSWER_CHARS = 5000


# --------------------------------------------------
# 2. Custom Styling
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .gradient-header {
        background: linear-gradient(90deg, #0ea5e9 0%, #6366f1 55%, #10b981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.2rem;
        margin-bottom: 0.2rem;
    }

    .sub-caption {
        color: #64748b;
        font-size: 0.95rem;
        margin-bottom: 1.25rem;
    }

    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 0.9rem 1.15rem;
        margin-bottom: 0.75rem;
        border: 1px solid rgba(128, 128, 128, 0.14);
    }

    .stButton > button {
        border-radius: 10px !important;
        font-weight: 500 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# 3. Per-Session Isolation & Initialization
# --------------------------------------------------

if "workspace_id" not in st.session_state:
    st.session_state.workspace_id = uuid4().hex

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Welcome to **MediAssist-AI**. Enter a PubMed search query in the sidebar "
                "and click **Search** to index studies, then ask concise evidence-based questions."
            ),
            "sources": None,
        }
    ]

if "search_status" not in st.session_state:
    st.session_state.search_status = None


@st.cache_resource
def get_session_store(persist_dir: str, collection_name: str) -> MediAssistChromaStore:
    return MediAssistChromaStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )


def build_rag_pipeline(store: MediAssistChromaStore, n_results: int) -> MediAssistRAGPipeline:
    api_key = os.environ.get("GROQ_API_KEY", "").strip() or None
    configured_model = os.environ.get("GROQ_MODEL", "").strip() or None
    rag = MediAssistRAGPipeline(
        store=store,
        groq_api_key=api_key,
        model=configured_model,
        n_results=n_results,
    )
    rag.SYSTEM_PROMPT += (
        f"\nAlways include inline [PMID: ...] citations for every claim drawn from Context. "
        f"Keep the total response concise and strictly under {MAX_ANSWER_CHARS} characters."
    )
    return rag


session_collection_name = f"mediassist_{st.session_state.workspace_id}"
vector_store = get_session_store(DEFAULT_PERSIST_DIR, session_collection_name)


# --------------------------------------------------
# 4. Sidebar: PubMed Search Query, Max Articles & Search
# --------------------------------------------------

with st.sidebar:
    search_term = st.text_area(
        "PubMed Search Query",
        value=DEFAULT_SEARCH_TERM,
        height=110,
    )
    max_articles = st.slider(
        "Max Articles",
        min_value=10,
        max_value=MAX_PUBMED_ARTICLES,
        value=100,
        step=10,
    )

    if st.button("Search", type="primary", use_container_width=True):
        query_text = search_term.strip()
        capped_limit = min(int(max_articles), MAX_PUBMED_ARTICLES)
        if not query_text:
            st.session_state.search_status = ("warning", "Please enter a PubMed search query.")
        else:
            with st.spinner("Searching PubMed and indexing abstracts..."):
                pmids = PubMedRetriever.search_pubmed_articles(
                    search_term=query_text,
                    max_results=capped_limit,
                )
                articles: list[dict[str, Any]] = (
                    PubMedRetriever.fetch_pubmed_abstracts(pmids) if pmids else []
                )
                ingested = vector_store.ingest_articles(
                    articles=articles,
                    search_term=query_text,
                )
            st.session_state.search_status = (
                "success",
                f"Indexed {ingested} articles in your session ({vector_store.count()} total).",
            )

    if st.session_state.search_status:
        level, msg = st.session_state.search_status
        getattr(st, level)(msg)


# --------------------------------------------------
# 5. Main Window: Header, Chat History & Citations
# --------------------------------------------------

st.markdown('<div class="gradient-header">🩺 MediAssist-AI</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="sub-caption">'
    f'Evidence Q&amp;A on intermittent fasting &bull; Session index: '
    f'<strong>{vector_store.count()}</strong> articles &bull; Max <strong>{MAX_ANSWER_CHARS}</strong> chars'
    f'</div>',
    unsafe_allow_html=True,
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📌 View Cited Sources"):
                for src in message["sources"]:
                    pmid = src.get("pmid", "N/A")
                    title = src.get("title", "No Title")
                    year = src.get("publication_date", "Unknown Year")
                    journal = src.get("journal", "Unknown Journal")
                    st.markdown(f"- **[PMID: {pmid}]** {title} — *{journal}* ({year})")

if query := st.chat_input("Ask a question about intermittent fasting..."):
    q_text = query.strip()
    if q_text:
        st.session_state.messages.append({"role": "user", "content": q_text, "sources": None})
        with st.chat_message("user"):
            st.markdown(q_text)

        with st.chat_message("assistant"):
            try:
                if vector_store.count() == 0:
                    raise RuntimeError(
                        "Your session vector index is empty. Search and index PubMed articles in the sidebar first."
                    )

                with st.spinner("Searching sources & synthesizing..."):
                    rag = build_rag_pipeline(store=vector_store, n_results=DEFAULT_TOP_K)
                    result = rag.generate_response(
                        query=q_text,
                        n_results=DEFAULT_TOP_K,
                        max_tokens=1000,
                    )

                answer = (result.get("answer") or "")[:MAX_ANSWER_CHARS]
                sources = result.get("sources") or []

                # Ensure every answer includes explicit citation markers if sources exist
                if sources and "[PMID:" not in answer:
                    top_pmids = ", ".join(f"PMID: {s['pmid']}" for s in sources[:3] if s.get("pmid"))
                    if top_pmids:
                        suffix = f" [{top_pmids}]"
                        answer = f"{answer[: MAX_ANSWER_CHARS - len(suffix)]}{suffix}"

                st.markdown(answer)

                if sources:
                    with st.expander("📌 View Cited Sources"):
                        for src in sources:
                            pmid = src.get("pmid", "N/A")
                            title = src.get("title", "No Title")
                            year = src.get("publication_date", "Unknown Year")
                            journal = src.get("journal", "Unknown Journal")
                            st.markdown(f"- **[PMID: {pmid}]** {title} — *{journal}* ({year})")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )

            except RuntimeError as exc:
                warn_msg = f"⚠️ {exc}"
                st.warning(warn_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": warn_msg, "sources": None}
                )
            except Exception as exc:
                err_msg = f"❌ Error generating response: {exc}"
                st.error(err_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": err_msg, "sources": None}
                )