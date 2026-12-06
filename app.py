"""
app.py
------
Streamlit UI: wires together ingest.py -> vectorstore.py -> rag_chain.py
into the end-to-end flow:

    PDF Upload -> Chunk -> Embedding -> Store -> Ask Question -> Retrieve -> LLM Answer

Run with:  streamlit run app.py
"""

import os
import tempfile
import streamlit as st

import config
from ingest import process_pdf
from vectorstore import build_vectorstore, load_vectorstore, get_retriever
from rag_chain import ask_question

st.set_page_config(page_title="AI Company Knowledge Assistant", page_icon="📚", layout="wide")

# ---------------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------------
# WHY session_state: Streamlit re-runs the ENTIRE script top-to-bottom on
# every user interaction (button click, text input, etc). Without storing
# the vectorstore/retriever/chat history in st.session_state, they'd be
# rebuilt from scratch (or wiped) on every single interaction. This is one
# of the most common early Streamlit bugs -- knowing this cold is a good
# interview signal about how Streamlit actually works under the hood.
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (question, answer, sources)

# ---------------------------------------------------------------------------
# SIDEBAR: config + document upload
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📚 Knowledge Assistant")
    st.caption("RAG pipeline: PDF → Chunks → Embeddings → ChromaDB → LLM")

    st.divider()
    st.subheader("1. LLM Provider")
    provider = st.selectbox("Choose LLM", ["gemini", "openai"], index=0)

    api_key = st.text_input(
        f"{'Google' if provider == 'gemini' else 'OpenAI'} API Key",
        type="password",
        value=os.getenv("GOOGLE_API_KEY" if provider == "gemini" else "OPENAI_API_KEY", ""),
    )
    if api_key:
        if provider == "gemini":
            config.GOOGLE_API_KEY = api_key
        else:
            config.OPENAI_API_KEY = api_key

    st.divider()
    st.subheader("2. Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs", type=["pdf"], accept_multiple_files=True
    )

    process_clicked = st.button("Process Documents", type="primary", use_container_width=True)

    st.divider()
    if os.path.exists(config.PERSIST_DIR) and os.listdir(config.PERSIST_DIR):
        if st.button("Load previously saved knowledge base", use_container_width=True):
            with st.spinner("Reconnecting to existing ChromaDB..."):
                st.session_state.vectorstore = load_vectorstore()
                st.session_state.retriever = get_retriever(st.session_state.vectorstore)
            st.success("Loaded existing knowledge base.")

# ---------------------------------------------------------------------------
# PROCESS UPLOADED PDFs -> CHUNK -> EMBED -> STORE
# ---------------------------------------------------------------------------
if process_clicked:
    if not uploaded_files:
        st.sidebar.error("Upload at least one PDF first.")
    else:
        all_chunks = []
        progress = st.sidebar.progress(0, text="Starting...")

        for i, uploaded_file in enumerate(uploaded_files):
            # Streamlit gives us an in-memory file object; PyPDFLoader needs
            # a real file path, so we write it to a temp file first.
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            progress.progress(
                (i + 0.5) / len(uploaded_files),
                text=f"Chunking {uploaded_file.name}...",
            )
            chunks = process_pdf(tmp_path)
            # Overwrite the source metadata with the real filename instead
            # of the ugly temp path, so citations in the UI look clean.
            for c in chunks:
                c.metadata["source"] = uploaded_file.name
            all_chunks.extend(chunks)
            os.remove(tmp_path)

        progress.progress(0.9, text="Embedding and storing in ChromaDB...")
        st.session_state.vectorstore = build_vectorstore(all_chunks)
        st.session_state.retriever = get_retriever(st.session_state.vectorstore)
        progress.progress(1.0, text="Done.")

        st.sidebar.success(
            f"Processed {len(uploaded_files)} file(s) into {len(all_chunks)} chunks. Ready to answer questions."
        )

# ---------------------------------------------------------------------------
# MAIN AREA: CHAT
# ---------------------------------------------------------------------------
st.header("Ask your documents")

if st.session_state.retriever is None:
    st.info("Upload PDF(s) in the sidebar and click **Process Documents** to get started.")
else:
    question = st.chat_input("Ask a question about your uploaded documents...")

    if question:
        if not (config.GOOGLE_API_KEY or config.OPENAI_API_KEY):
            st.error("Enter an API key in the sidebar first.")
        else:
            with st.spinner("Retrieving relevant chunks and generating answer..."):
                try:
                    answer, sources = ask_question(question, st.session_state.retriever, provider)
                    st.session_state.chat_history.append((question, answer, sources))
                except Exception as e:
                    st.error(f"Error: {e}")

    # Render chat history, most recent first
    for q, a, sources in reversed(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.write(a)
            with st.expander(f"View {len(sources)} source chunk(s) used"):
                for i, doc in enumerate(sources, start=1):
                    st.markdown(
                        f"**Chunk {i}** — `{doc.metadata.get('source', 'unknown')}`, "
                        f"page {doc.metadata.get('page', '?')}"
                    )
                    st.text(doc.page_content[:500])
                    st.divider()
