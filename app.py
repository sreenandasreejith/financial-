"""
Streamlit frontend for the Financial Document RAG Assistant.

Run with:
    streamlit run frontend/app.py
"""
import os
import sys
import tempfile

import streamlit as st

# Allow running `streamlit run frontend/app.py` from the project root.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rag_pipeline import RAGPipeline  # noqa: E402

st.set_page_config(page_title="Financial Document RAG Assistant", page_icon="💳", layout="wide")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()
if "ingested_docs" not in st.session_state:
    st.session_state.ingested_docs = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("💳 Financial Document RAG Assistant")
st.caption(
    "Upload a credit card statement, invoice, receipt, or expense report, "
    "then ask questions like *'Why was this charge deducted?'*"
)

with st.sidebar:
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader(
        "PDF, PNG, JPG, or JPEG",
        type=["pdf", "png", "jpg", "jpeg"],
    )

    if uploaded_file is not None:
        if st.button("Process Document", type="primary"):
            with st.spinner("Extracting text, chunking, embedding, and storing..."):
                suffix = os.path.splitext(uploaded_file.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name
                try:
                    summary = st.session_state.pipeline.ingest_document(tmp_path)
                    st.session_state.ingested_docs.append(summary["source"])
                    st.success(
                        f"Processed '{summary['source']}' into {summary['num_chunks']} chunks."
                    )
                except Exception as e:
                    st.error(f"Failed to process document: {e}")
                finally:
                    os.remove(tmp_path)

    if st.session_state.ingested_docs:
        st.divider()
        st.subheader("Documents in vector store")
        for doc in st.session_state.ingested_docs:
            st.write(f"• {doc}")

    st.divider()
    if st.button("🗑️ Clear all documents"):
        st.session_state.pipeline.vector_store.reset()
        st.session_state.ingested_docs = []
        st.session_state.chat_history = []
        st.rerun()

st.divider()
st.subheader("💬 Ask a question")

for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        with st.expander("Retrieved context (sources)"):
            for i, chunk in enumerate(turn["sources"]):
                st.markdown(f"**Chunk {i} — {chunk['source']}** (distance: {chunk['distance']:.4f})")
                st.text(chunk["text"])

question = st.chat_input("e.g. Why was I charged $45.99 on July 3rd?")

if question:
    if st.session_state.pipeline.vector_store.document_count() == 0:
        st.warning("Please upload and process a document first.")
    else:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating answer..."):
                try:
                    result = st.session_state.pipeline.ask(question)
                    st.write(result["answer"])
                    with st.expander("Retrieved context (sources)"):
                        for i, chunk in enumerate(result["sources"]):
                            st.markdown(
                                f"**Chunk {i} — {chunk['source']}** (distance: {chunk['distance']:.4f})"
                            )
                            st.text(chunk["text"])
                    st.session_state.chat_history.append(
                        {
                            "question": question,
                            "answer": result["answer"],
                            "sources": result["sources"],
                        }
                    )
                except Exception as e:
                    st.error(f"Error generating answer: {e}")
