import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from rag import ingest_files, answer_question, list_sources

load_dotenv()
st.set_page_config(page_title="Intelligent Document Q&A", page_icon="📚", layout="wide")
st.title("📚 Intelligent Document Q&A System")
st.caption("Ask questions about your uploaded PDFs and text files using Retrieval-Augmented Generation (RAG).")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is missing. Copy .env.example to .env and add your API key.")
    st.stop()

with st.sidebar:
    st.header("1. Upload documents")
    uploads = st.file_uploader("Choose PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Process documents", type="primary", disabled=not uploads):
        with st.spinner("Extracting text, creating embeddings and indexing documents..."):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    paths = []
                    for item in uploads:
                        path = os.path.join(tmp, item.name)
                        with open(path, "wb") as f:
                            f.write(item.getbuffer())
                        paths.append(path)
                    count = ingest_files(paths)
                st.success(f"Indexed {count} text chunks.")
            except Exception as exc:
                st.error(f"Document processing failed: {exc}")

    st.divider()
    st.header("2. Indexed sources")
    sources = list_sources()
    if sources:
        for source in sources:
            st.write("•", source)
    else:
        st.caption("No documents indexed yet.")

st.subheader("Ask your documents")
question = st.text_input("Enter a question", placeholder="What are the main points in the uploaded document?")
if st.button("Get answer", disabled=not question.strip()):
    with st.spinner("Searching documents and generating an answer..."):
        try:
            result = answer_question(question)
            st.markdown("### Answer")
            st.write(result["answer"])
            st.markdown("### Retrieved sources")
            for i, item in enumerate(result["sources"], 1):
                with st.expander(f"Source {i}: {item['source']} (similarity score: {item['score']:.3f})"):
                    st.write(item["text"])
            st.caption("Answers are generated from retrieved document passages. Verify important information against the original document.")
        except Exception as exc:
            st.error(f"Could not generate an answer: {exc}")

st.divider()
st.caption("Mini Project | RAG | OpenAI embeddings + ChromaDB + Streamlit + Langfuse")
