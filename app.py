import hashlib
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag import create_rag_chain


PROJECT_DIR = Path(__file__).resolve().parent
PDF_PATH = PROJECT_DIR / "sample_college_handbook.pdf"
VECTOR_STORE_DIR = PROJECT_DIR / "faiss_index"

load_dotenv(PROJECT_DIR / ".env")

st.set_page_config(page_title="Handbook Assistant", page_icon="📚")
st.title("📚 Handbook Assistant")
st.write("Ask questions about the sample college handbook.")

if not PDF_PATH.is_file():
    st.error(f"Handbook PDF not found: {PDF_PATH}")
    st.stop()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    st.error("Set GOOGLE_API_KEY in your .env file or environment before starting the app.")
    st.stop()

pdf_hash = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()
api_key_hash = hashlib.sha256(api_key.encode()).hexdigest()
if (
    st.session_state.get("rag_chain_pdf_hash") != pdf_hash
    or st.session_state.get("rag_chain_api_key_hash") != api_key_hash
):
    with st.spinner("Preparing the handbook search index..."):
        vector_store_path = VECTOR_STORE_DIR / pdf_hash
        st.session_state.rag_chain = create_rag_chain(
            PDF_PATH,
            api_key,
            vector_store_path,
        )
    st.session_state.rag_chain_pdf_hash = pdf_hash
    st.session_state.rag_chain_api_key_hash = api_key_hash
    st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask a question about the handbook"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Finding an answer..."):
            answer = st.session_state.rag_chain.invoke(question)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
