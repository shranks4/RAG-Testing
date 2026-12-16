from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain(pdf_path: Path, api_key: str, vector_store_path: Path):
    """Build a question-answering chain for a PDF, reusing its saved index."""
    embedder = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )
    if (vector_store_path / "index.faiss").exists():
        vector_store = FAISS.load_local(
            str(vector_store_path),
            embedder,
            allow_dangerous_deserialization=True,
        )
    else:
        docs = PyPDFLoader(str(pdf_path)).load()
        if not docs:
            raise ValueError("The handbook PDF does not contain any readable pages.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True,
        )
        chunks = text_splitter.split_documents(docs)
        if not chunks:
            raise ValueError("The handbook PDF does not contain any searchable text.")

        vector_store = FAISS.from_documents(documents=chunks, embedding=embedder)
        vector_store.save_local(str(vector_store_path))

    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-lite-latest",
        temperature=0.7,
        google_api_key=api_key,
    )
    rag_prompt = ChatPromptTemplate.from_template(
        """
You are a helpful academic assistant. Answer the question using ONLY the provided context below.
If you do not know the answer based on the context, say "I cannot find that information in the handbook."

Context:
{context}

Question: {question}
Answer:
"""
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | rag_prompt
        | llm
        | StrOutputParser()
    )
