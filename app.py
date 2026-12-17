"""
PDF RAG Knowledge Base (GenAI-LinguaAI)
---------------------------------------
Interactive Streamlit PDF Q&A assistant powered by:
  - PyPDFLoader + RecursiveCharacterTextSplitter (800 / 120)
  - HuggingFaceEmbeddings (`sentence-transformers/all-MiniLM-L6-v2`) + ChromaDB
  - MMR retrieval + modern LangChain LCEL + Google Gemini
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "gemini-3.6-flash"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

SYSTEM_PROMPT = """You are a factual document question-answering assistant.
Answer the question using ONLY the provided document context.

Rules:
1. If the answer is not present in the context, reply exactly:
   "I cannot find the answer in the uploaded document."
2. Do not invent information or use outside knowledge.
3. Keep the answer clear, concise, and cite page numbers where helpful.

Context:
{context}
"""


# ---------------------------------------------------------------------------
# Secrets & Cached Resources
# ---------------------------------------------------------------------------
def configure_secrets() -> str:
    """Read `st.secrets` first (Streamlit Cloud), falling back to `.env`."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ[key] = str(value)
    except Exception:
        pass

    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    return os.getenv("GOOGLE_API_KEY", "").strip()


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load local CPU embeddings once across all sessions."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


@st.cache_resource(show_spinner="Connecting to Gemini...")
def get_llm(api_key: str, model_name: str) -> ChatGoogleGenerativeAI:
    """Initialize and cache the Gemini chat model."""
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.2,
        google_api_key=api_key,
    )


# ---------------------------------------------------------------------------
# PDF Processing & RAG Helpers
# ---------------------------------------------------------------------------
def process_pdf(uploaded_file: Any) -> Tuple[Chroma, int, int]:
    """Load uploaded PDF, validate readable text, split, and index in Chroma."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        if not documents:
            raise ValueError("The PDF does not contain readable text.")

        total_text = sum(len(doc.page_content.strip()) for doc in documents)
        if total_text < 50:
            raise ValueError(
                "Very little readable text was found in this PDF. "
                "This may be a scanned PDF requiring OCR."
            )

        for doc in documents:
            doc.metadata["source"] = uploaded_file.name

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=SEPARATORS,
            add_start_index=True,
        )
        splits = text_splitter.split_documents(documents)
        if not splits:
            raise ValueError("Could not create text chunks.")

        embeddings = get_embeddings()

        # Unique collection per upload avoids stale chunks from previous PDFs
        collection_name = f"pdf_rag_{uuid.uuid4().hex[:10]}"
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            collection_name=collection_name,
        )
        return vectorstore, len(documents), len(splits)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def format_docs(docs: List[Document]) -> str:
    """Format retrieved chunks with 1-indexed page labels."""
    formatted: List[str] = []
    for idx, doc in enumerate(docs, start=1):
        raw_page = doc.metadata.get("page")
        page_label = raw_page + 1 if isinstance(raw_page, int) else "Unknown"
        formatted.append(f"[Excerpt {idx} | Page {page_label}]\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(formatted)


def extract_sources(docs: List[Document], snippet_chars: int = 320) -> List[Dict[str, Any]]:
    """Convert retrieved Documents into persistent source dicts for chat history."""
    sources: List[Dict[str, Any]] = []
    for doc in docs:
        raw_page = doc.metadata.get("page")
        page_number = raw_page + 1 if isinstance(raw_page, int) else "Unknown"
        cleaned = " ".join(doc.page_content.split())
        snippet = (
            cleaned[:snippet_chars].rstrip() + "..."
            if len(cleaned) > snippet_chars
            else cleaned
        )
        sources.append(
            {
                "filename": doc.metadata.get("source", "Uploaded PDF"),
                "page": page_number,
                "snippet": snippet,
            }
        )
    return sources


def answer_question(
    question: str,
    vectorstore: Chroma,
    llm: ChatGoogleGenerativeAI,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Retrieve diverse chunks via MMR and generate a grounded answer via LCEL."""
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 15, "lambda_mult": 0.6},
    )
    retrieved_docs = retriever.invoke(question)
    context_text = format_docs(retrieved_docs)

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
        ]
    )
    chain = (
        {
            "context": RunnableLambda(lambda x: x["context"]),
            "input": RunnableLambda(lambda x: x["input"]),
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke({"context": context_text, "input": question}).strip()
    return answer, extract_sources(retrieved_docs)


def render_sources(sources: List[Dict[str, Any]]) -> None:
    """Render expandable source citations beneath an assistant response."""
    if not sources:
        return
    with st.expander(f"📖 View Sources ({len(sources)})"):
        for idx, src in enumerate(sources, start=1):
            st.markdown(f"**Source {idx} · `{src['filename']}` — Page {src['page']}**")
            st.caption(src["snippet"])


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    # Must be the first Streamlit command
    st.set_page_config(
        page_title="PDF RAG Knowledge Base",
        page_icon="📚",
        layout="wide",
    )

    api_key = configure_secrets()
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_LLM_MODEL)

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "doc_stats" not in st.session_state:
        st.session_state.doc_stats = None

    st.title("📚 PDF RAG Knowledge Base")
    st.caption("Ask questions about your PDF using RAG + ChromaDB + Gemini")

    if not api_key or api_key == "your_google_api_key_here":
        st.error(
            "Google API key not found. Add `GOOGLE_API_KEY` to `.streamlit/secrets.toml` "
            "(for Streamlit Cloud) or `.env` (for local runs)."
        )
        st.stop()

    llm = get_llm(api_key=api_key, model_name=model_name)

    # Sidebar Configuration
    with st.sidebar:
        st.title("⚙️ Configuration")
        uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])

        if uploaded_file and st.button("📥 Process Document", use_container_width=True):
            with st.spinner("Processing PDF and building vector index..."):
                try:
                    if st.session_state.vectorstore is not None:
                        try:
                            st.session_state.vectorstore.delete_collection()
                        except Exception:
                            pass

                    vectorstore, page_count, chunk_count = process_pdf(uploaded_file)
                    st.session_state.vectorstore = vectorstore
                    st.session_state.doc_stats = {
                        "name": uploaded_file.name,
                        "pages": page_count,
                        "chunks": chunk_count,
                    }
                    st.session_state.messages = []
                    st.success("✅ PDF processed successfully!")
                except Exception as exc:
                    st.error(f"❌ Error:\n\n{exc}")

        if st.session_state.doc_stats:
            stats = st.session_state.doc_stats
            st.divider()
            st.markdown(f"**Active PDF:** `{stats['name']}`")
            c1, c2 = st.columns(2)
            c1.metric("Pages", stats["pages"])
            c2.metric("Chunks", stats["chunks"])

        st.divider()
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Render Persistent Chat History (including Sources)
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    # Chat Input
    user_question = st.chat_input("Ask a question about your document...")
    if user_question:
        if st.session_state.vectorstore is None:
            st.warning("⚠️ Please upload and process a PDF first.")
            return

        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching document..."):
                try:
                    answer, sources = answer_question(
                        question=user_question,
                        vectorstore=st.session_state.vectorstore,
                        llm=llm,
                    )
                    st.markdown(answer)
                    render_sources(sources)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )
                except Exception as exc:
                    st.error(f"❌ Error while answering:\n\n{exc}")


if __name__ == "__main__":
    main()
