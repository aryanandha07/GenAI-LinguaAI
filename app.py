import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)

from langchain_core.prompts import ChatPromptTemplate


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error(
        "Google API key not found. "
        "Please add GOOGLE_API_KEY to your .env file."
    )
    st.stop()


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="PDF RAG Knowledge Base",
    page_icon="📚",
    layout="wide"
)


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None


# ============================================================
# LOAD EMBEDDING MODEL ONLY ONCE
# ============================================================

@st.cache_resource
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ============================================================
# PROCESS PDF
# ============================================================

def process_pdf(uploaded_file):

    # --------------------------------------------------------
    # SAVE PDF TEMPORARILY
    # --------------------------------------------------------

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp_file:

        tmp_file.write(
            uploaded_file.getvalue()
        )

        tmp_path = tmp_file.name

    try:

        # ----------------------------------------------------
        # 1. LOAD PDF
        # ----------------------------------------------------

        loader = PyPDFLoader(tmp_path)

        documents = loader.load()

        if not documents:
            raise ValueError(
                "The PDF does not contain readable text."
            )


        # ----------------------------------------------------
        # 2. CHECK TEXT
        # ----------------------------------------------------

        total_text = sum(
            len(doc.page_content.strip())
            for doc in documents
        )

        if total_text < 50:
            raise ValueError(
                "Very little readable text was found in this PDF. "
                "This may be a scanned PDF requiring OCR."
            )


        # ----------------------------------------------------
        # 3. SPLIT INTO LARGER CHUNKS
        # ----------------------------------------------------

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2500,
            chunk_overlap=200,
            add_start_index=True
        )

        splits = text_splitter.split_documents(
            documents
        )

        if not splits:
            raise ValueError(
                "Could not create text chunks."
            )


        # ----------------------------------------------------
        # 4. DISPLAY INFORMATION
        # ----------------------------------------------------

        st.info(
            f"📄 Pages: {len(documents)}  |  "
            f"🧩 Chunks: {len(splits)}"
        )


        # ----------------------------------------------------
        # 5. LOAD LOCAL EMBEDDINGS
        # ----------------------------------------------------

        with st.spinner(
            "Creating local embeddings..."
        ):

            embeddings = get_embeddings()


        # ----------------------------------------------------
        # 6. CREATE CHROMA DATABASE
        # ----------------------------------------------------

        with st.spinner(
            "Building vector database..."
        ):

            vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=embeddings,
                collection_name="pdf_rag_collection"
            )


        return vectorstore, len(documents), len(splits)


    finally:

        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload PDF Document",
    type=["pdf"]
)


# ============================================================
# PROCESS BUTTON
# ============================================================

if uploaded_file:

    if st.sidebar.button(
        "📥 Process Document"
    ):

        with st.spinner(
            "Processing PDF..."
        ):

            try:

                vectorstore, page_count, chunk_count = (
                    process_pdf(uploaded_file)
                )

                st.session_state.vectorstore = (
                    vectorstore
                )

                st.sidebar.success(
                    "✅ PDF processed successfully!"
                )

                st.sidebar.write(
                    f"Pages: {page_count}"
                )

                st.sidebar.write(
                    f"Chunks: {chunk_count}"
                )

            except Exception as e:

                st.sidebar.error(
                    f"❌ Error:\n\n{str(e)}"
                )


# ============================================================
# MAIN PAGE
# ============================================================

st.title(
    "📚 PDF RAG Knowledge Base"
)

st.caption(
    "Ask questions about your PDF using "
    "RAG + ChromaDB + Gemini"
)


# ============================================================
# CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# ============================================================
# CHAT INPUT
# ============================================================

user_question = st.chat_input(
    "Ask a question about your document..."
)


if user_question:

    if st.session_state.vectorstore is None:

        st.warning(
            "⚠️ Please upload and process a PDF first."
        )

    else:

        # ----------------------------------------------------
        # SAVE USER MESSAGE
        # ----------------------------------------------------

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_question
            }
        )

        with st.chat_message("user"):

            st.markdown(
                user_question
            )


        # ----------------------------------------------------
        # GENERATE ANSWER
        # ----------------------------------------------------

        with st.chat_message("assistant"):

            with st.spinner(
                "🔍 Searching document..."
            ):

                try:

                    # ----------------------------------------
                    # RETRIEVER
                    # ----------------------------------------

                    retriever = (
                        st.session_state
                        .vectorstore
                        .as_retriever(
                            search_type="similarity",
                            search_kwargs={
                                "k": 3
                            }
                        )
                    )


                    # ----------------------------------------
                    # GEMINI
                    # ----------------------------------------

                    llm = ChatGoogleGenerativeAI(
                        model="gemini-3.6-flash",
                        temperature=0.2,
                        google_api_key=GOOGLE_API_KEY
                    )


                    # ----------------------------------------
                    # PROMPT
                    # ----------------------------------------

                    system_prompt = """
You are a factual document question-answering assistant.

Answer the question using ONLY the provided document context.

If the answer is not present in the context, say:

"I cannot find the answer in the uploaded document."

Do not invent information.

Keep the answer clear and concise.

Context:

{context}
"""


                    prompt_template = (
                        ChatPromptTemplate.from_messages(
                            [
                                (
                                    "system",
                                    system_prompt
                                ),
                                (
                                    "human",
                                    "{input}"
                                )
                            ]
                        )
                    )


                    # ----------------------------------------
                    # CREATE QA CHAIN
                    # ----------------------------------------

                    question_answer_chain = (
                        create_stuff_documents_chain(
                            llm,
                            prompt_template
                        )
                    )


                    # ----------------------------------------
                    # CREATE RAG CHAIN
                    # ----------------------------------------

                    rag_chain = (
                        create_retrieval_chain(
                            retriever,
                            question_answer_chain
                        )
                    )


                    # ----------------------------------------
                    # RUN
                    # ----------------------------------------

                    response = rag_chain.invoke(
                        {
                            "input": user_question
                        }
                    )


                    # ----------------------------------------
                    # ANSWER
                    # ----------------------------------------

                    answer = response.get(
                        "answer",
                        "I could not generate an answer."
                    )


                    st.markdown(
                        answer
                    )


                    # ----------------------------------------
                    # SOURCES
                    # ----------------------------------------

                    sources = response.get(
                        "context",
                        []
                    )


                    if sources:

                        with st.expander(
                            "📖 View Sources"
                        ):

                            for i, document in enumerate(
                                sources
                            ):

                                page = document.metadata.get(
                                    "page"
                                )

                                if isinstance(
                                    page,
                                    int
                                ):

                                    page_number = page + 1

                                else:

                                    page_number = "Unknown"


                                st.write(
                                    f"**Source {i + 1} "
                                    f"— Page {page_number}**"
                                )

                                st.caption(
                                    document.page_content
                                )


                    # ----------------------------------------
                    # SAVE ANSWER
                    # ----------------------------------------

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )


                except Exception as e:

                    st.error(
                        f"❌ Error while answering:\n\n{str(e)}"
                    )