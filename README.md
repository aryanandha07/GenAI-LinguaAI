# GenAI-LinguaAI · PDF RAG Knowledge Base

An interactive Streamlit Retrieval-Augmented Generation (RAG) web app that lets users upload any text-based PDF and ask grounded questions with page-level source citations.

## Architecture

- **Frontend:** Streamlit (`app.py`)
- **PDF Parsing & Chunking:** `PyPDFLoader` + `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=120`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` (CPU)
- **Vector Store:** ChromaDB (isolated collection per uploaded document)
- **Retrieval & LLM:** MMR retrieval (`k=5`, `fetch_k=15`, `lambda_mult=0.6`) + LangChain LCEL + Google Gemini (`gemini-3.6-flash`)

## Run Locally

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # Add your real GOOGLE_API_KEY
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (ensure `.env` and `.streamlit/secrets.toml` are not committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**, select `app.py`.
3. In **App Settings → Secrets**, add:
   ```toml
   GOOGLE_API_KEY = "your_real_google_api_key"
   ```
