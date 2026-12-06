# RAG Project — AI Company Knowledge Assistant

> Modular Retrieval-Augmented Generation (RAG) pipeline for PDF Q&A with citations using LangChain, ChromaDB, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange)

## Overview

A modular Retrieval-Augmented Generation (RAG) pipeline: upload PDFs, ask questions, and receive answers grounded in those documents with expandable source chunk citations. Each stage of the pipeline is separated into its own module so components can be tested or swapped independently.

## Key Features

- PDF ingestion and text chunking (`ingest.py`)
- Local HuggingFace embeddings (`sentence-transformers`, no API key required for embeddings)
- Persistent vector storage with ChromaDB (`vectorstore.py`)
- Swappable LLM backend (Gemini via `langchain-google-genai` or OpenAI via `langchain-openai`)
- Streamlit chat UI with expandable source chunk citations (`app.py`)

## Tech Stack

- **Framework:** LangChain (`langchain`, `langchain-community`, `langchain-core`)
- **LLMs:** Google Gemini (`langchain-google-genai`), OpenAI (`langchain-openai`)
- **Embeddings:** HuggingFace (`langchain-huggingface`, `sentence-transformers`)
- **Vector Store:** ChromaDB (`langchain-chroma`, `chromadb`)
- **UI & PDF:** Streamlit, `pypdf`, `python-dotenv`

## Architecture / Workflow

```text
PDF Upload → Chunk (ingest.py) → Embed & Store (vectorstore.py / ChromaDB) → Retrieve → LLM Answer (rag_chain.py) → Streamlit UI (app.py)
```

```text
rag_project/
├── config.py          # Tunable constants
├── ingest.py          # PDF loading + chunking
├── vectorstore.py     # Embeddings + ChromaDB store/retrieve
├── rag_chain.py       # Prompt + LLM + LCEL chain
├── app.py             # Streamlit UI
├── requirements.txt
└── .gitignore
```

## Installation & Setup

```bash
python -m venv venv
venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the local HuggingFace embedding model (~90MB) and caches it locally.

## Environment Variables

Create a `.env` file (or paste your key in the Streamlit sidebar):
- `GOOGLE_API_KEY` — Google Gemini API key
- `OPENAI_API_KEY` — OpenAI API key (optional fallback)

## Usage Examples

1. Launch `streamlit run app.py`.
2. Upload one or more PDFs and click **Process Documents**.
3. Ask questions in the chat box and expand **View source chunks** under any answer to inspect the retrieved context.

## Roadmap

- [ ] Unit tests for chunking and retrieval stages

## License & Contributing

Contributions and issues are welcome via pull requests.
