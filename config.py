"""
config.py
---------
Single source of truth for every tunable knob in the system.

WHY a separate config file (interview point):
Hardcoding chunk sizes / model names inside logic files makes experimentation
painful — you'd have to hunt through 4 files to change one number. Centralizing
config is standard practice in production RAG systems because chunk_size,
overlap, k (retrieval count), and model choice are exactly the parameters
you'll be tuning constantly while improving answer quality.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # reads .env file into environment variables

# ---------------------------------------------------------------------------
# CHUNKING
# ---------------------------------------------------------------------------
# CHUNK_SIZE: how many characters go into one chunk before it's embedded.
#   - Too small (e.g. 200) -> chunks lack context, LLM gets fragmented info.
#   - Too large (e.g. 4000) -> embedding becomes a "blurry average" of many
#     ideas, so semantic search gets less precise, and you also waste LLM
#     context window space on irrelevant text within the chunk.
#   - 1000 chars (~150-200 tokens) is a well-tested middle ground for
#     paragraph-level retrieval.
CHUNK_SIZE = 1000

# CHUNK_OVERLAP: characters shared between consecutive chunks.
#   Why overlap at all: if a sentence important to the answer sits exactly at
#   a chunk boundary, splitting it in half destroys its meaning. Overlap
#   ensures boundary sentences appear whole in at least one chunk.
CHUNK_OVERLAP = 150

# ---------------------------------------------------------------------------
# EMBEDDINGS
# ---------------------------------------------------------------------------
# Free, runs on your own machine (CPU is fine), no API key, no per-call cost.
# 384-dimensional vectors, good balance of speed vs quality for a project
# like this. This is the most commonly cited "default" sentence embedding
# model in RAG tutorials/interviews for a reason.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# VECTOR STORE
# ---------------------------------------------------------------------------
# ChromaDB persists to a local folder — this IS "the database". No signup,
# no external service, no API key. It writes SQLite + parquet files here.
PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "company_knowledge_base"

# ---------------------------------------------------------------------------
# RETRIEVAL
# ---------------------------------------------------------------------------
# k = how many chunks to pull back per question. Too low -> LLM might miss
# the answer if it's split across chunks. Too high -> irrelevant chunks
# dilute the prompt and can confuse the LLM ("lost in the middle" problem).
RETRIEVAL_K = 4

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
# "gemini" or "openai" -- swappable without touching any other file.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

GEMINI_MODEL = "gemini-3.1-flash-lite"
OPENAI_MODEL = "gpt-4o-mini"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
