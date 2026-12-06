"""
vectorstore.py
--------------
Stage 3 & 4 of the RAG pipeline: Embedding -> Store.

Also provides the retrieval side (turning a question into similarity search
results), since the retriever object comes FROM the vector store instance.
"""

from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

import config


def get_embedding_function() -> HuggingFaceEmbeddings:
    """
    Returns the embedding model wrapper.

    WHAT AN EMBEDDING ACTUALLY IS (say this in an interview):
    A function that maps a piece of text to a fixed-length vector of floats
    (here, 384 numbers) such that texts with SIMILAR MEANING end up CLOSE
    TOGETHER in that vector space (measured by cosine similarity). This is
    what makes "semantic search" possible -- it's not keyword matching, it's
    matching on meaning. E.g. "How do I reset my password" and "steps to
    change login credentials" will have close vectors even though they share
    almost no words.
    """
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)


def build_vectorstore(chunks: List[Document]) -> Chroma:
    """
    Embeds every chunk and stores the (vector, text, metadata) triples in
    ChromaDB, persisted to disk at config.PERSIST_DIR.

    WHY THIS IS "THE DATABASE": Chroma writes its index to a local folder
    (SQLite + parquet under the hood). There's no external server to sign up
    for -- running this function IS provisioning the database. On repeated
    app runs, if config.PERSIST_DIR already has data, you can just RELOAD it
    (see load_vectorstore) instead of re-embedding everything from scratch,
    which saves time and (if using a paid embedding API) money.
    """
    embedding_function = get_embedding_function()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_function,
        collection_name=config.COLLECTION_NAME,
        persist_directory=config.PERSIST_DIR,
    )
    return vectorstore


def load_vectorstore() -> Chroma:
    """
    Reconnects to an already-populated Chroma store on disk, without
    re-embedding anything. Used when the app restarts and documents were
    already ingested in a previous session.
    """
    embedding_function = get_embedding_function()
    vectorstore = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embedding_function,
        persist_directory=config.PERSIST_DIR,
    )
    return vectorstore


def get_retriever(vectorstore: Chroma):
    """
    Converts the vector store into a LangChain Retriever object.

    search_type options worth knowing for an interview:
      - "similarity" (default): pure top-k nearest neighbors by cosine
        distance. Simple, fast, can return near-duplicate chunks.
      - "mmr" (Maximal Marginal Relevance): balances relevance AND
        diversity, penalizing chunks too similar to ones already picked.
        Useful when your PDF has repetitive sections and you want broader
        coverage instead of 4 near-identical chunks.
    We use plain similarity here for simplicity/predictability.
    """
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.RETRIEVAL_K},
    )
