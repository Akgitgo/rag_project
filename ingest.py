"""
ingest.py
---------
Stage 1 & 2 of the RAG pipeline: PDF Upload -> Chunk.

This module is deliberately kept separate from embedding/storage logic
(vectorstore.py) and from the LLM logic (rag_chain.py). This separation
matters for an interview: it shows you understand RAG as a PIPELINE of
independent, testable stages, not one big blob of code.
"""

from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

import config


def load_pdf(file_path: str) -> List[Document]:
    """
    Loads a PDF and returns one LangChain Document per page.

    Each Document has:
      - page_content: the raw extracted text of that page
      - metadata: dict with at least {"source": file_path, "page": page_num}

    WHY PyPDFLoader: it's the simplest reliable PDF text extractor in
    LangChain. It won't OCR scanned/image-only PDFs (that needs a separate
    OCR step like pytesseract) but handles normal text-based PDFs well.
    """
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    return pages


def split_into_chunks(documents: List[Document]) -> List[Document]:
    """
    Splits page-level Documents into smaller, overlapping chunks.

    WHY RecursiveCharacterTextSplitter specifically (common interview
    question: "why not just split every N characters?"):
    It tries to split on natural boundaries FIRST, in this priority order:
        ["\\n\\n", "\\n", " ", ""]
    i.e. it prefers to break at paragraph breaks, then line breaks, then
    spaces, and only cuts mid-word as an absolute last resort. This keeps
    chunks semantically coherent instead of slicing a sentence in half at
    an arbitrary character count.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    return chunks


def process_pdf(file_path: str) -> List[Document]:
    """Convenience wrapper: PDF path in -> list of chunk Documents out."""
    pages = load_pdf(file_path)
    chunks = split_into_chunks(pages)
    return chunks


if __name__ == "__main__":
    # Quick manual test: `python ingest.py path/to/file.pdf`
    import sys
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_pdf>")
    else:
        result_chunks = process_pdf(sys.argv[1])
        print(f"Loaded and split into {len(result_chunks)} chunks.\n")
        print("--- First chunk preview ---")
        print(result_chunks[0].page_content[:300])
        print("\nMetadata:", result_chunks[0].metadata)
