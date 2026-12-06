"""
rag_chain.py
------------
Stage 5, 6, 7 of the pipeline: Ask Question -> Retrieve -> LLM Answer.

This is the "brain" that ties retrieval and generation together. Built with
LangChain's LCEL (pipe `|` syntax) which is the current standard way to
compose chains -- the older `RetrievalQA.from_chain_type(...)` class is
legacy/deprecated. Knowing LCEL over the old chain classes is itself a good
interview signal.
"""

from typing import List, Tuple
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

import config


# ---------------------------------------------------------------------------
# PROMPT TEMPLATE
# ---------------------------------------------------------------------------
# WHY THIS EXACT PROMPT MATTERS (classic interview question: "how do you
# prevent hallucination in RAG?"):
# The instruction to answer ONLY from context, and to explicitly say when
# the answer isn't found, is the single most important anti-hallucination
# lever you have at the prompt level. Without it, the LLM will happily use
# its own pretrained knowledge to fill gaps, which defeats the purpose of
# grounding answers in YOUR documents.
RAG_PROMPT_TEMPLATE = """You are a knowledgeable assistant answering questions using ONLY the context provided below, which comes from internal company documents.

Rules:
- Answer strictly using the given context. Do not use outside knowledge.
- If the answer is not contained in the context, say "I couldn't find this in the provided documents" -- do not guess.
- Be concise and directly answer the question first, then add supporting detail if useful.
- If relevant, mention which part of the document the information came from.

Context:
{context}

Question: {question}

Answer:"""


def get_llm(provider: str = None):
    """
    Returns a chat model instance for the configured provider.
    Kept provider-agnostic on purpose: everything downstream (the chain)
    only cares that this object has an LCEL-compatible `.invoke()`, so
    swapping Gemini <-> OpenAI never touches chain logic.
    """
    provider = provider or config.LLM_PROVIDER

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        if not config.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY not set. Add it to your .env file.")
        return ChatGoogleGenerativeAI(
            model=config.GEMINI_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.2,  # low temperature -> more factual/deterministic, less "creative"
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        if not config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not set. Add it to your .env file.")
        return ChatOpenAI(
            model=config.OPENAI_MODEL,
            api_key=config.OPENAI_API_KEY,
            temperature=0.2,
        )

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


def format_docs(docs: List[Document]) -> str:
    """
    Turns the list of retrieved Document chunks into a single string to
    inject into the prompt's {context} slot. Each chunk is labeled with its
    source page so the LLM (and you, debugging) can trace where info came
    from.
    """
    formatted = []
    for i, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "unknown")
        source = doc.metadata.get("source", "unknown")
        formatted.append(f"[Chunk {i} | source: {source}, page: {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def build_rag_chain(retriever, provider: str = None):
    """
    Builds the LCEL chain:
        question --> retriever --> format_docs --\\
                                                    --> prompt --> llm --> string
        question ----------------------------------/  (passed through as-is)

    RunnablePassthrough() lets the raw question flow into the prompt's
    {question} slot in parallel with the retrieved context flowing into
    {context} -- both branches run off the same input.
    """
    llm = get_llm(provider)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def ask_question(question: str, retriever, provider: str = None) -> Tuple[str, List[Document]]:
    """
    Full question-answering call used by the Streamlit app.

    Returns (answer_text, source_documents) so the UI can show BOTH the
    generated answer AND the exact chunks it was grounded in -- this
    transparency (showing sources) is a key differentiator between a real
    RAG system and "just calling ChatGPT".

    We retrieve documents separately (not hidden inside the chain) so we
    have access to them for display, since the LCEL chain above only
    returns the final string.
    """
    source_docs = retriever.invoke(question)
    chain = build_rag_chain(retriever, provider)
    answer = chain.invoke(question)
    return answer, source_docs
