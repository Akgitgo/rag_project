# AI Company Knowledge Assistant — RAG System

A full Retrieval-Augmented Generation (RAG) pipeline: upload PDFs, ask questions,
get answers grounded in those documents with citations.

```
PDF Upload → Chunk → Embed → Store (ChromaDB) → Ask Question → Retrieve → LLM Answer
```

## 1. Project structure

```
rag_project/
├── config.py         # every tunable constant, in one place
├── ingest.py          # Stage 1-2: PDF loading + chunking
├── vectorstore.py      # Stage 3-4: embeddings + ChromaDB store/retrieve
├── rag_chain.py         # Stage 5-7: prompt + LLM + LCEL chain
├── app.py                # Streamlit UI wiring it all together
├── requirements.txt
├── .env.example
└── chroma_db/             # created automatically — this IS your database
```

Each file maps to one stage of the pipeline. This separation is intentional
and worth explaining in an interview: it means each stage is independently
testable (you can unit-test chunking without ever calling an LLM), and any
piece is swappable without touching the others (swap Chroma for Pinecone?
only `vectorstore.py` changes. Swap Gemini for OpenAI? only `rag_chain.py`
config changes).

## 2. Setup (run this on YOUR machine, not in a sandbox)

```bash
cd rag_project
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and paste your real GOOGLE_API_KEY
# get a free one at https://aistudio.google.com/app/apikey

streamlit run app.py
```

First run will download the embedding model (~90MB) from HuggingFace —
that needs internet once, then it's cached locally.

## 3. How to use it

1. Open the app, paste your API key in the sidebar (or rely on `.env`).
2. Upload one or more PDFs.
3. Click **Process Documents** — watch the progress bar go through
   chunking → embedding → storing.
4. Ask a question in the chat box.
5. Expand "View source chunks" under any answer to see exactly which parts
   of your PDF the LLM used — this is what makes it RAG and not just a
   wrapper around ChatGPT.

Once you've processed a PDF, it stays saved in `chroma_db/` on disk. Next
time you open the app you can click **Load previously saved knowledge base**
instead of re-uploading and re-embedding.

## 4. The pipeline, stage by stage

| Stage | File | What happens |
|---|---|---|
| PDF Upload | `app.py` | Streamlit `file_uploader` gets file bytes into memory |
| Chunk | `ingest.py` | `PyPDFLoader` extracts text per page → `RecursiveCharacterTextSplitter` breaks it into ~1000-char overlapping pieces |
| Embedding | `vectorstore.py` | Each chunk's text → 384-dim vector via `all-MiniLM-L6-v2` (HuggingFace, runs locally) |
| Store | `vectorstore.py` | `(vector, text, metadata)` triples written to ChromaDB, persisted to `./chroma_db` |
| Ask Question | `app.py` | User types a question in chat |
| Retrieve | `vectorstore.py` + `rag_chain.py` | Question is embedded the same way → cosine similarity search finds the top-k (4) closest chunks |
| LLM Answer | `rag_chain.py` | Retrieved chunks + question are inserted into a prompt template → sent to Gemini/OpenAI → answer streamed back |

## 5. Interview Q&A — the questions you WILL get

**Q: What is RAG and why not just fine-tune the LLM on your documents?**
RAG retrieves relevant context at query time and feeds it into the prompt,
rather than baking knowledge into model weights. Fine-tuning is expensive,
needs retraining every time documents change, and doesn't reliably teach a
model new *facts* (it mostly teaches style/format). RAG updates instantly —
just re-embed the new document — and gives you traceable sources, which
fine-tuning can't.

**Q: Walk me through what happens when I ask a question.**
1. The question string is embedded with the *same* embedding model used
   for the documents.
2. ChromaDB does a cosine-similarity search between the question vector
   and all stored chunk vectors, returning the top-k=4 nearest.
3. Those chunk texts are formatted and inserted into a prompt template
   under `{context}`, with the raw question under `{question}`.
4. That filled prompt is sent to the LLM, which is instructed to answer
   *only* from the given context.
5. The answer + the source chunks are both returned to the UI.

**Q: Why must the same embedding model be used for documents and queries?**
Because "similarity" is only meaningful if both vectors were produced by
the same function that learned the same notion of semantic distance. Mixing
embedding models means the vectors live in unrelated coordinate systems and
similarity scores are meaningless.

**Q: How do you stop the LLM from hallucinating?**
Two layers: (1) the prompt explicitly instructs "answer only from context,
say so if it's not there" — this is the main lever; (2) low `temperature`
(0.2) makes the model less likely to improvise. It's not a hard guarantee
(no prompt fully eliminates hallucination) but it's the standard mitigation.

**Q: Why chunk at all — why not embed the whole document as one vector?**
An embedding is a fixed-size vector regardless of input length. Cram in a
20-page document and you get one vector that's a "blurry average" of every
topic in it — the query "what's the leave policy" and "what's the expense
policy" would retrieve the exact same generic vector. Chunking keeps each
vector semantically focused on one topic, so retrieval is precise.

**Q: Why overlap chunks?**
If a fact is described in a sentence sitting right at a chunk boundary,
splitting it with zero overlap could cut off the sentence's second half
into the *next* chunk — that idea now exists nowhere as a complete unit.
Overlap (150 chars here) guarantees boundary content survives whole in at
least one chunk.

**Q: What's the difference between similarity search and MMR retrieval?**
Similarity search returns the k closest vectors, full stop — it can return
4 near-duplicate chunks if your doc repeats itself. MMR (Maximal Marginal
Relevance) re-ranks candidates to balance relevance against diversity from
already-selected chunks, giving broader topic coverage for a given k.

**Q: How would you evaluate whether this RAG system is "good"?**
Two axes: retrieval quality (are the right chunks being pulled — measured
with recall@k against a labeled question/answer set) and generation quality
(is the final answer faithful to the retrieved context and actually
correct — often scored with an LLM-as-judge or frameworks like RAGAS,
checking faithfulness, answer relevance, and context precision).

**Q: What breaks this system, and how would you fix it in production?**
- Scanned/image-only PDFs → `PyPDFLoader` gets empty text. Fix: add an OCR
  fallback (e.g. `pytesseract`) when extracted text is near-empty.
- Very large document sets → local Chroma / single-process embedding
  becomes slow. Fix: move to a managed vector DB (Pinecone/Weaviate/Qdrant
  cloud) and batch/async the embedding step.
- Ambiguous or multi-part questions → single-shot retrieval may miss part
  of the answer. Fix: query rewriting/decomposition before retrieval, or
  a multi-hop retrieval strategy.
- No conversation memory → each question is independent right now, so
  follow-ups like "what about the second point" have no prior context.
  Fix: pass chat history into the retriever/prompt (conversational RAG).

**Q: Why ChromaDB over Pinecone here?**
Chroma is embedded/local — it's literally a folder on disk, so there's zero
account setup, zero network dependency, and zero cost, which is ideal for
development and small-to-medium projects. Pinecone is a managed cloud
service, better when you need to scale to millions of vectors, want
built-in high availability, or need multiple app instances sharing one
index — but that's infrastructure overhead you don't need yet.

**Q: What's inside `metadata` and why does it matter?**
Each chunk carries `{source: filename, page: page_number}` alongside its
text. This is what lets the UI show "this answer came from policy.pdf,
page 3" — without metadata, retrieval would return anonymous blobs of text
with no traceability, which matters a lot for a "company knowledge" tool
where people need to verify answers against the actual source document.

## 6. Extending it further (good talking points for "what would you add next")

- **Conversational memory**: pass `chat_history` into the chain so follow-up
  questions work.
- **Re-ranking**: add a cross-encoder re-ranker after initial retrieval to
  improve precision on the top chunks before they hit the LLM.
- **Streaming responses**: use `.stream()` instead of `.invoke()` in
  `rag_chain.py` so answers appear token-by-token in the UI.
- **Multi-format ingestion**: extend `ingest.py` to also handle `.docx`,
  `.txt`, `.csv` with LangChain's other document loaders.
- **Hybrid search**: combine dense vector search with keyword/BM25 search
  for queries where exact terms (product codes, names) matter more than
  semantic similarity.
