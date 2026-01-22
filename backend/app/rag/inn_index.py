from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage, Settings
from llama_index.core.readers import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding

from app.core.config import settings


@dataclass
class Citation:
    chunk_id: str
    page: Optional[str]
    score: Optional[float]
    snippet: str


@dataclass
class INNQueryResult:
    answer: str
    citations: List[Citation]


def _configure_llamaindex_embeddings() -> None:
    """
    Configure LlamaIndex to use Ollama embeddings (local).
    This is required for indexing + retrieval without OpenAI.
    """
    Settings.embed_model = OllamaEmbedding(
        model_name=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
        request_timeout=120.0,
    )


def _get_pdf_abspath() -> str:
    # Our settings paths are relative to backend/
    return os.path.abspath(settings.inn_pdf_path)


def build_inn_index(force_rebuild: bool = False) -> str:
    """
    Build (or rebuild) the INN index from the INN PDF and persist it locally.
    Returns a status message.
    """
    _configure_llamaindex_embeddings()

    pdf_path = _get_pdf_abspath()
    if not os.path.exists(pdf_path):
        return f"INN PDF not found at: {pdf_path}"

    persist_dir = os.path.abspath(settings.inn_index_dir)

    # If index exists and no rebuild requested, do nothing
    if (not force_rebuild) and os.path.isdir(persist_dir) and os.listdir(persist_dir):
        return f"INN index already exists at: {persist_dir}"

    # Load the PDF (text PDFs)
    docs = SimpleDirectoryReader(input_files=[pdf_path]).load_data()

    # Chunking: SentenceSplitter keeps chunks readable
    splitter = SentenceSplitter(
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
    )
    nodes = splitter.get_nodes_from_documents(docs)

    index = VectorStoreIndex(nodes)

    os.makedirs(persist_dir, exist_ok=True)
    index.storage_context.persist(persist_dir=persist_dir)

    return f"Built INN index with {len(nodes)} chunks. Persisted to: {persist_dir}"


def _load_inn_index() -> VectorStoreIndex:
    _configure_llamaindex_embeddings()

    persist_dir = os.path.abspath(settings.inn_index_dir)
    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    return load_index_from_storage(storage_context)


def query_inn(question: str) -> INNQueryResult:
    """
    Retrieve relevant INN chunks and return:
    - answer prompt-ready (LLM will be called in API layer)
    - citations list with chunk_id/page/snippet
    """
    question = (question or "").strip()
    if not question:
        return INNQueryResult(
            answer="I couldn’t find that in the provided sources.",
            citations=[],
        )

    index = _load_inn_index()

    retriever = index.as_retriever(similarity_top_k=settings.rag_top_k)
    nodes = retriever.retrieve(question)

    # Filter by score if available
    kept = []
    for n in nodes:
        score = getattr(n, "score", None)
        if score is None or score >= settings.rag_min_score:
            kept.append(n)

    if not kept:
        return INNQueryResult(
            answer="I couldn’t find that in the provided sources.",
            citations=[],
        )

    citations: List[Citation] = []
    context_lines: List[str] = []

    for n in kept:
        text = n.node.get_content().strip()
        chunk_id = n.node.node_id
        meta = n.node.metadata or {}
        page = meta.get("page_label") or meta.get("page")  # reader-dependent
        score = getattr(n, "score", None)

        # Keep snippets short
        snippet = text[:300].replace("\n", " ").strip()

        citations.append(
            Citation(
                chunk_id=chunk_id,
                page=str(page) if page is not None else None,
                score=float(score) if score is not None else None,
                snippet=snippet,
            )
        )

        # Add to context with an inline citation id
        context_lines.append(f"[{chunk_id}] {text}")

    # This is the context we will send to the LLM (evidence-only)
    context = "\n\n".join(context_lines)

    return INNQueryResult(
        answer=context,
        citations=citations,
    )
