from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage, Settings
from llama_index.core.readers import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding

from app.core.config import settings

import re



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

def _extract_inn_table_rows(text: str) -> dict[str, str]:
    """
    Parse simple numbered INN lines like:
    '1. Acetaminophen Analgesic/antipyretic'
    Returns { 'acetaminophen': 'Analgesic/antipyretic', ... }
    """
    rows: dict[str, str] = {}

    # Normalize spaces
    t = " ".join(text.split())

    # Capture patterns like: "1. Acetaminophen Analgesic/antipyretic"
    # This is a simple parser for your small reference PDF.
    pattern = re.compile(r"\b\d+\.\s+([A-Za-z0-9\-]+)\s+([^0-9]+?)(?=\s+\d+\.\s+|$)")
    for m in pattern.finditer(t):
        drug = m.group(1).strip().lower()
        use = m.group(2).strip()
        rows[drug] = use

    return rows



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
    question = (question or "").strip()
    if not question:
        return INNQueryResult(
            answer="I couldn’t find that in the provided sources.",
            citations=[],
        )

    index = _load_inn_index()
    retriever = index.as_retriever(similarity_top_k=settings.rag_top_k)
    nodes = retriever.retrieve(question)

    # --- Keyword gate: extract "important words" from question ---
    # Keep only words >= 4 chars (filters out "what", "is", etc.)
    q_words = re.findall(r"[A-Za-z0-9]+", question.lower())
    q_keywords = {w for w in q_words if len(w) >= 4}

    kept = []
    for n in nodes:
        score = getattr(n, "score", None)
        text = n.node.get_content().lower()

        # Score gate (but allow exact keyword match to override)
        if score is not None and score < settings.rag_min_score:
            # If ANY keyword appears exactly in the chunk text, keep it anyway
            if q_keywords and not any(k in text for k in q_keywords):
                continue

        # Keyword gate (if we have keywords)
        if q_keywords:
            if not any(k in text for k in q_keywords):
                continue

        kept.append(n)

    if not kept:
        return INNQueryResult(
            answer="I couldn’t find that in the provided sources.",
            citations=[],
        )

    # Build citations/context first
    citations: List[Citation] = []
    all_text_parts: List[str] = []

    for n in kept:
        text = n.node.get_content().strip()
        chunk_id = n.node.node_id
        meta = n.node.metadata or {}
        page = meta.get("page_label") or meta.get("page")
        score = getattr(n, "score", None)

        snippet = text[:300].replace("\n", " ").strip()

        citations.append(
            Citation(
                chunk_id=chunk_id,
                page=str(page) if page is not None else None,
                score=float(score) if score is not None else None,
                snippet=snippet,
            )
        )

        all_text_parts.append(text)

    evidence_text = "\n".join(all_text_parts)
    table = _extract_inn_table_rows(evidence_text)

    q = question.lower()

    # Deterministic rules:
    # 1) "used for" questions
    m_used = re.search(r"\bwhat is\s+([a-z0-9\-]+)\s+used for\b", q)
    if m_used:
        drug = m_used.group(1).strip().lower()
        if drug in table:
            return INNQueryResult(
                answer=f"{drug.title()} is used as: {table[drug]}",
                citations=citations,
            )
        return INNQueryResult(
            answer="I couldn’t find that in the provided sources.",
            citations=[],
        )

    # 2) "generic name of X" questions
    m_gen = re.search(r"\bgeneric(?:/scientific)? name of\s+([a-z0-9\-]+)\b", q)
    if m_gen:
        term = m_gen.group(1).strip().lower()

        # If the term itself is already an INN in our table
        if term in table:
            return INNQueryResult(
                answer=f"{term.title()} is already the generic/scientific (INN) name.",
                citations=citations,
            )

        # If term isn't in the INN evidence, we cannot map brand->generic (unless your PDF contains brand mapping)
        return INNQueryResult(
            answer="I couldn’t find that in the provided sources.",
            citations=[],
        )

    # Fallback: return evidence context for LLM-based answering later
    # For now, if we can't parse deterministically, we still return evidence context.
    context_lines = [f"[{c.chunk_id}] {c.snippet}" for c in citations]
    context = "\n".join(context_lines)

    return INNQueryResult(
        answer=context,
        citations=citations,
    )

