"""
Vector-backed KB retriever — ChromaDB + sentence-transformers embeddings.

HW4 Part A extension. Replaces the keyword-overlap baseline while keeping
the exact return contract expected by retrieve_node:

    list[{"id": str, "text": str, "score": float}]

Design choices (see the report):
  - Chunk-level index for finer-grained retrieval, but results are COLLAPSED
    to document (filename) level before return so, citations remain stable.
  - Embedding model: all-MiniLM-L6-v2 (384-dim, fast, CPU-friendly).
  - Persistent store on disk so repeated runs don't re-embed.
  - Cosine similarity converted to a [0,1] score; higher is better.
  - Graceful fallback: if Chroma isn't installed or the index doesn't exist,
    callers can catch and fall back to the keyword retriever.

The ingestion script (scripts/ingest.py) populates this index.
"""
# noinspection PyBroadException
# (Broad Exception catches below are intentional defensive boundaries:
# Chroma's count() can raise error unpredictably on corrupt stores, and
# index_status() must always return a result for the CLI status command.)
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from app.config import CHROMA_DB_DIR, EMBEDDING_MODEL, KB_DIR, MAX_RETRIEVED_DOCS

logger = logging.getLogger(__name__)

# Lazy imports — chromadb + sentence-transformers are heavy; only import on use
_COLLECTION_NAME = "hw4_kb"


class ChromaUnavailableError(RuntimeError):
    """Raised when Chroma is not installed or the persistent index is missing."""


# ---------------------------------------------------------------------------
# Chunking (markdown-aware, section-level)
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)


def chunk_markdown(text: str, doc_id: str, max_chars: int = 900, overlap: int = 120) -> list[dict]:
    """
    Split a Markdown doc into chunks aligned to section headings.

    Strategy:
      1. Split on top-level headings (## or deeper), keeping the heading with the body.
      2. Any section longer than max_chars is further split at paragraph boundaries
         with a small overlap so context isn't broken mid-idea.

    Returns the list of {"chunk_id", "doc_id", "text"} dicts.
    """
    # Split on lines that start a heading but keep the heading attached to its section
    lines = text.splitlines()
    sections: list[str] = []
    current: list[str] = []
    for line in lines:
        if _HEADING_RE.match(line) and current:
            sections.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())

    chunks: list[dict] = []
    for i, section in enumerate(sections):
        if not section:
            continue
        if len(section) <= max_chars:
            chunks.append({
                "chunk_id": f"{doc_id}::sec{i}",
                "doc_id": doc_id,
                "text": section,
            })
        else:
            # Further split long sections on blank lines, with overlap
            parts = re.split(r"\n\s*\n", section)
            buf = ""
            sub_i = 0
            for part in parts:
                if len(buf) + len(part) + 2 > max_chars and buf:
                    chunks.append({
                        "chunk_id": f"{doc_id}::sec{i}.{sub_i}",
                        "doc_id": doc_id,
                        "text": buf.strip(),
                    })
                    sub_i += 1
                    # Carry tail of previous chunk as overlap
                    buf = buf[-overlap:] + "\n\n" + part if overlap else part
                else:
                    buf = (buf + "\n\n" + part) if buf else part
            if buf.strip():
                chunks.append({
                    "chunk_id": f"{doc_id}::sec{i}.{sub_i}",
                    "doc_id": doc_id,
                    "text": buf.strip(),
                })

    return chunks


# ---------------------------------------------------------------------------
# Chroma client + collection accessors
# ---------------------------------------------------------------------------

def _get_client(persist_dir: Path):
    """Return a persistent Chroma client; raise ChromaUnavailableError if missing."""
    try:
        import chromadb
    except ImportError as e:
        raise ChromaUnavailableError(
            "chromadb is not installed. Run: pip install chromadb sentence-transformers"
        ) from e
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


from functools import lru_cache


@lru_cache(maxsize=1)
def _get_embedding_fn():
    """Return a Chroma-compatible embedding function using sentence-transformers.

    Cached via lru_cache, so the SentenceTransformer model is constructed once
    per process — this avoids repeated HuggingFace metadata checks (and a
    ~1–2s per-call overhead) when retrieve() is invoked many times.
    """
    try:
        from chromadb.utils.embedding_functions import (
            SentenceTransformerEmbeddingFunction,
        )
    except ImportError as e:
        raise ChromaUnavailableError(
            "sentence-transformers is not installed. Run: pip install sentence-transformers"
        ) from e
    return SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)


def _get_collection(persist_dir: Path, create_if_missing: bool = False):
    """Return the KB collection; raise if missing and create_if_missing is False."""
    client = _get_client(persist_dir)
    embed_fn = _get_embedding_fn()

    existing = [c.name for c in client.list_collections()]
    if _COLLECTION_NAME in existing:
        return client.get_collection(name=_COLLECTION_NAME, embedding_function=embed_fn)

    if not create_if_missing:
        raise ChromaUnavailableError(
            f"Chroma collection '{_COLLECTION_NAME}' not found in {persist_dir}. "
            f"Run: python scripts/ingest.py"
        )

    return client.create_collection(
        name=_COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_index(
    kb_dir: Optional[Path] = None,
    persist_dir: Optional[Path] = None,
    reset: bool = True,
) -> dict:
    """
    (Re)build the Chroma index from KB Markdown files.

    Args:
        kb_dir: Source directory of .md files. Defaults to app.config.KB_DIR.
        persist_dir: Where Chroma stores its SQLite + HNSW files.
                     Defaults to app.config.CHROMA_DB_DIR.
        reset: If True, drop any existing collection before re-indexing.

    Returns:
        {"n_docs": int, "n_chunks": int, "embedding_model": str, "persist_dir": str}
    """
    kb_dir = kb_dir or KB_DIR
    persist_dir = persist_dir or CHROMA_DB_DIR

    if not kb_dir.exists():
        raise FileNotFoundError(f"KB directory not found: {kb_dir}")

    client = _get_client(persist_dir)
    embed_fn = _get_embedding_fn()

    # Reset collection if requested
    existing = [c.name for c in client.list_collections()]
    if _COLLECTION_NAME in existing and reset:
        client.delete_collection(name=_COLLECTION_NAME)
        existing = [c.name for c in client.list_collections()]

    if _COLLECTION_NAME in existing:
        collection = client.get_collection(name=_COLLECTION_NAME, embedding_function=embed_fn)
    else:
        collection = client.create_collection(
            name=_COLLECTION_NAME,
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    # Load + chunk all docs
    all_chunks: list[dict] = []
    md_files = sorted(kb_dir.glob("*.md"))
    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(text, doc_id=md_file.name))

    if not all_chunks:
        return {
            "n_docs": len(md_files),
            "n_chunks": 0,
            "embedding_model": EMBEDDING_MODEL,
            "persist_dir": str(persist_dir),
        }

    collection.add(
        ids=[c["chunk_id"] for c in all_chunks],
        documents=[c["text"] for c in all_chunks],
        metadatas=[{"doc_id": c["doc_id"]} for c in all_chunks],
    )

    return {
        "n_docs": len(md_files),
        "n_chunks": len(all_chunks),
        "embedding_model": EMBEDDING_MODEL,
        "persist_dir": str(persist_dir),
    }


def retrieve(
    query: str,
    kb_dir: Optional[Path] = None,
    top_k: Optional[int] = None,
    persist_dir: Optional[Path] = None,
    chunk_top_k: int = 10,
) -> list[dict]:
    """
    Retrieve the top-k KB documents most relevant to `query` via Chroma.

    This queries the chunk-level index, then COLLAPSES results to document
    (filename) level by keeping the best-scoring chunk per doc_id. This
    preserves the "citations = KB filenames" contract while benefiting from
    finer-grained retrieval internally.

    Args:
        query: User question.
        kb_dir: KB directory to load full document text from when
                expanding results. Defaults to app.config.KB_DIR.
                Matches the signature of local_retriever.retrieve so
                the two backends are drop-in swappable.
        top_k:         Max documents to return. Defaults to MAX_RETRIEVED_DOCS.
        persist_dir:   Chroma storage location.
        chunk_top_k:   How many raw chunks to pull before collapsing to docs.

    Returns:
        list[{"id": filename, "text": full_document_text, "score": float}],
        sorted descending by score. Chunks drive the ranking (best chunk's
        score stands in for the doc); the returned text is the FULL
        document body, so downstream grounding has the whole context.
        Empty list if the index is empty.

    Raises:
        ChromaUnavailableError if Chroma isn't installed or the index is missing.
    """
    top_k = top_k if top_k is not None else MAX_RETRIEVED_DOCS
    persist_dir = persist_dir or CHROMA_DB_DIR

    collection = _get_collection(persist_dir, create_if_missing=False)

    # Chroma may complain if we ask for more results than exist; clamp.
    # noinspection PyBroadException
    try:
        n_in_collection = collection.count()
    except Exception:
        n_in_collection = chunk_top_k
    effective_k = max(1, min(chunk_top_k, n_in_collection or 1))

    results = collection.query(
        query_texts=[query],
        n_results=effective_k,
    )

    # results are in dict with keys: ids, documents, metadata, distances (all lists-of-lists)
    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    # Collapse to doc_id, keeping the best-scoring chunk per doc.
    # Cosine distance in [0, 2]; score = 1 - distance (clamped to [0, 1]).
    best_by_doc: dict[str, dict] = {}
    for _id, text, meta, dist in zip(ids, docs, metas, dists):
        # Chroma's Metadata typing is a wide union (bool|int|float|str|...);
        # at runtime our doc_id is always a string, but coerce explicitly so
        # static type-checkers don't flag the dict-key access below.
        raw_doc_id = (meta or {}).get("doc_id") if meta else None
        doc_id: str = str(raw_doc_id) if raw_doc_id is not None else _id.split("::")[0]
        score = max(0.0, 1.0 - float(dist))
        current = best_by_doc.get(doc_id)
        if current is None or score > current["score"]:
            best_by_doc[doc_id] = {"id": doc_id, "text": text, "score": round(score, 4)}

    ranked = sorted(best_by_doc.values(), key=lambda d: d["score"], reverse=True)[:top_k]

    # Load full document text for each winning doc_id. Chunks are used for
    # RANKING (semantic focus on the most relevant passage), but downstream
    # prompts and groundedness checks benefit from seeing the whole document —
    # this matches the surface area of the keyword baseline and lets the LLM
    # resolve cross-section references (e.g., a policy's penalty table plus its
    # exception's clause).
    kb_dir_resolved = kb_dir or KB_DIR
    for item in ranked:
        full_path = kb_dir_resolved / item["id"]
        if full_path.exists():
            try:
                item["text"] = full_path.read_text(encoding="utf-8")
            except OSError:
                # Fall back to the chunk text we already have
                pass

    return ranked


def index_status(persist_dir: Optional[Path] = None) -> dict:
    """Return a quick status dict about the Chroma index (or why it's missing)."""
    persist_dir = persist_dir or CHROMA_DB_DIR
    try:
        collection = _get_collection(persist_dir, create_if_missing=False)
        return {
            "available": True,
            "n_chunks": collection.count(),
            "persist_dir": str(persist_dir),
            "embedding_model": EMBEDDING_MODEL,
        }
    except ChromaUnavailableError as e:
        return {"available": False, "reason": str(e), "persist_dir": str(persist_dir)}
    except Exception as e:  # pragma: no cover — defensive
        return {"available": False, "reason": f"unexpected: {e}", "persist_dir": str(persist_dir)}
