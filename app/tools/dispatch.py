"""
Single source of truth for retriever selection.

Both `app/nodes/retrieve.py` (initial pass) and `app/nodes/reason.py` (per-step
sub-retrievals during plan execution) call into here so the RETRIEVER_BACKEND
config is honored uniformly. Without this, the two nodes had independent
copies of the try-chroma-then-keyword logic, and the executor's sub-retrieval
ignored RETRIEVER_BACKEND="keyword".

Returns (docs, backend_used) so callers can record provenance.
"""
import logging
from typing import Optional

from app.config import RETRIEVER_BACKEND
from app.tools.local_retriever import retrieve as keyword_retrieve
from app.tools.vector_retriever import (
    ChromaUnavailableError,
    retrieve as chroma_retrieve,
)

logger = logging.getLogger(__name__)

# Dedupe identical fallback warnings within a single process. Without this,
# a missing Chroma index spams one identical line per retrieve call —
# ~4 per question (1 initial + 3 plan-step sub-retrievals) — which buries
# real signal in the offline-eval log.
_WARNED_REASONS: set[str] = set()


def _warn_once(reason: str) -> None:
    if reason not in _WARNED_REASONS:
        _WARNED_REASONS.add(reason)
        logger.warning(reason)


def dispatch_retrieve(query: str, top_k: Optional[int] = None) -> tuple[list[dict], str]:
    """
    Run the configured retriever and return (docs, backend_used).

    Args:
        query: The search string.
        top_k: Optional override for the number of docs to return.
                Both retriever backends accept top_k=None (use config default).

    Returns:
        (docs, backend_used) where backend_used is one of:
          "keyword", "chroma", "chroma+keyword_fallback", or "error"
    """
    backend = RETRIEVER_BACKEND

    if backend == "keyword":
        try:
            return keyword_retrieve(query, top_k=top_k), "keyword"
        except Exception as e:
            logger.warning("keyword retrieve failed for '%s': %s", query, e)
            return [], "error"

    if backend == "chroma":
        # Fail loud — caller asked for vector only
        return chroma_retrieve(query, top_k=top_k), "chroma"

    # "auto" (or unknown string): try chroma, fall back to keyword on error
    try:
        return chroma_retrieve(query, top_k=top_k), "chroma"
    except ChromaUnavailableError as e:
        _warn_once(f"Chroma unavailable ({e}); falling back to keyword retriever.")
    except Exception as e:
        _warn_once(f"Chroma retrieval error ({e}); falling back to keyword retriever.")

    try:
        return keyword_retrieve(query, top_k=top_k), "chroma+keyword_fallback"
    except Exception as e:
        logger.warning("keyword fallback failed for '%s': %s", query, e)
        return [], "error"
