"""
Retrieve node — fetches relevant KB documents for the user question.

TODO (Part A — student extension point):
  The base implementation calls local_retriever.retrieve() (keyword overlap).
  Replace or extend with:
  - Vector retrieval: swap local_retriever for a ChromaDB/FAISS-backed retriever.
  - Query decomposition: generate sub-questions via LLM, retrieve per sub-question,
    merge results, deduplicate.
  - Web search: call web_search_stub.web_search() (after implementing it) and append
    web results to the KB results.

HW4 Part A: dispatches on RETRIEVER_BACKEND config:
  - "chroma"  → vector retrieval via ChromaDB (fails loud if index missing)
  - "keyword" → keyword-overlap baseline (starter behavior)
  - "auto"    → try chroma, fall back to keyword if index missing (default)

The actual selection lives in app/tools/dispatch.dispatch_retrieve so the
reason node's per-step sub-retrievals can use the same logic without
duplicating it. The `retriever_backend` field is written into state so
finalize_node can record which retriever produced the result in run_meta.
"""
from app.state import GraphState
from app.tools.dispatch import dispatch_retrieve


def retrieve_node(state: GraphState) -> dict:
    """
    Retrieve relevant documents and build context string.

    Reads:  state["question"]
    Writes: state["retrieved_docs"],state["context"], state["citations"],
            state["retriever_backend"], state["pending_tool_call"]
    """
    question = state["question"]
    errors = list(state.get("errors", []))

    try:
        docs, backend_used = dispatch_retrieve(question)
    except Exception as exc:
        errors.append(f"retrieve_node error: {exc}")
        docs, backend_used = [], "error"

    # Record a tool call in state for the reasoning trace to pick up later
    tool_call = {
        "tool": f"retrieve[{backend_used}]",
        "args": {"query": question},
        "result_summary": f"retrieved {len(docs)} doc(s): {[d['id'] for d in docs]}",
    }

    # Build flat context string (truncate each doc to keep prompt size reasonable)
    context_parts = []
    for doc in docs:
        header = f"--- {doc['id']} (score={doc['score']}) ---"
        body = doc["text"][:1500]  # truncate long docs
        context_parts.append(f"{header}\n{body}")
    context = "\n\n".join(context_parts)

    citations = [doc["id"] for doc in docs]

    return {
        **state,
        "retrieved_docs": docs,
        "context": context,
        "citations": citations,
        "retriever_backend": backend_used,
        "errors": errors,
        "pending_tool_call": tool_call,
    }
