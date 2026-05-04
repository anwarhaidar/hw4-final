# Changes vs. `hw4-starter-agent`

This document summarizes every file touched against the original starter,
organized by HW4 part. See `REPORT.pdf` for the design narrative.

The HW4 spec calls out three "recommended extension points" for the three
parts. **Every one of them is now visibly modified**, and the work is
co-located with the named entry points instead of leaking sideways.

## Part A — Retrieval (ChromaDB vector retrieval)

| File | Change | Why |
|---|---|---|
| `app/tools/vector_retriever.py` | **NEW** | ChromaDB-backed retrieval with markdown-section-aware chunking, `all-MiniLM-L6-v2` embeddings, and chunk→doc collapse. |
| `app/tools/dispatch.py` | **NEW** | Single source of truth for `RETRIEVER_BACKEND` selection. Both `retrieve_node` (initial pass) and `reason_node` (per-step sub-retrievals) call into it, eliminating the duplicate try-chroma-then-keyword logic that previously lived in two places — and fixing a small bug where the executor's sub-retrievals didn't honor `RETRIEVER_BACKEND="keyword"`. |
| `app/tools/local_retriever.py` | unchanged | Kept as the keyword-overlap baseline used by `dispatch_retrieve` for the `"keyword"` mode and the `"auto"` fallback path. |
| `scripts/ingest.py` | **REWRITTEN** | Real Chroma ingest. `--status` inspects the index; `--list` keeps the legacy file-listing mode; default action (re)builds the index. |
| `app/nodes/retrieve.py` | **MODIFIED** | Now a thin pass over `dispatch_retrieve` — backend selection moved into `app/tools/dispatch.py`. Records `state["retriever_backend"]` for `finalize_node`. (~75% of starter lines preserved; structure unchanged but behavior delegated.) |
| `app/config.py` | +3 knobs | `CHROMA_DB_DIR`, `EMBEDDING_MODEL`, `RETRIEVER_BACKEND`. |
| `requirements.txt` | +2 deps | `chromadb>=0.5.0`, `sentence-transformers>=2.2.0`. |
| `.env.example` | +5 lines | Document new retrieval settings. |

**Citations invariant preserved.** The chunk-level Chroma index is collapsed
back to document-level (one row per filename, best-scoring chunk) before
returning, so `citations = filename.md` continues to hold exactly as before.

## Part B — Reasoning (plan-then-execute)

| File | Change | Why |
|---|---|---|
| `app/nodes/reason.py` | **REWRITTEN** | Planner LLM call produces 3–6 structured steps `{goal, sub_query}`. Executor loop runs a focused sub-retrieval per step (via `dispatch_retrieve`, so `RETRIEVER_BACKEND` is honored uniformly) and generates a one-sentence observation. Findings accumulate into `execution_trace`. Falls back deterministically if the planner fails. |
| `app/nodes/answer.py` | **MODIFIED** | Answer prompt now includes the plan headlines and per-step findings with source IDs so generation is grounded in the *executed* plan, not raw context alone. |
| `app/state.py` | **EXTENDED** | Added `ExecutionStep`, `execution_trace`, `retriever_backend`. |
| `app/models.py` | **EXTENDED** | Added `ExecutionStep` pydantic model; `ReasoningTrace` now carries `execution_trace`; `RunMeta` carries `retriever_backend`. |
| `app/config.py` | +2 knobs | `PLAN_MIN_STEPS`, `PLAN_MAX_STEPS`. |

**No chain-of-thought leak.** Only the structured artifact (goals,
sub-queries, retrieved filenames, short observations) leaves the node —
never raw model thoughts.

## Part C — Evaluation (online post-hoc)

The HW4 spec names two extension points for evaluation:
`app/nodes/evaluate.py` **and** `scripts/eval_offline.py`. Both are now
modified — the metric *implementations* live in `app/eval/metrics.py`
where they belong, but the named handles do real work composing them.

| File | Change | Why |
|---|---|---|
| `app/eval/metrics.py` | **EXTENDED** | Added `sentence_level_groundedness` (token overlap per sentence), strict `citation_validity` (must exist in KB **and** be retrieved this run), `plan_execution_fidelity` (did plan steps produce findings that drove the final citations?), and `answer_content_score` (catches citation-only "answers" — small LLMs sometimes emit only a `Sources:` line, which would otherwise score 1.0 on every other metric vacuously). `groundedness_score` is now the mean of numeric- and sentence-level signals. `tool_use_score` also checks that at least one retrieval tool-call was recorded in trace. `_strip_sources_tail` handles both bracketed and unbracketed `Sources:` forms. (~71% of starter lines preserved; file grew 2.5× with four new metric functions added on top of the baseline.) |
| `app/eval/online.py` | **MODIFIED** | Threads `execution_trace` and `tool_calls` from state into the metric computation. |
| `app/nodes/evaluate.py` | **REWRITTEN** | The named extension point. Composes the full HW4 metric set via `run_online_eval` and attaches a coarse `verdict` ("pass"/"warn"/"fail") computed from the unweighted mean of the six [0,1] sub-scores, with three categorical caps (invalid citations, zero plan execution, citation-only answer body). Exposes `compute_verdict` for reuse by the clarification-path inline eval in `finalize_node`. |
| `app/nodes/finalize.py` | **MODIFIED** | Persists the new fields: `execution_trace`, `retriever_backend`, `citation_validity`, `plan_execution_fidelity`, `answer_content_score`, **`verdict`**. The clarification-path inline eval also calls `compute_verdict` so the verdict band is consistent across both graph paths. |
| `scripts/eval_offline.py` | **MODIFIED** | The other named extension point. Aggregates the full HW4 metric set (the previous version tracked only the three baseline metrics, leaving the new metrics computed per-run but invisible in the offline summary). Adds Rich tables for metric means, verdict band counts, and retriever-backend usage; reports mean latency. (~88% of starter lines preserved; same shape, expanded aggregation.) |

## Tests

| File | Purpose |
|---|---|
| `tests/test_vector_pipeline.py` | End-to-end check of chunking, indexing, querying, doc-level collapse, return shape, and the missing-index error path. Uses a deterministic mock embedder so it runs without internet/Ollama. |
| `tests/test_graph_and_metrics.py` | Graph compiles; Pydantic round-trips the new fields including `verdict`; metrics fire correctly on grounded / ungrounded / empty answers; **TEST F** verifies the verdict bands and categorical caps. |

Run:
```bash
python tests/test_vector_pipeline.py
python tests/test_graph_and_metrics.py
```

## Files unchanged from the starter

- `app/__init__.py`, `app/eval/__init__.py`, `app/nodes/__init__.py`, `app/tools/__init__.py`
- `app/graph.py` — graph wiring stayed identical; all changes live inside nodes
- `app/tools/local_retriever.py`, `app/tools/web_search_stub.py`
- `run.py` — CLI didn't need changes; new fields flow through unchanged
- `data/kb/*.md`, `data/golden/golden_qa.jsonl`
