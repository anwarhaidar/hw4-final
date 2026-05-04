# hw4-starter-agent — Policy/Procedure Helpdesk (LangGraph)

A minimal LangGraph-based agentic system for the JHU HW4 assignment.
Students extend this with retrieval, reasoning, and evaluation improvements.

---

## HW4 extensions in this submission

This repository extends the starter with:

- **Part A (retrieval):** ChromaDB + `all-MiniLM-L6-v2` vector retrieval,
  with markdown-section-aware chunking and doc-level citation preservation.
- **Part B (reasoning):** plan-then-execute — the reasoning node produces
  a 3–6 step structured plan, then executes each step with a focused
  sub-retrieval and records per-step findings in `execution_trace`.
- **Part C (evaluation):** online post-hoc metrics — sentence-level
  groundedness, strict citation validity (KB + retrieved), and
  plan-execution fidelity.

See `CHANGES.md` for the file-by-file diff and `REPORT.md` for the
design narrative, observations, and example runs.

---

## What this does (baseline)

The agent answers "helpdesk" questions (late work policy, extensions, IT help, etc.)
from a small local knowledge base of Markdown files.

Each run produces:
- A **cited answer** (sources = KB filenames)
- A **reasoning artifact** (plan, assumptions, decision — not raw chain-of-thought)
- An **evaluation report** (groundedness, citation validity, tool-use scores)
- A **JSON output file** in `outputs/`

---

## Setup

### 1. Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai) installed and running locally

### 2. Pull a model

```bash
ollama pull llama3.2:1b
# or any other Ollama model; set MODEL_NAME in .env accordingly
```

### 3. Install dependencies

```bash
cd hw4-starter-agent
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Configure

```bash
cp .env.example .env
# Edit .env if you want to change MODEL_NAME or OLLAMA_BASE_URL
```

---

## Running

### 0. Build the vector index (required on first run)

```bash
python scripts/ingest.py
# First run downloads the MiniLM embedding model (~90 MB)
# Subsequent runs just re-embed the KB (fast)

python scripts/ingest.py --status   # inspect existing index
```

### Single question

```bash
python run.py --question "How do late submissions work?"
python run.py --question "How do I request an extension?"
python run.py --question "What should I do if I can't access the VPN?"
```

### Offline evaluation (runs all golden questions)

```bash
python scripts/eval_offline.py
# or equivalently:
python run.py --eval
```

### Inspect the KB

```bash
python scripts/ingest.py
```

---

## Output format

Each run writes a JSON file to `outputs/run_<timestamp>.json`:

```json
{
  "question": "...",
  "final_answer": "...",
  "citations": ["policy_late_work.md"],
  "reasoning_trace": {
    "plan": ["step 1", "step 2", "..."],
    "assumptions": ["..."],
    "tool_calls": [{"tool": "local_retriever", "args": {}, "result_summary": "..."}],
    "decision": "..."
  },
  "eval_report": {
    "groundedness_score": 0.9,
    "citation_coverage": 1.0,
    "tool_use_score": 1.0,
    "notes": "ok"
  },
  "run_meta": {
    "model": "llama3.2:1b",
    "latency_ms": 2341,
    "tokens_estimate": null
  }
}
```

---

## Where to extend (assignment parts)

### Part A — Retrieval (`app/tools/local_retriever.py`, `app/nodes/retrieve.py`)

The base retriever scores docs by keyword overlap. Replace or extend with one of:

| Option | Where to edit |
|--------|--------------|
| **Vector DB** (ChromaDB + sentence-transformers) | `app/tools/local_retriever.py` + `scripts/ingest.py` |
| **Query decomposition** (LLM generates sub-questions) | `app/nodes/retrieve.py` |
| **Web search** (Wikipedia API or DuckDuckGo) | `app/tools/web_search_stub.py` + `app/nodes/retrieve.py` |

Keep the return type: `list[{"id": str, "text": str, "score": float}]`.

### Part B — Reasoning (`app/nodes/reason.py`)

The base reasoning node calls the LLM for a plan + ambiguity check. Replace with:

| Option | Description |
|--------|-------------|
| **Plan-then-execute** | Generate a multi-step plan; execute each step in a loop |
| **Multiple candidates** | Generate 3 answers, score/select the best |
| **Clarification logic** | Structured ambiguity detection + targeted follow-up |

### Part C — Evaluation (`app/nodes/evaluate.py`, `app/eval/`, `scripts/eval_offline.py`)

The base evaluator runs heuristic metrics. Extend with:

| Option | Where to edit |
|--------|--------------|
| **LLM-as-judge** | `app/eval/online.py` |
| **Hallucination checker** | `app/eval/metrics.py` |
| **Offline metrics** (recall@k, BLEU, semantic sim) | `scripts/eval_offline.py` |

---

## Grading Rubric

| Part | Criterion | Points |
|------|-----------|--------|
| **A — Retrieval** | Implemented one valid retrieval extension beyond keyword overlap | 20 |
| | Citations are valid KB filenames (or external URLs for web search) | 5 |
| | Brief explanation of design choice in report | 5 |
| **B — Reasoning** | Implemented one valid reasoning/control extension | 20 |
| | Reasoning artifact (plan/decision) is visible and coherent | 5 |
| | Brief explanation of design choice in report | 5 |
| **C — Evaluation** | Implemented one valid evaluation extension | 20 |
| | Numeric scores reported; interpretation included in report | 5 |
| | Brief explanation of design choice in report | 5 |
| **Code quality** | Modular, readable, runnable; no crashes on edge cases | 5 |
| **Report** | 1–2 pages; covers what/why/what-you-observed; includes example runs | 5 |
| **Total** | | **100** |

---

## Free tools & references

### Retrieval / RAG
- [ChromaDB](https://docs.trychroma.com/) + [Sentence-Transformers](https://www.sbert.net/) — vector store + free local embeddings
- [FAISS](https://faiss.ai/) — alternative vector search
- [rank-bm25](https://github.com/dorianbrown/rank_bm25) — lightweight BM25 lexical retrieval
- [LangChain text splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/) — chunking

### Query decomposition / optimization
- [DSPy](https://github.com/stanfordnlp/dspy) — prompt optimization and decomposition patterns
- Simple query rewrite with LLM + deterministic post-processing

### Web search (free)
- [Wikipedia API](https://www.mediawiki.org/wiki/API:Search) — reliable, free, citeable
- [DuckDuckGo Instant Answer API](https://api.duckduckgo.com/) — no key required

### Evaluation
- Citation validity / coverage (already in `app/eval/metrics.py`)
- Recall@k for retrieval (needs labeled doc IDs in golden set)
- Groundedness heuristics (context overlap, numeric/date checks)
- Local LLM-as-judge (limit tokens; keep deterministic via `temperature=0`)

---

## Repo structure

```
hw4-starter-agent/
├── run.py                          # CLI (single question + offline eval)
├── requirements.txt
├── .env.example
├── app/
│   ├── config.py                   # Settings (from .env)
│   ├── state.py                    # GraphState TypedDict
│   ├── models.py                   # AgentOutput Pydantic schema
│   ├── graph.py                    # LangGraph assembly
│   ├── nodes/
│   │   ├── retrieve.py             # ← extend for Part A
│   │   ├── reason.py               # ← extend for Part B
│   │   ├── answer.py               # Answer generation
│   │   ├── evaluate.py             # ← extend for Part C
│   │   └── finalize.py             # Schema validation + file write
│   ├── tools/
│   │   ├── local_retriever.py      # ← extend for Part A (retriever)
│   │   └── web_search_stub.py      # ← extend for Part A (web search)
│   └── eval/
│       ├── metrics.py              # Baseline metrics
│       └── online.py               # Online eval helpers
├── scripts/
│   ├── ingest.py                   # KB indexing (extend for vector DB)
│   └── eval_offline.py             # Batch evaluation on golden set
├── data/
│   ├── kb/                         # Markdown policy/IT docs
│   └── golden/                     # golden_qa.jsonl (15 Q&A pairs)
└── outputs/                        # Run outputs and eval summaries
```
