"""
Evaluate node — computes online (post-hoc) evaluation metrics for the current run.

TODO (Part C — student extension point):
  The base version runs lightweight heuristic metrics from app/eval/metrics.py.
  Replace or extend with one of:
  - LLM-as-judge: prompt a local model with a rubric and the (question, answer, context) triple.
  - Hallucination check: use semantic similarity (sentence-transformers) to verify each
    claim in the answer against the retrieved context.
  - Faithfulness scorer: split answer into sentences, check each sentence is supported.

HW4 Part C: this is the named extension point for evaluation. The node
composes the full metric set defined in app/eval/metrics.py (via
app/eval/online.run_online_eval), threads in the plan execution_trace and
tool_calls produced by reason_node, and attaches a coarse verdict
("pass" / "warn" / "fail") derived from the unweighted mean of the six
[0, 1] sub-scores so downstream consumers can threshold without
re-implementing the rubric.

Metrics produced (each in [0, 1]):
  - groundedness_score        0.5 · numeric-grounding + 0.5 · sentence-level overlap
  - citation_coverage         answer references at least one cited file inline
  - citation_validity         every citation exists in KB AND was retrieved this run
  - tool_use_score            retrieval ran, returned context, was logged in trace
  - plan_execution_fidelity   plan steps produced findings that drove citations
  - answer_content_score      answer body (sans Sources line) has real content

Verdict bands (mean of the six metrics):
  - mean ≥ 0.80  → "pass"
  - mean ≥ 0.60  → "warn"
  - mean <  0.60 → "fail"

Categorical caps (applied after the mean): the verdict is held at "warn"
when ANY of these structural failures fire, even if the headline mean
clears the pass threshold:
  - citation_validity < 1.0           a citation doesn't exist or wasn't retrieved
  - plan_execution_fidelity == 0.0    plan ran but produced no real evidence
  - answer_content_score < 1.0        answer has no substantive body
                                      (e.g. just "Sources: [...]" with no prose)
These cap-only conditions are categorical, not gradient: any one of them
means the run had a structural problem the unweighted mean can mask.
"""
from app.eval.online import run_online_eval
from app.state import GraphState

# Verdict thresholds — tunable; mean of these six metrics defines the band.
_VERDICT_KEYS = (
    "groundedness_score",
    "citation_coverage",
    "citation_validity",
    "tool_use_score",
    "plan_execution_fidelity",
    "answer_content_score",
)
_PASS_AT = 0.80
_WARN_AT = 0.60


def compute_verdict(report: dict) -> str:
    """Compose a single-word verdict from the metric set.

    Exposed (no underscore), so finalize_node can call it on the
    clarification-path inline eval, keeping the verdict field consistent
    across both paths.
    """
    scores = [float(report.get(k, 0.0)) for k in _VERDICT_KEYS]
    if not scores:
        return "fail"
    mean = sum(scores) / len(scores)

    # Categorical failures — cap the band even if the mean looks ok
    capped_at_warn = (
        float(report.get("citation_validity", 1.0)) < 1.0
        or float(report.get("plan_execution_fidelity", 0.0)) == 0.0
        or float(report.get("answer_content_score", 1.0)) < 1.0
    )

    if mean >= _PASS_AT and not capped_at_warn:
        return "pass"
    if mean >= _WARN_AT:
        return "warn"
    return "fail"


def evaluate_node(state: GraphState) -> dict:
    """
    Compute eval_report metrics from the current state and attach a verdict.

    Reads:  state["final_answer"], state["citations"], state["context"],
            state["retrieved_docs"], state["execution_trace"],
            state["reasoning_trace"]["tool_calls"]
    Writes: state["eval_report"] (with verdict appended)
    """
    eval_report = run_online_eval(state)
    eval_report["verdict"] = compute_verdict(eval_report)
    return {**state, "eval_report": eval_report}
