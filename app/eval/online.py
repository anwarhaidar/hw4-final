"""
Online (post-hoc, per-run) evaluation helpers.

These are called from app/nodes/evaluate.py after each agent run.

TODO (Part C — student extension point):
  Extend or replace with one of:
  - LLM-as-judge: prompt a local model with a rubric and the (question, answer, context)
    triple; parse a 1–5 score; store in eval_report.
  - Hallucination detector: check if claims in the answer are supported by context
    using semantic similarity (sentence-transformers cosine sim).
  - Faithfulness checker: split the answer into sentences, verify each against context.

HW4 Part C: Forwards execution_trace and the reasoning_trace tool_calls into
the metric computation so plan-execution fidelity and tool-use appropriateness
can be scored.
"""
from app.eval.metrics import compute_eval_report


def run_online_eval(state: dict) -> dict:
    """
    Run all online metrics for a completed graph state.

    Args:
        state: the current GraphState dict (after the answer node).

    Returns:
        An eval_report dict matching the EvalReport schema.
    """
    answer = state.get("final_answer") or state.get("draft_answer", "")
    citations = state.get("citations", [])
    context = state.get("context", "")
    retrieved_docs = state.get("retrieved_docs")

    reasoning_trace = state.get("reasoning_trace") or {}
    execution_trace = state.get("execution_trace") or reasoning_trace.get("execution_trace") or []
    tool_calls = reasoning_trace.get("tool_calls") or []

    return compute_eval_report(
        answer=answer,
        citations=citations,
        context=context,
        retrieved_docs=retrieved_docs,
        execution_trace=execution_trace,
        tool_calls=tool_calls,
    )
