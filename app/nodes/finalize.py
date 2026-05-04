"""
Finalize node — validates the output schema (Pydantic) and writes JSON to outputs/.

HW4 updates:
  - Persists execution_trace inside reasoning_trace.
  - Persists retriever_backend inside run_meta.
  - Persists extended eval metrics (citation_validity, plan_execution_fidelity).
"""
import json
import time
from datetime import datetime
# from pathlib import Path

from app.config import MODEL_NAME, OUTPUTS_DIR
from app.eval.metrics import compute_eval_report
from app.models import (
    AgentOutput,
    EvalReport,
    ExecutionStep,
    ReasoningTrace,
    RunMeta,
    ToolCallRecord,
)
from app.state import GraphState


def _to_str_list(val) -> list[str]:
    """Coerce a list to list[str], filtering None/non-string entries."""
    if not val:
        return []
    return [str(item) for item in val if item is not None and item is not False]


def _build_execution_trace(raw_trace: dict, state_trace: list | None) -> list[ExecutionStep]:
    """Prefer state-level execution_trace; fall back to reasoning_trace's copy."""
    raw = state_trace if state_trace else raw_trace.get("execution_trace") or []
    steps = []
    for s in raw:
        if not isinstance(s, dict):
            continue
        steps.append(ExecutionStep(
            step_index=int(s.get("step_index") or 0),
            goal=str(s.get("goal") or ""),
            sub_query=str(s.get("sub_query") or ""),
            retrieved_ids=_to_str_list(s.get("retrieved_ids")),
            observation=str(s.get("observation") or ""),
        ))
    return steps


def finalize_node(state: GraphState) -> dict:
    """
    Validate graph output against AgentOutput schema and persist to outputs/.
    """
    end_time = time.time()
    start_time = state.get("start_time", end_time)
    latency_ms = int((end_time - start_time) * 1000)

    # errors = list(state.get("errors", []))
    _ = list(state.get("errors", []))
    raw_trace = state.get("reasoning_trace") or {}

    tool_calls = [
        ToolCallRecord(**tc) if isinstance(tc, dict) else tc
        for tc in (raw_trace.get("tool_calls") or [])
    ]

    execution_trace = _build_execution_trace(raw_trace, state.get("execution_trace"))

    reasoning_trace = ReasoningTrace(
        plan=_to_str_list(raw_trace.get("plan")),
        assumptions=_to_str_list(raw_trace.get("assumptions")),
        tool_calls=tool_calls,
        decision=str(raw_trace.get("decision") or ""),
        execution_trace=execution_trace,
    )

    raw_eval = state.get("eval_report") or {}
    if not raw_eval:
        # Evaluate node was skipped (e.g., clarification path) — compute inline
        # and attach the same verdict that the evaluate_node would have set.
        from app.nodes.evaluate import compute_verdict
        answer_text = state.get("final_answer") or state.get("draft_answer", "")
        raw_eval = compute_eval_report(
            answer=answer_text,
            citations=state.get("citations") or [],
            context=state.get("context", ""),
            retrieved_docs=state.get("retrieved_docs"),
            execution_trace=state.get("execution_trace") or raw_trace.get("execution_trace"),
            tool_calls=raw_trace.get("tool_calls"),
        )
        raw_eval["verdict"] = compute_verdict(raw_eval)

    eval_report = EvalReport(
        groundedness_score=raw_eval.get("groundedness_score", 0.0),
        citation_coverage=raw_eval.get("citation_coverage", 0.0),
        citation_validity=raw_eval.get("citation_validity", 0.0),
        tool_use_score=raw_eval.get("tool_use_score", 0.0),
        plan_execution_fidelity=raw_eval.get("plan_execution_fidelity", 0.0),
        answer_content_score=raw_eval.get("answer_content_score", 0.0),
        verdict=raw_eval.get("verdict", "unknown"),
        notes=raw_eval.get("notes", ""),
    )

    output = AgentOutput(
        question=state.get("question", ""),
        final_answer=state.get("final_answer") or state.get("draft_answer", ""),
        citations=state.get("citations") or [],
        reasoning_trace=reasoning_trace,
        eval_report=eval_report,
        run_meta=RunMeta(
            model=MODEL_NAME,
            latency_ms=latency_ms,
            tokens_estimate=None,
            retriever_backend=state.get("retriever_backend", "unknown"),
        ),
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = OUTPUTS_DIR / f"run_{ts}.json"
    out_path.write_text(
        json.dumps(output.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        **state,
        "end_time": end_time,
        "output_path": str(out_path),
    }
