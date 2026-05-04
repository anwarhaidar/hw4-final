"""
Internal graph state (TypedDict).
All nodes read from and return updates to GraphState.

Extended for HW4:
  - execution_trace: structured record of plan-then-execute steps
    (each step: {step_index, goal, sub_query, retrieved_ids, observation})
  - retriever_backend: which retriever produced the context ("chroma" | "keyword")
  - pending_tool_calls: accumulated tool-call records from plan execution
"""
# from typing import Any, Optional
from typing_extensions import TypedDict


class ToolCallRecord(TypedDict):
    tool: str
    args: dict
    result_summary: str


class ExecutionStep(TypedDict, total=False):
    step_index: int           # 1-based position in the plan
    goal: str                 # what this step is trying to achieve
    sub_query: str            # focused retrieval query for this step
    retrieved_ids: list[str]  # KB filenames returned by the sub-retrieval
    observation: str          # short summary of what was found


class ReasoningTrace(TypedDict, total=False):
    plan: list[str]
    assumptions: list[str]
    tool_calls: list[ToolCallRecord]
    decision: str
    execution_trace: list[ExecutionStep]  # HW4 extension — plan execution log


class EvalReport(TypedDict, total=False):
    groundedness_score: float
    citation_coverage: float
    citation_validity: float        # HW4 extension
    tool_use_score: float
    plan_execution_fidelity: float  # HW4 extension
    notes: str


class RetrievedDoc(TypedDict):
    id: str
    text: str
    score: float


class GraphState(TypedDict, total=False):
    # Input
    question: str

    # Retrieval outputs
    retrieved_docs: list[RetrievedDoc]
    context: str
    citations: list[str]
    retriever_backend: str            # HW4: "chroma" | "keyword" | "chroma+keyword_fallback"

    # Reasoning outputs
    reasoning_trace: ReasoningTrace
    needs_clarification: bool
    draft_answer: str
    execution_trace: list[ExecutionStep]   # HW4: step-level findings from executor

    # Answer
    final_answer: str

    # Evaluation
    eval_report: EvalReport

    # Bookkeeping
    errors: list[str]
    start_time: float
    end_time: float
    output_path: str                  # set by finalize_node; used by run.py
    pending_tool_call: dict           # internal handoff from retrieve → reason
    pending_tool_calls: list[dict]    # HW4: accumulated tool calls from plan execution
