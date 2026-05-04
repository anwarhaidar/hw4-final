"""
Output contract — Pydantic model for the final JSON artifact written to outputs/.

Extended for HW4:
  - ExecutionStep model + reasoning_trace.execution_trace field
  - Additional eval fields: citation_validity, plan_execution_fidelity
  - Retriever_backend recorded in run_meta
"""
from typing import Optional
from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    tool: str
    args: dict = Field(default_factory=dict)
    result_summary: str


class ExecutionStep(BaseModel):
    """One step of the plan-then-execute trace."""
    step_index: int = 0
    goal: str = ""
    sub_query: str = ""
    retrieved_ids: list[str] = Field(default_factory=list)
    observation: str = ""


class ReasoningTrace(BaseModel):
    plan: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    decision: str = ""
    execution_trace: list[ExecutionStep] = Field(default_factory=list)


class EvalReport(BaseModel):
    groundedness_score: float = 0.0
    citation_coverage: float = 0.0
    citation_validity: float = 0.0
    tool_use_score: float = 0.0
    plan_execution_fidelity: float = 0.0
    answer_content_score: float = 0.0  # HW4 Part C: catches citation-only "answers"
    verdict: str = "unknown"  # HW4 Part C: pass | warn | fail | unknown
    notes: str = ""


class RunMeta(BaseModel):
    model: str
    latency_ms: int
    tokens_estimate: Optional[int] = None
    retriever_backend: str = "unknown"  # HW4: "chroma" | "keyword" | ...


class AgentOutput(BaseModel):
    """Final validated output written to outputs/<timestamp>.json."""
    question: str
    final_answer: str
    citations: list[str] = Field(default_factory=list)
    reasoning_trace: ReasoningTrace = Field(default_factory=ReasoningTrace)
    eval_report: EvalReport = Field(default_factory=EvalReport)
    run_meta: RunMeta
