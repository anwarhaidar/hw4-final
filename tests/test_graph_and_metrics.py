"""
Verify graph compiles and metrics return sane values on synthetic state.
No Ollama needed — we synthesise a plausible post-execution state and run
the eval pipeline on it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---- Graph compiles -------------------------------------------------------
print("=" * 70)
print("TEST A: Graph compiles")
print("=" * 70)
from app.graph import compiled_graph
print(f"  ✓ compiled graph: {compiled_graph}")
print(f"  nodes: {list(compiled_graph.nodes.keys())}")
print()

# ---- Models build ---------------------------------------------------------
print("=" * 70)
print("TEST B: Pydantic models round-trip")
print("=" * 70)
from app.models import AgentOutput, EvalReport, ExecutionStep, ReasoningTrace, RunMeta, ToolCallRecord

trace = ReasoningTrace(
    plan=["Identify the policy", "Extract the penalty amounts", "Compose cited answer"],
    assumptions=["Answer is in local KB"],
    tool_calls=[
        ToolCallRecord(tool="retrieve[chroma]", args={"query": "late work"},
                       result_summary="retrieved 3 doc(s)"),
        ToolCallRecord(tool="planner_llm", args={}, result_summary="3 steps"),
    ],
    decision="Quote the late-work policy directly.",
    execution_trace=[
        ExecutionStep(step_index=1, goal="Identify the policy", sub_query="late work policy",
                      retrieved_ids=["policy_late_work.md"],
                      observation="policy_late_work.md: late submissions are penalized by tiered deductions"),
        ExecutionStep(step_index=2, goal="Extract the penalty amounts", sub_query="deduction percent hours",
                      retrieved_ids=["policy_late_work.md"],
                      observation="10% for 1-24h, 25% for 25-48h, 50% beyond, zero after 7 days"),
        ExecutionStep(step_index=3, goal="Compose cited answer", sub_query="answer",
                      retrieved_ids=["policy_late_work.md"],
                      observation="Build concise reply citing policy_late_work.md"),
    ],
)

report = EvalReport(groundedness_score=0.95, citation_coverage=1.0, citation_validity=1.0,
                    tool_use_score=1.0, plan_execution_fidelity=1.0,
                    answer_content_score=1.0, verdict="pass", notes="ok")
meta = RunMeta(model="llama3.2:1b", latency_ms=1234, retriever_backend="chroma")

output = AgentOutput(
    question="What's the penalty for work 36 hours late?",
    final_answer="Work submitted 25–48 hours late receives a 25% deduction. Sources: [policy_late_work.md]",
    citations=["policy_late_work.md"],
    reasoning_trace=trace,
    eval_report=report,
    run_meta=meta,
)
d = output.model_dump()
print(f"  ✓ AgentOutput with execution_trace, retriever_backend, plan_execution_fidelity OK")
print(f"  execution_trace length: {len(d['reasoning_trace']['execution_trace'])}")
print(f"  retriever_backend: {d['run_meta']['retriever_backend']}")
print(f"  plan_execution_fidelity: {d['eval_report']['plan_execution_fidelity']}")
print(f"  verdict: {d['eval_report']['verdict']}")
assert d['eval_report']['verdict'] == "pass"
print()

# ---- Metrics on a grounded answer -----------------------------------------
print("=" * 70)
print("TEST C: Metrics on grounded answer")
print("=" * 70)
from app.eval.metrics import compute_eval_report

context = """--- policy_late_work.md (score=0.9) ---
# Late Work Policy
- Submissions 1-24 hours late: 10% deduction from the earned score.
- Submissions 25-48 hours late: 25% deduction from the earned score.
- Submissions more than 48 hours late: 50% deduction.
- Submissions more than 7 days late: not accepted (grade of 0).
A 15-minute grace period applies to all deadlines.
"""

answer_good = (
    "Work submitted between 25 and 48 hours late receives a 25% deduction. "
    "After 7 days, the submission is not accepted. Sources: [policy_late_work.md]"
)

report = compute_eval_report(
    answer=answer_good,
    citations=["policy_late_work.md"],
    context=context,
    retrieved_docs=[{"id": "policy_late_work.md", "text": context, "score": 0.9}],
    execution_trace=[
        {"step_index": 1, "goal": "find policy", "sub_query": "late",
         "retrieved_ids": ["policy_late_work.md"], "observation": "25% deduction for 25-48 hours"}
    ],
    tool_calls=[{"tool": "retrieve[chroma]", "args": {}, "result_summary": "1 doc"}],
)
print(f"  grounded:    {report}")
print()

# ---- Metrics on an ungrounded answer --------------------------------------
print("=" * 70)
print("TEST D: Metrics catch hallucinated numbers + wrong citation")
print("=" * 70)
answer_bad = (
    "Work submitted 36 hours late receives a 40% deduction. "
    "After 10 days, instructors may petition the dean for restoration. "
    "Sources: [nonexistent_doc.md]"
)
report = compute_eval_report(
    answer=answer_bad,
    citations=["nonexistent_doc.md"],
    context=context,
    retrieved_docs=[{"id": "policy_late_work.md", "text": context, "score": 0.9}],
    execution_trace=[
        {"step_index": 1, "goal": "find policy", "sub_query": "late",
         "retrieved_ids": ["policy_late_work.md"], "observation": "no relevant evidence found"}
    ],
    tool_calls=[{"tool": "retrieve[chroma]", "args": {}, "result_summary": "1 doc"}],
)
print(f"  ungrounded:  {report}")
print()
assert report["citation_validity"] == 0.0, "should catch invalid citation"
assert report["groundedness_score"] < 0.7, "should catch ungrounded numbers"
assert report["plan_execution_fidelity"] == 0.0, "should catch no-evidence step"
print("  ✓ all hallucination signals fired correctly")
print()

# ---- Edge cases -----------------------------------------------------------
print("=" * 70)
print("TEST E: Edge cases — empty answer, empty context, no plan")
print("=" * 70)
r = compute_eval_report(
    answer="",
    citations=[],
    context="",
    retrieved_docs=None,
    execution_trace=None,
    tool_calls=None,
)
print(f"  empty state:  {r}")
assert r["tool_use_score"] == 0.0
assert r["plan_execution_fidelity"] == 0.0
print("  ✓ edge cases handled")

# ---- Verdict logic --------------------------------------------------------
print("=" * 70)
print("TEST F: Verdict bands (HW4 Part C)")
print("=" * 70)
from app.nodes.evaluate import compute_verdict

# Strong run — all metrics high, no categorical failures → pass
strong = {
    "groundedness_score": 0.95, "citation_coverage": 1.0, "citation_validity": 1.0,
    "tool_use_score": 1.0, "plan_execution_fidelity": 1.0, "answer_content_score": 1.0,
}
assert compute_verdict(strong) == "pass", "strong run should pass"

# Borderline run — mean ~0.7 → warn
borderline = {
    "groundedness_score": 0.7, "citation_coverage": 0.5, "citation_validity": 1.0,
    "tool_use_score": 1.0, "plan_execution_fidelity": 0.5, "answer_content_score": 1.0,
}
assert compute_verdict(borderline) == "warn", "borderline mean should warn"

# Strong mean but invalid citation → capped at warn
capped_validity = {
    "groundedness_score": 0.95, "citation_coverage": 1.0, "citation_validity": 0.5,
    "tool_use_score": 1.0, "plan_execution_fidelity": 1.0, "answer_content_score": 1.0,
}
assert compute_verdict(capped_validity) == "warn", "invalid citation should cap at warn"

# Strong mean but plan never executed → capped at warn
no_plan_exec = {
    "groundedness_score": 0.95, "citation_coverage": 1.0, "citation_validity": 1.0,
    "tool_use_score": 1.0, "plan_execution_fidelity": 0.0, "answer_content_score": 1.0,
}
assert compute_verdict(no_plan_exec) == "warn", "zero plan-execution should cap at warn"

# Strong mean but citation-only answer (no content) → capped at warn
no_content = {
    "groundedness_score": 1.0, "citation_coverage": 1.0, "citation_validity": 1.0,
    "tool_use_score": 1.0, "plan_execution_fidelity": 1.0, "answer_content_score": 0.0,
}
assert compute_verdict(no_content) == "warn", "empty answer body should cap at warn"

# Weak run → fail
weak = {
    "groundedness_score": 0.2, "citation_coverage": 0.0, "citation_validity": 0.0,
    "tool_use_score": 0.5, "plan_execution_fidelity": 0.0, "answer_content_score": 0.0,
}
assert compute_verdict(weak) == "fail", "weak run should fail"
print("  ✓ verdict bands fire correctly (pass / warn / fail with categorical caps)")

# ---- Answer-content metric: catch citation-only answers --------------------
print("=" * 70)
print("TEST G: answer_content_score catches citation-only answers")
print("=" * 70)
from app.eval.metrics import answer_content_score

# Real prose answer → 1.0
real = "Email the IT helpdesk for VPN problems. Sources: [it_vpn_access.md]"
assert answer_content_score(real) == 1.0, f"real answer should pass: {answer_content_score(real)}"

# Bracketed citation-only → 0.0
cite_only_bracketed = "Sources: [it_vpn_access.md, it_canvas_access.md]"
assert answer_content_score(cite_only_bracketed) == 0.0, "bracketed citation-only must fail"

# Unbracketed citation-only → 0.0 (q14 form)
cite_only_unbracketed = "Sources: policy_late_work.md, policy_extensions.md"
assert answer_content_score(cite_only_unbracketed) == 0.0, "unbracketed citation-only must fail"

# Empty → 0.0
assert answer_content_score("") == 0.0
print("  ✓ citation-only and empty answers correctly score 0.0")
print("  ✓ real-prose answers score 1.0")

print("\n" + "=" * 70)
print("All verification tests passed.")
print("=" * 70)
