"""
Answer node — generates a concise, cited answer from context + reasoning trace.

The node calls the LLM once with a tightly constrained prompt.
It does NOT expose raw chain-of-thought; the reasoning artifact is already in state.

TODO: This node is usually fine as-is, but you may modify the prompt or
add a re-ranking step (e.g., check if the draft answer is consistent with
the reasoning plan).

HW4: uses the execution_trace from the plan-then-execute reason node. Each
observation is shown inline so the answer is grounded in the *executed* plan,
not just raw context. Raw chain-of-thought is never exposed; the structured
reasoning artifact is already in state.
"""
# noinspection PyBroadException
# (Broad Exception catch is intentional: any LLM failure mode must degrade
# to a user-friendly error message rather than propagate and crash the graph.)
import re
from app.config import MODEL_NAME, OLLAMA_BASE_URL, TEMPERATURE
from app.state import GraphState


def _get_llm():
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=TEMPERATURE,
    )


_ANSWER_PROMPT = """\
You are a helpful policy assistant at Johns Hopkins University.
Answer ONLY from the context below. End your answer with a "Sources:" line listing \
the KB filenames in brackets, e.g. Sources: [policy_late_work.md].

Question: {question}

Context:
{context}

Plan followed:
{plan}

Step findings:
{findings}

Rules:
1. Use ONLY the context and step findings. Do not invent facts.
2. Be concise: 2-5 sentences.
3. End with: Sources: [filename.md]
"""


def _format_plan(plan: list[str]) -> str:
    if not plan:
        return "(no plan)"
    return "\n".join(f"  {i+1}. {s}" for i, s in enumerate(plan))


def _format_findings(execution_trace: list[dict]) -> str:
    if not execution_trace:
        return "(no step findings — answer from raw context)"
    lines = []
    for step in execution_trace:
        idx = step.get("step_index", "?")
        obs = step.get("observation", "") or ""
        ids = step.get("retrieved_ids", []) or []
        src = f" [sources: {', '.join(ids)}]" if ids else ""
        lines.append(f"  Step {idx}: {obs}{src}")
    return "\n".join(lines)


def answer_node(state: GraphState) -> dict:
    """
    Generate the final answer.

    Reads:  state["question"],state["context"], state["reasoning_trace"],
            state["execution_trace"]
    Writes: state["final_answer"], state["citations"] (refined from inline citations)
    """
    question = state["question"]
    context = state.get("context", "")
    reasoning_trace = state.get("reasoning_trace", {})
    execution_trace = state.get("execution_trace", []) or reasoning_trace.get("execution_trace", [])
    errors = list(state.get("errors", []))

    if not context:
        final_answer = (
            "I couldn't find relevant information in the knowledge base to answer your question. "
            "Please check with your instructor or the JHU IT Help Desk."
        )
        return {**state, "final_answer": final_answer, "errors": errors}

    try:
        llm = _get_llm()
        prompt = _ANSWER_PROMPT.format(
            question=question,
            context=context[:4000],
            plan=_format_plan(reasoning_trace.get("plan", [])),
            findings=_format_findings(execution_trace),
        )
        response = llm.invoke(prompt)
        final_answer = response.content.strip()

        # Extract inline citations from the answer. Handles both
        #   [policy_late_work.md] → 1 citation
        #   [policy_late_work.md, policy_extensions.md] → 2 citations
        # The previous single-pass regex matched the whole bracket interior
        # as one filename when the model wrote a comma-separated list, which
        # then failed the strict citation_validity check downstream.
        inline_cits: list[str] = []
        for bracket in re.findall(r"\[([^\]]+)\]", final_answer):
            for token in re.split(r"[,\s]+", bracket):
                token = token.strip()
                if token.endswith(".md"):
                    inline_cits.append(token)
        if inline_cits:
            # Merge with existing citations, preserve order, deduplicate
            existing = state.get("citations", [])
            merged = list(dict.fromkeys(existing + inline_cits))
            state = {**state, "citations": merged}

    except Exception as exc:
        errors.append(f"answer_node error: {exc}")
        final_answer = (
            "I encountered an error while generating an answer. "
            "Please try again or contact support."
        )

    return {**state, "final_answer": final_answer, "errors": errors}
