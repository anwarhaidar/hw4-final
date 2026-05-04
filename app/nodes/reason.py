"""
Reason node — produces a structured reasoning artifact (plan, assumptions, decision).

The output is an EXPLICIT artifact stored in reasoning_trace, not raw chain-of-thought.

TODO (Part B — student extension point):
  The base version asks the LLM for a simple plan + ambiguity check.
  Replace or extend with one of:
  - Plan-then-execute: produce a multi-step plan, then execute each step in a sub-loop.
  - Multiple candidates: generate 3 draft answers, score them, select the best.
  - Clarification logic: use structured NLI or LLM classification to detect
    genuine ambiguity before deciding to ask.

HW4 Part B extension. The baseline asked the LLM for a flat plan-list and a
clarification flag, but the plan was never executed. This version:

  1. PLANNER: calls the LLM once to produce a structured plan
     (3–6 steps, each with goal + focused sub_query). JSON-constrained.
  2. EXECUTOR: iterates the plan. For each step, runs a focused retrieval
     using the step's sub_query, summarises what was found into a short
     observation, and records the whole thing in execution_trace.
  3. Consolidates: merges any newly retrieved docs into context/citations
     so answer_node has the full union of evidence.

Private chain-of-thought is NOT exposed — only the structured artifact
(goals, sub-queries, retrieved doc IDs, observations) leaves the node.

On planner failure a deterministic one-step fallback is used so the graph
still completes.
"""
# noinspection PyBroadException
# (Broad Exception catches below are intentional: LLM and retrieval calls
# can fail in many unrelated ways — connection, JSON parse, schema, timeout —
# and every failure mode must degrade gracefully to the deterministic
# fallback path rather than crash the graph.)
import json
import logging
import re
# from typing import Any

from app.config import (
    MODEL_NAME,
    OLLAMA_BASE_URL,
    PLAN_MAX_STEPS,
    PLAN_MIN_STEPS,
    TEMPERATURE,
)
from app.state import GraphState
from app.tools.dispatch import dispatch_retrieve

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM + prompts
# ---------------------------------------------------------------------------

def _get_llm(json_mode: bool = True):
    from langchain_ollama import ChatOllama
    kwargs = dict(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=TEMPERATURE,
    )
    if json_mode:
        kwargs["format"] = "json"
    return ChatOllama(**kwargs)


_PLANNER_PROMPT = """\
You are a policy-desk planner. Produce a short execution plan for answering \
the user's question using the retrieved knowledge base.

Respond ONLY with a JSON object using this exact schema:
{{
  "assumptions": ["short assumption"],
  "needs_clarification": false,
  "clarifying_question": "",
  "steps": [
    {{"goal": "one short sentence", "sub_query": "3-8 content keywords"}}
  ],
  "decision": "one-sentence summary of how you will answer"
}}

Rules:
- Produce between {min_steps} and {max_steps} steps.
- Each sub_query must be 3-8 CONTENT KEYWORDS extracted from the user's question \
or the topic being investigated. It is a search phrase, NOT a filename, NOT a \
document ID, and NOT a sentence.
- NEVER use .md filenames (e.g. "policy_late_work.md") as sub_query values. \
Filenames are not searchable content.
- needs_clarification = true ONLY if the question is truly ambiguous (e.g., \
missing a critical entity). Otherwise false.
- Do not output anything outside the JSON object.

Example (for question "What is the penalty for submitting work 36 hours late?"):
{{
  "assumptions": ["the student wants the late-work deduction schedule"],
  "needs_clarification": false,
  "clarifying_question": "",
  "steps": [
    {{"goal": "find the late-work deduction schedule", "sub_query": "late submission deduction hours"}},
    {{"goal": "identify the bracket that contains 36 hours", "sub_query": "25 48 hours deduction percentage"}},
    {{"goal": "compose a concise cited answer", "sub_query": "late work penalty answer"}}
  ],
  "decision": "Quote the 25-48 hour bracket and state the percentage deduction."
}}

Question: {question}

Initial context (from broad retrieval):
{context}
"""


_OBSERVATION_PROMPT = """\
You are a policy-desk analyst. For the current plan step, write ONE short \
sentence (max 25 words) summarising what the snippets below say that is \
RELEVANT to the step goal. If the snippets do not address the goal, reply \
exactly: no relevant evidence found.

Step goal: {goal}
Sub-query: {sub_query}

Snippets:
{snippets}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_json_from_llm(text: str) -> dict:
    """Extract and parse the first JSON object from an LLM response."""
    text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()

    # noinspection RegExpRedundantEscape
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"No JSON object found in LLM response: {text[:200]}")


_FILENAME_RE = re.compile(r"\b[\w\-]+\.(md|txt|pdf|doc|docx|html)\b", re.IGNORECASE)
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "about",
    "and", "or", "but", "if", "then", "else", "when", "where", "why", "how",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "do", "does", "did", "have", "has", "had", "can", "could", "should",
    "would", "will", "shall", "may", "might", "must", "i", "you", "he",
    "she", "we", "they", "it", "me", "my", "your", "our", "their",
}


def _sanitize_sub_query(sub_q: str, goal: str, question: str) -> str:
    """
    Replace bad sub_queries with content-keyword search phrases.

    Small models often emit filenames (e.g. "policy_late_work.md") or
    one-word fragments as sub_query, which destroys retrieval quality —
    embedding a filename string matches the chunk whose header contains
    that filename, not the chunk answering the question.

    Rules:
      1. If sub_query looks like a filename → build one from goal plus question.
      2. If sub_query is too short (< 3 content tokens) → fall back to
         (question keywords) ∪ (goal keywords).
    """
    sub_q_clean = (sub_q or "").strip()

    # Rule 1: filename detector
    if _FILENAME_RE.search(sub_q_clean) or sub_q_clean.endswith(".md"):
        sub_q_clean = ""

    # Token-count check (content words only)
    tokens = [t for t in re.findall(r"\w+", sub_q_clean.lower()) if t not in _STOPWORDS]
    if len(tokens) >= 3:
        return sub_q_clean

    # Rule 2: rebuild from goal + question content words
    keywords: list[str] = []
    seen: set[str] = set()
    for source in (goal, question):
        for tok in re.findall(r"\w+", (source or "").lower()):
            if tok in _STOPWORDS or len(tok) < 3:
                continue
            if tok in seen:
                continue
            seen.add(tok)
            keywords.append(tok)
        if len(keywords) >= 6:
            break
    return " ".join(keywords[:6]) or (goal or question)


def _sub_retrieve(sub_query: str, top_k: int = 2) -> list[dict]:
    """
    Focused retrieval for a single plan step.

    Delegates to app.tools.dispatch.dispatch_retrieve, so the executor honors
    RETRIEVER_BACKEND uniformly with the initial retrieve_node pass — no more
    independent try-chroma-then-keyword copy here. On any error, returns [].
    """
    try:
        docs, _backend = dispatch_retrieve(sub_query, top_k=top_k)
        return docs
    except Exception as e:
        logger.warning("sub-retrieve failed for '%s': %s", sub_query, e)
        return []


def _truncate(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    return text[:n].rstrip() + "…"


def _heuristic_observation(goal: str, docs: list[dict]) -> str:
    """LLM-free observation: pick the line from the top-ranked doc whose
    content tokens best overlap the step goal.

    This is the fallback used when the observation LLM call is unavailable
    or fails; making it goal-aware keeps plan_execution_fidelity meaningful
    even in degraded mode.
    """
    if not docs:
        return "no relevant evidence found"
    top = docs[0]

    goal_tokens = {t.lower() for t in re.findall(r"\w+", goal or "") if len(t) > 2}

    best_line: str | None = None
    best_score = -1
    for raw in top["text"].splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("**Document ID"):
            continue
        # First usable line is the baseline; replace it only on strictly better overlap
        if best_line is None:
            best_line = line
            best_score = 0
        if goal_tokens:
            line_tokens = {t.lower() for t in re.findall(r"\w+", line)}
            score = len(goal_tokens & line_tokens)
            if score > best_score:
                best_score = score
                best_line = line

    chosen = best_line if best_line is not None else top["text"][:200]
    return _truncate(f"{top['id']}: {chosen}", 160)


def _llm_observation(llm, goal: str, sub_query: str, docs: list[dict]) -> str:
    """Ask the LLM for a one-sentence observation; fall back to heuristic on error."""
    if not docs:
        return "no relevant evidence found"
    snippets = "\n\n".join(
        f"[{d['id']}]\n{_truncate(d['text'], 600)}" for d in docs[:2]
    )
    try:
        prompt = _OBSERVATION_PROMPT.format(
            goal=goal, sub_query=sub_query, snippets=snippets
        )
        resp = llm.invoke(prompt)
        text = (resp.content or "").strip()
        # Keep it compact
        text = text.splitlines()[0].strip() if text else ""
        if not text:
            return _heuristic_observation(goal, docs)
        return _truncate(text, 240)
    except Exception as e:
        logger.warning("observation LLM call failed: %s", e)
        return _heuristic_observation(goal, docs)


# ---------------------------------------------------------------------------
# Fallback plan (used if the planner LLM call fails entirely)
# ---------------------------------------------------------------------------

_FALLBACK_STEPS = [
    {"goal": "Identify the policy or procedure relevant to the question",
     "sub_query": "policy procedure"},
    {"goal": "Extract key facts (numbers, deadlines, contact info)",
     "sub_query": "details numbers contacts"},
    {"goal": "Form a concise cited answer",
     "sub_query": "answer"},
]

_FALLBACK_ASSUMPTIONS = [
    "The retrieved context contains the necessary information",
]

_FALLBACK_DECISION = "Answer directly from retrieved context, citing the source filename."


# ---------------------------------------------------------------------------
# Main node
# ---------------------------------------------------------------------------

def reason_node(state: GraphState) -> dict:
    """
    Plan-then-execute reasoning.

    Reads:  state["question"],state["context"], state.get("retrieved_docs"),
            state.get("pending_tool_call")
    Writes: state["reasoning_trace"], state["execution_trace"],
            state["needs_clarification"], state["draft_answer"],
            state["retrieved_docs"] (merged), state["context"] (refreshed),
            state["citations"] (merged)
    """
    question = state["question"]
    context = state.get("context", "")
    initial_docs = list(state.get("retrieved_docs", []) or [])
    errors = list(state.get("errors", []))
    pending_tool_call = state.get("pending_tool_call")

    tool_calls: list[dict] = []
    if pending_tool_call:
        tool_calls.append(pending_tool_call)

    needs_clarification = False
    draft_answer = state.get("draft_answer", "")

    # --- 1. PLAN -------------------------------------------------------------
    assumptions: list[str] = list(_FALLBACK_ASSUMPTIONS)
    decision: str = _FALLBACK_DECISION
    steps: list[dict] = list(_FALLBACK_STEPS)

    try:
        planner_llm = _get_llm(json_mode=True)
        prompt = _PLANNER_PROMPT.format(
            question=question,
            context=_truncate(context or "(none)", 2500),
            min_steps=PLAN_MIN_STEPS,
            max_steps=PLAN_MAX_STEPS,
        )
        resp = planner_llm.invoke(prompt)
        data = _parse_json_from_llm(resp.content)

        raw_steps = data.get("steps") or []
        parsed_steps: list[dict] = []
        for s in raw_steps:
            if not isinstance(s, dict):
                continue
            goal = str(s.get("goal") or "").strip()
            sub_q = str(s.get("sub_query") or "").strip() or goal
            sub_q = _sanitize_sub_query(sub_q, goal, question)
            if goal:
                parsed_steps.append({"goal": goal, "sub_query": sub_q})

        # Accept any non-empty plan from the LLM. PLAN_MIN_STEPS is the
        # target we communicate in the prompt; when the LLM produces fewer
        # valid steps, we still prefer them over the generic fallback, since
        # a shorter real plan grounds retrieval better than a longer canned one.
        if parsed_steps:
            steps = parsed_steps[:PLAN_MAX_STEPS]

        if data.get("assumptions"):
            assumptions = [str(a) for a in data["assumptions"] if a]
        if data.get("decision"):
            decision = str(data["decision"]).strip() or decision

        needs_clarification = bool(data.get("needs_clarification", False))
        if needs_clarification:
            cq = str(data.get("clarifying_question") or "").strip()
            draft_answer = cq or "Could you please provide more details about what you're looking for?"

    except Exception as exc:
        errors.append(f"reason_node planner error: {exc}")
        # keep fallbacks

    # Record the planner as a tool call
    tool_calls.append({
        "tool": "planner_llm",
        "args": {"question": question, "min_steps": PLAN_MIN_STEPS, "max_steps": PLAN_MAX_STEPS},
        "result_summary": f"produced {len(steps)} step(s); "
                          f"needs_clarification={needs_clarification}",
    })

    # --- 2. EXECUTE ----------------------------------------------------------
    # If clarification is needed, skip execution — we won't answer anyway.
    execution_trace: list[dict] = []
    merged_docs_by_id: dict[str, dict] = {d["id"]: d for d in initial_docs}

    if not needs_clarification:
        # Reuse one LLM instance for all observation calls
        try:
            obs_llm = _get_llm(json_mode=False)
        except Exception as e:
            logger.warning("could not construct observation LLM (%s); using heuristics", e)
            obs_llm = None

        for i, step in enumerate(steps, start=1):
            goal = step["goal"]
            sub_q = step["sub_query"]

            try:
                step_docs = _sub_retrieve(sub_q, top_k=2)
            except Exception as e:
                errors.append(f"reason_node step {i} retrieval error: {e}")
                step_docs = []

            retrieved_ids = [d["id"] for d in step_docs]

            # Merge new docs into the running corpus so answer_node sees the union
            for d in step_docs:
                existing = merged_docs_by_id.get(d["id"])
                if existing is None or d["score"] > existing["score"]:
                    merged_docs_by_id[d["id"]] = d

            # One-sentence observation per step (LLM with heuristic fallback)
            if obs_llm is not None:
                observation = _llm_observation(obs_llm, goal, sub_q, step_docs)
            else:
                observation = _heuristic_observation(goal, step_docs)

            execution_trace.append({
                "step_index": i,
                "goal": goal,
                "sub_query": sub_q,
                "retrieved_ids": retrieved_ids,
                "observation": observation,
            })

            tool_calls.append({
                "tool": "step_retrieve",
                "args": {"step_index": i, "sub_query": sub_q},
                "result_summary": f"retrieved {len(step_docs)} doc(s): {retrieved_ids}",
            })

    # --- 3. CONSOLIDATE ------------------------------------------------------
    # Headline plan is the list of goal strings — readable at a glance
    plan_headlines = [s["goal"] for s in steps]

    # Rebuild context from merged docs
    merged_docs = sorted(merged_docs_by_id.values(), key=lambda d: d["score"], reverse=True)
    context_parts = []
    for doc in merged_docs:
        header = f"--- {doc['id']} (score={doc['score']}) ---"
        context_parts.append(f"{header}\n{doc['text'][:1500]}")
    merged_context = "\n\n".join(context_parts)
    merged_citations = [d["id"] for d in merged_docs]

    reasoning_trace = {
        "plan": plan_headlines,
        "assumptions": assumptions,
        "tool_calls": tool_calls,
        "decision": decision,
        "execution_trace": execution_trace,
    }

    updated = {**state}
    updated.pop("pending_tool_call", None)
    updated.update({
        "reasoning_trace": reasoning_trace,
        "execution_trace": execution_trace,
        "needs_clarification": needs_clarification,
        "draft_answer": draft_answer,
        "errors": errors,
        "retrieved_docs": merged_docs,
        "context": merged_context,
        "citations": merged_citations,
    })
    return updated
