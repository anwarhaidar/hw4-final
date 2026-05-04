"""
Offline + online evaluation metrics.

Implements the required baseline metrics:
  - citation_coverage:   does the answer contain at least one valid citation?
  - citation_validity:   do all cited filenames exist in the KB?
  - groundedness:        penalize numbers/dates in the answer not found in retrieved context.
  - tool_use_score:      did retrieval run and return non-empty context?

TODO (Part C — student extension point):
  Add richer metrics:
  - precision@k / recall@k if you have labeled doc IDs in the golden set
  - semantic similarity between answer and expected answer (sentence-transformers)
  - LLM-as-judge rubric: call a local model to score on a 1–5 rubric

HW4 Part C additions:
  - sentence_level_groundedness:  fraction of answer sentences with enough
                                  token overlap with the retrieved context.
  - plan_execution_fidelity:      fraction of plan steps that (a) actually
                                  executed (have a non-empty observation)
                                  and (b) surfaced evidence whose filename(s)
                                  appear in the final citations.
  - strict citation validity:     all cited filenames must exist in the KB
                                  AND have been retrieved in this run.
  - tool-use appropriateness:     retrieval ran, returned context, and the
                                  planner's tool calls include at least one
                                  retrieval step.

Every metric returns a float in [0, 1]. `compute_eval_report` consolidates
them into the EvalReport dict, with a human-readable `notes` string.
"""
import re
from pathlib import Path

from app.config import KB_DIR


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "i", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "will", "with", "you", "your", "we", "our", "they", "them", "their",
    "not", "no", "but", "if", "so", "do", "does", "did", "can", "cannot", "any",
    "all", "some", "me", "my", "he", "she", "his", "her", "its", "there", "here",
    "how", "what", "which", "who", "when", "where", "why",
}

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"\w+")


def _valid_kb_ids(kb_dir: Path = None) -> set[str]:
    kb_dir = kb_dir or KB_DIR
    if not kb_dir.exists():
        return set()
    return {p.name for p in kb_dir.glob("*.md")}


def _tokenize(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 2}


def _extract_numbers_and_dates(text: str) -> set[str]:
    """Return all number/date tokens in text (very lightweight)."""
    tokens = re.findall(r"\b\d[\d,.%/]*\b", text)
    return set(tokens)


def _strip_sources_tail(answer: str) -> str:
    """Remove a trailing 'Sources:' tag from the answer body.

    Handles both forms the model produces:
      Sources: [policy_late_work.md, policy_extensions.md]
      Sources: policy_late_work.md, policy_extensions.md
    Anchored to end-of-string so we don't strip mid-answer mentions.
    """
    # Bracketed form first (more specific)
    answer = re.sub(r"Sources?\s*:\s*\[[^\]]*\][^\n]*\s*$", "", answer, flags=re.IGNORECASE).strip()
    # Unbracketed form: "Sources: a.md, b.md" through end of string
    answer = re.sub(r"Sources?\s*:\s*[^\n]*\s*$", "", answer, flags=re.IGNORECASE).strip()
    return answer


def _split_sentences(text: str) -> list[str]:
    text = _strip_sources_tail(text).strip()
    if not text:
        return []
    parts = _SENT_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# Individual metrics (each returns a float in [0, 1])
# ---------------------------------------------------------------------------

def citation_coverage(answer: str, citations: list[str]) -> float:
    """
    1.0 if the answer contains at least one of the cited filenames inline;
    0.5 if citations are non-empty but not referenced in the answer body;
    0.0 if no citations at all.
    """
    if not citations:
        return 0.0
    for cit in citations:
        if cit.replace(".md", "") in answer or cit in answer:
            return 1.0
    return 0.5


def citation_validity(
    citations: list[str],
    retrieved_docs: list[dict] | None = None,
    kb_dir: Path = None,
) -> float:
    """
    Strict validity:
      - Every cited filename must exist in the KB.
      - Every cited filename must have been retrieved in THIS run (no citing
        unseen docs). Only checked if retrieved_docs is provided.
    Empty citations list → 1.0 (no false citations; coverage handles absence).
    """
    valid_in_kb = _valid_kb_ids(kb_dir)
    if not citations:
        return 1.0

    retrieved_ids = None
    if retrieved_docs is not None:
        retrieved_ids = {d["id"] for d in retrieved_docs if "id" in d}

    valid_count = 0
    for c in citations:
        if c not in valid_in_kb:
            continue
        if retrieved_ids is not None and c not in retrieved_ids:
            continue  # cited something we didn't actually retrieve
        valid_count += 1

    return round(valid_count / len(citations), 4)


def groundedness_score(answer: str, context: str) -> float:
    """
    Heuristic groundedness check on numeric/date tokens.
    Penalizes numbers/dates in the answer absent from the context.
    1.0 = all grounded or no numbers present; 0.0 = all numbers ungrounded.
    """
    if not answer:
        return 0.0
    answer_nums = _extract_numbers_and_dates(answer)
    if not answer_nums:
        return 1.0
    context_nums = _extract_numbers_and_dates(context)
    grounded = answer_nums & context_nums
    return round(len(grounded) / len(answer_nums), 4)


def answer_content_score(answer: str, min_tokens: int = 3) -> float:
    """
    1.0 if the answer body (after stripping the trailing 'Sources:' line)
    contains at least `min_tokens` content tokens (length > 2, stopwords
    removed); 0.0 otherwise.

    Catches the degenerate failure mode where a small LLM emits only the
    citation list with no actual answer prose — every other metric scores
    1.0 vacuously on an empty answer (no claims to be ungrounded, no
    sentences to fail overlap), so without this check a citation-only
    "answer" passes the rubric while giving the user nothing.

    Three content tokens is the threshold: enough to require a real
    claim ("policy permits collaboration") while permitting brief but
    substantive replies. Pure citation-only answers have zero content
    tokens after the Sources line is stripped, so they fail decisively.
    """
    body = _strip_sources_tail(answer)
    if not body:
        return 0.0
    tokens = _tokenize(body)
    return 1.0 if len(tokens) >= min_tokens else 0.0


def sentence_level_groundedness(
    answer: str,
    context: str,
    threshold: float = 0.30,
    min_tokens: int = 3,
) -> float:
    """
    Sentence-level groundedness.

    For each content sentence of the answer, compute the fraction of its
    content tokens that appear anywhere in the retrieved context. If that
    fraction is >= `threshold`, the sentence is considered grounded.

    Returns: grounded_sentences / total_sentences, rounded to 4 dp.
             Returns 1.0 if the answer has no content sentences to score.

    Very short sentences (< min_tokens content tokens) are skipped — they
    are usually connectives like "Yes." or "See below."
    """
    sentences = _split_sentences(answer)
    if not sentences or not context:
        return 0.0 if (sentences and not context) else 1.0

    context_tokens = _tokenize(context)
    if not context_tokens:
        return 0.0

    scored = 0
    grounded = 0
    for s in sentences:
        s_tokens = _tokenize(s)
        if len(s_tokens) < min_tokens:
            continue
        scored += 1
        overlap = s_tokens & context_tokens
        if (len(overlap) / len(s_tokens)) >= threshold:
            grounded += 1

    if scored == 0:
        return 1.0
    return round(grounded / scored, 4)


def tool_use_score(
    retrieved_docs: list[dict] | None,
    context: str,
    tool_calls: list[dict] | None = None,
) -> float:
    """
    Tool-use appropriateness:
      1.0 — retrieval ran, context non-empty, AND the reasoning trace shows
             at least one retrieval-like tool call
      0.75 — retrieval ran with non-empty context, but no retrieval tool call
             recorded in trace
      0.5 — retrieval ran but returned no docs or empty context
      0.0 — retrieval did not run (retrieved_docs is None)
    """
    if retrieved_docs is None:
        return 0.0
    if not retrieved_docs or not context:
        return 0.5

    if tool_calls:
        has_retrieve = any(
            "retrieve" in str(tc.get("tool", "")).lower() for tc in tool_calls
        )
        if has_retrieve:
            return 1.0
        return 0.75
    return 0.75


def plan_execution_fidelity(
    execution_trace: list[dict] | None,
    citations: list[str] | None,
) -> float:
    """
    Did the plan actually execute, and did it drive the final citations?

    For each step:
      +1.0 if observation is non-empty AND not the "no relevant evidence" string
            AND at least one of the step's retrieved_ids appears in the final
            citations.
      +0.5 if observation is non-empty (step ran) but no retrieved_id is in
            final citations.
      +0.0 if the step has an empty or "no relevant evidence" observation.

    Returns mean score across steps in [0, 1].
    If no plan steps were executed, returns 0.0 (plan-then-execute didn't
    actually execute). A single-step fallback plan still counts.
    """
    if not execution_trace:
        return 0.0

    citations = citations or []
    cit_set = set(citations)

    total = 0.0
    for step in execution_trace:
        obs = (step.get("observation") or "").strip().lower()
        retrieved = set(step.get("retrieved_ids") or [])
        if not obs or obs == "no relevant evidence found":
            total += 0.0
            continue
        if retrieved & cit_set:
            total += 1.0
        else:
            total += 0.5

    return round(total / len(execution_trace), 4)


# ---------------------------------------------------------------------------
# Composite eval_report builder
# ---------------------------------------------------------------------------

def compute_eval_report(
    answer: str,
    citations: list[str],
    context: str,
    retrieved_docs: list[dict],
    kb_dir: Path = None,
    execution_trace: list[dict] | None = None,
    tool_calls: list[dict] | None = None,
) -> dict:
    """
    Compute all metrics and return a flat eval_report dict.

    The "groundedness_score" field blends two signals: numeric-grounding
    (strict, full weight when the answer has no numbers) and sentence-level
    overlap grounding. Final = 0.5 * numeric + 0.5 * sentence-level.
    """
    numeric_gnd = groundedness_score(answer, context)
    sent_gnd = sentence_level_groundedness(answer, context)
    gnd = round(0.5 * numeric_gnd + 0.5 * sent_gnd, 4)

    cov = citation_coverage(answer, citations)
    val = citation_validity(citations, retrieved_docs=retrieved_docs, kb_dir=kb_dir)
    tus = tool_use_score(retrieved_docs, context, tool_calls=tool_calls)
    fid = plan_execution_fidelity(execution_trace, citations)
    acs = answer_content_score(answer)

    notes_parts = []
    if acs < 1.0:
        notes_parts.append("answer body has no substantive content (citation-only)")
    if cov < 0.5:
        notes_parts.append("answer missing inline citations")
    if val < 1.0:
        notes_parts.append("one or more citations are invalid or not retrieved")
    if sent_gnd < 0.6:
        notes_parts.append(f"sentence-level groundedness low ({sent_gnd:.2f})")
    if numeric_gnd < 0.7:
        notes_parts.append("answer contains numbers/dates not found in context")
    if tus < 1.0:
        notes_parts.append("tool-use score below 1.0")
    if fid < 0.6:
        notes_parts.append(f"plan-execution fidelity low ({fid:.2f})")

    return {
        "groundedness_score": gnd,
        "sentence_groundedness": sent_gnd,
        "numeric_groundedness": numeric_gnd,
        "citation_coverage": cov,
        "citation_validity": val,
        "tool_use_score": tus,
        "plan_execution_fidelity": fid,
        "answer_content_score": acs,
        "notes": "; ".join(notes_parts) if notes_parts else "ok",
    }
