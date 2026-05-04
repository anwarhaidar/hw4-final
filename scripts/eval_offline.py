"""
Offline evaluation script — runs the agent on each item in data/golden/golden_qa.jsonl
and computes aggregate metrics.

Usage:
    python scripts/eval_offline.py
    python run.py --eval

TODO (Part C — student extension point):
  Add richer metrics:
  - citation_recall@k: fraction of expected citations retrieved
  - semantic similarity: sentence-transformers cosine sim between answer and expected
  - LLM-as-judge rubric score
  Save per-item scores in addition to the aggregate summary.

HW4 Part C: this is the named extension point for offline evaluation. The
script aggregates the full HW4 metric set produced by app.eval.metrics
(via app.eval.online → app.nodes.evaluate), including the new
`citation_validity` and `plan_execution_fidelity` metrics that were
previously persisted in per-run JSON files but never surfaced in the
offline summary. A verdict tally (pass/warn/fail) is also reported per
run, derived from the rubric in app/nodes/evaluate.compute_verdict.

Per-item retrieval-recall (against expected_citations from the golden set)
and answer keyword-hit-rate are kept as offline-only golden-data signals.
"""
import json
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when script is run directly
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rich.console import Console
from rich.progress import track
from rich.table import Table

console = Console()

GOLDEN_PATH = Path("data/golden/golden_qa.jsonl")
OUTPUTS_DIR = Path("outputs")


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    if not path.exists():
        console.print(f"[red]Golden dataset not found: {path}[/red]")
        return []
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def citation_recall(expected: list[str], actual: list[str]) -> float:
    """Fraction of expected citations that appear in actual citations."""
    if not expected:
        return 1.0
    hits = sum(1 for e in expected if e in actual)
    return hits / len(expected)


def keyword_hit_rate(expected_keywords: list[str], answer: str) -> float:
    """Fraction of expected keywords (case-insensitive) present in the answer."""
    if not expected_keywords:
        return 1.0
    answer_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return hits / len(expected_keywords)


def main():
    from pathlib import Path as _Path
    from app.graph import compiled_graph
    from app.models import AgentOutput

    items = load_golden()
    if not items:
        return

    console.print(f"\n[bold]Running offline eval on {len(items)} golden items...[/bold]\n")

    results = []
    aggregate = {
        # Golden-only signals
        "citation_recall": [],
        "keyword_hit_rate": [],
        # Online metrics persisted by the agent (HW4 Part C extended set)
        "groundedness_score": [],
        "citation_coverage": [],
        "citation_validity": [],            # HW4 Part C
        "tool_use_score": [],
        "plan_execution_fidelity": [],      # HW4 Part C
        "answer_content_score": [],         # HW4 Part C
    }
    verdict_counts: dict[str, int] = {"pass": 0, "warn": 0, "fail": 0, "unknown": 0}
    backend_counts: dict[str, int] = {}
    latencies_ms: list[int] = []

    for item in track(items, description="Evaluating..."):
        question = item["question"]
        expected_citations = item.get("expected_citations", [])
        expected_keywords = item.get("expected_keywords", [])

        start = time.time()
        state = compiled_graph.invoke({
            "question": question,
            "retrieved_docs": [],
            "context": "",
            "citations": [],
            "errors": [],
            "needs_clarification": False,
            "draft_answer": "",
            "final_answer": "",
            "start_time": start,
        })

        output_path = state.get("output_path", "")
        output_obj = None
        if output_path:
            try:
                data = json.loads(_Path(output_path).read_text(encoding="utf-8"))
                output_obj = AgentOutput(**data)
            except Exception as e:
                console.print(f"[yellow]Could not parse output for {item.get('id')}: {e}[/yellow]")

        if not output_obj:
            results.append({"id": item.get("id"), "error": "no output"})
            continue

        answer = output_obj.final_answer
        actual_citations = output_obj.citations
        er = output_obj.eval_report
        rm = output_obj.run_meta

        cit_rec = citation_recall(expected_citations, actual_citations)
        kw_hit = keyword_hit_rate(expected_keywords, answer)

        result = {
            "id": item.get("id"),
            "question": question,
            "answer_snippet": answer[:120],
            "expected_citations": expected_citations,
            "actual_citations": actual_citations,
            # Golden-only signals
            "citation_recall": round(cit_rec, 3),
            "keyword_hit_rate": round(kw_hit, 3),
            # Online metrics (full HW4 set)
            "groundedness_score": er.groundedness_score,
            "citation_coverage": er.citation_coverage,
            "citation_validity": er.citation_validity,                  # HW4 Part C
            "tool_use_score": er.tool_use_score,
            "plan_execution_fidelity": er.plan_execution_fidelity,      # HW4 Part C
            "answer_content_score": er.answer_content_score,            # HW4 Part C
            "verdict": er.verdict,                                      # HW4 Part C
            "retriever_backend": rm.retriever_backend,
            "latency_ms": rm.latency_ms,
            "eval_notes": er.notes,
        }
        results.append(result)

        aggregate["citation_recall"].append(cit_rec)
        aggregate["keyword_hit_rate"].append(kw_hit)
        aggregate["groundedness_score"].append(er.groundedness_score)
        aggregate["citation_coverage"].append(er.citation_coverage)
        aggregate["citation_validity"].append(er.citation_validity)
        aggregate["tool_use_score"].append(er.tool_use_score)
        aggregate["plan_execution_fidelity"].append(er.plan_execution_fidelity)
        aggregate["answer_content_score"].append(er.answer_content_score)

        verdict_counts[er.verdict] = verdict_counts.get(er.verdict, 0) + 1
        backend_counts[rm.retriever_backend] = backend_counts.get(rm.retriever_backend, 0) + 1
        latencies_ms.append(rm.latency_ms)

    # ------------------------------------------------------------------ stats
    def mean(lst: list[float]) -> float:
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    summary = {
        "n_items": len(items),
        "n_completed": len([r for r in results if "error" not in r]),
        "mean_citation_recall": mean(aggregate["citation_recall"]),
        "mean_keyword_hit_rate": mean(aggregate["keyword_hit_rate"]),
        "mean_groundedness_score": mean(aggregate["groundedness_score"]),
        "mean_citation_coverage": mean(aggregate["citation_coverage"]),
        "mean_citation_validity": mean(aggregate["citation_validity"]),
        "mean_tool_use_score": mean(aggregate["tool_use_score"]),
        "mean_plan_execution_fidelity": mean(aggregate["plan_execution_fidelity"]),
        "mean_answer_content_score": mean(aggregate["answer_content_score"]),
        "verdicts": verdict_counts,
        "backends": backend_counts,
        "mean_latency_ms": int(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0,
    }

    # ------------------------------------------------------------------ render
    metrics_table = Table(title="Offline Eval — metric means", show_header=True, header_style="bold magenta")
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Mean Score", justify="right")
    for k, v in summary.items():
        if k.startswith("mean_") and not k.endswith("_ms"):
            metrics_table.add_row(k[5:], f"{v:.3f}")
    console.print(metrics_table)

    verdict_table = Table(title="Verdicts", show_header=True, header_style="bold yellow")
    verdict_table.add_column("Band", style="cyan")
    verdict_table.add_column("Count", justify="right")
    verdict_table.add_column("Share", justify="right")
    total = max(1, sum(verdict_counts.values()))
    for k in ("pass", "warn", "fail", "unknown"):
        c = verdict_counts.get(k, 0)
        verdict_table.add_row(k, str(c), f"{c / total:.0%}")
    console.print(verdict_table)

    if backend_counts:
        backend_table = Table(title="Retriever backends used", show_header=True, header_style="bold blue")
        backend_table.add_column("Backend", style="cyan")
        backend_table.add_column("Count", justify="right")
        for k, c in sorted(backend_counts.items(), key=lambda kv: -kv[1]):
            backend_table.add_row(k, str(c))
        console.print(backend_table)

    console.print(
        f"\n[dim]Items: {summary['n_items']} | Completed: {summary['n_completed']} "
        f"| Mean latency: {summary['mean_latency_ms']} ms[/dim]"
    )

    # ------------------------------------------------------------------ save
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = OUTPUTS_DIR / f"eval_offline_{ts}.json"
    out_path.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    console.print(f"[green]Results saved to: {out_path}[/green]")


if __name__ == "__main__":
    main()
