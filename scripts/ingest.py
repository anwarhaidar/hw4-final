"""
Ingest script — indexes the KB into a vector store (optional).

Base version: validates that data/kb/ exists and lists all indexed files.
This is a no-op for the keyword-based retriever (which reads files directly),
but serves as the extension point for vector DB ingestion.

TODO (Part A — student extension point):
  Replace the stub with real indexing, e.g.:
    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import SentenceTransformerEmbeddings
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    # chunk docs → embed → store in Chroma at data/chroma_db/

HW4 Part A: replaces the listing-only stub with real vector-store indexing.

Usage:
    python scripts/ingest.py           # build/rebuild the index
    python scripts/ingest.py --status  # inspect the existing index
    python scripts/ingest.py --list    # just list KB files (legacy behavior)
"""
import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rich.console import Console
from rich.table import Table

console = Console()


def list_kb(kb_dir: Path):
    """Legacy behavior: print a table of KB files."""
    if not kb_dir.exists():
        console.print(f"[red]KB directory not found: {kb_dir}[/red]")
        return
    docs = sorted(kb_dir.glob("*.md"))
    if not docs:
        console.print("[yellow]No .md files found in KB directory.[/yellow]")
        return
    table = Table(title=f"KB files ({kb_dir})", show_header=True, header_style="bold blue")
    table.add_column("File", style="cyan")
    table.add_column("Size (chars)", justify="right")
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        table.add_row(doc.name, str(len(text)))
    console.print(table)
    console.print(f"[green]✓ {len(docs)} documents found.[/green]")


def show_status():
    from app.tools.vector_retriever import index_status
    status = index_status()
    table = Table(title="Chroma index status", show_header=True, header_style="bold magenta")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    for k, v in status.items():
        table.add_row(str(k), str(v))
    console.print(table)


def build():
    from app.config import CHROMA_DB_DIR, EMBEDDING_MODEL, KB_DIR
    from app.tools.vector_retriever import build_index

    console.print(f"[bold]Building Chroma index[/bold]")
    console.print(f"  KB dir:          {KB_DIR}")
    console.print(f"  Chroma store:    {CHROMA_DB_DIR}")
    console.print(f"  Embedding model: {EMBEDDING_MODEL}")
    console.print("")
    console.print("[dim]First run will download the embedding model (~90 MB). Subsequent runs are fast.[/dim]")

    try:
        stats = build_index(kb_dir=KB_DIR, persist_dir=CHROMA_DB_DIR, reset=True)
    except Exception as e:
        console.print(f"[red]Ingestion failed: {e}[/red]")
        console.print("[yellow]Make sure chromadb and sentence-transformers are installed:[/yellow]")
        console.print("    pip install chromadb sentence-transformers")
        sys.exit(1)

    table = Table(title="Ingestion complete", show_header=True, header_style="bold green")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    for k, v in stats.items():
        table.add_row(str(k), str(v))
    console.print(table)


def main():
    parser = argparse.ArgumentParser(description="HW4 KB ingestion (ChromaDB)")
    parser.add_argument("--status", action="store_true", help="Show existing index status without rebuilding")
    parser.add_argument("--list", action="store_true", help="Just list KB files (no index operation)")
    args = parser.parse_args()

    if args.list:
        from app.config import KB_DIR
        list_kb(KB_DIR)
        return
    if args.status:
        show_status()
        return
    build()


if __name__ == "__main__":
    main()
