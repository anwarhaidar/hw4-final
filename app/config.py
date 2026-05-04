"""
Configuration — loaded from the environment / .env file.

HW4 additions:
  - CHROMA_DB_DIR where the Chroma persistent store lives
  - EMBEDDING_MODEL sentence-transformers model name for Part A
  - RETRIEVER_BACKEND "chroma" (default) | "keyword" | "auto"
  - PLAN_MIN/PLAN_MAX bounds on the plan-then-execute plan length
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME: str = os.getenv("MODEL_NAME", "llama3.1")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.0"))

KB_DIR: Path = Path(os.getenv("KB_DIR", "data/kb"))
OUTPUTS_DIR: Path = Path(os.getenv("OUTPUTS_DIR", "outputs"))
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

MAX_RETRIEVED_DOCS: int = int(os.getenv("MAX_RETRIEVED_DOCS", "3"))

# --- HW4 Part A: vector retrieval ------------------------------------------
CHROMA_DB_DIR: Path = Path(os.getenv("CHROMA_DB_DIR", "data/chroma_db"))
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
# "chroma" = use vector retriever only (fail loud if missing)
# "keyword" = force baseline keyword overlap
# "auto" = try chroma, fall back to keyword on error
RETRIEVER_BACKEND: str = os.getenv("RETRIEVER_BACKEND", "auto").lower()

# --- HW4 Part B: plan-then-execute -----------------------------------------
PLAN_MIN_STEPS: int = int(os.getenv("PLAN_MIN_STEPS", "3"))
PLAN_MAX_STEPS: int = int(os.getenv("PLAN_MAX_STEPS", "6"))

# Optional OpenAI fallback (not required)
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
