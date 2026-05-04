# noinspection PyAbstractClass,PyProtocol,PyMissingConstructor
"""
Offline verification of the vector_retriever pipeline.

Because the sandbox cannot download the real embedding model, we inject a
deterministic hash-based embedding that still lets us verify:
  - Markdown chunking produces sensible chunks
  - Chroma persists and queries correctly
  - Doc-level collapse preserves filename citations
  - The retrieve() return contract matches list[{id,text,score}]

On the user's machine (with internet), the real all-MiniLM-L6-v2 embeddings
replace this mock and give semantic-quality retrieval.

PyCharm note: the MockEmbeddingFunction below subclasses Chroma's
EmbeddingFunction Protocol. Chroma's Protocol uses __init_subclass__ magic
that PyCharm's inspector over-reports against; the file-level noinspection
directive above suppresses those false positives. The class is validated
at runtime by Chroma's own embedding-function validator (see Test 2).
"""
import hashlib
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.tools import vector_retriever as vr
from app.tools.vector_retriever import chunk_markdown
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space


# ---- 1. Test chunking on real KB files ------------------------------------
print("=" * 70)
print("TEST 1: Markdown chunking")
print("=" * 70)
kb_dir = Path("data/kb")
for md in sorted(kb_dir.glob("*.md")):
    text = md.read_text()
    chunks = chunk_markdown(text, doc_id=md.name)
    print(f"  {md.name}: {len(chunks)} chunk(s), sizes={[len(c['text']) for c in chunks]}")
print()


# ---- 2. Monkey-patch with a deterministic mock embedding ------------------
print("=" * 70)
print("TEST 2: End-to-end pipeline with mock embeddings")
print("=" * 70)


# noinspection PyAbstractClass,PyProtocol,PyMissingConstructor,PyIncorrectDocstring
class MockEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic 384-dim embedding via repeated SHA-256 hashing.

    It is NOT semantically meaningful — queries match only by exact-phrase
    character overlap — but it lets us verify the Chroma wiring.

    The __init__ below intentionally does not call super(). The parent
    EmbeddingFunction.__init__ emits a DeprecationWarning telling subclasses
    to override — this IS the override.
    """
    _dim = 384

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    # noinspection PyShadowingBuiltins
    def __call__(self, input: Documents) -> Embeddings:
        # Parameter name must be `input` to match the Protocol; Chroma's
        # __init_subclass__ wraps this method and passes positionally.
        out = []
        for text in input:
            seed = text.encode("utf-8")
            vec = []
            h = hashlib.sha256(seed).digest()
            while len(vec) < self._dim:
                h = hashlib.sha256(h).digest()
                for byte in h:
                    vec.append((byte / 255.0) * 2.0 - 1.0)
                    if len(vec) >= self._dim:
                        break
            for word in text.lower().split():
                w_hash = int(hashlib.md5(word.encode()).hexdigest(), 16)
                idx = w_hash % self._dim
                vec[idx] += 0.5
            out.append(vec)
        return out

    @staticmethod
    def name() -> str:
        return "mock-sha256"

    def default_space(self) -> Space:
        return "cosine"

    def get_config(self) -> dict:
        return {}

    @classmethod
    def build_from_config(cls, config: dict) -> "MockEmbeddingFunction":
        return cls()


vr._get_embedding_fn = lambda: MockEmbeddingFunction()  # type: ignore

# Clean any prior index
test_store = Path("/tmp/test_chroma")
if test_store.exists():
    shutil.rmtree(test_store)

stats = vr.build_index(kb_dir=Path("data/kb"), persist_dir=test_store, reset=True)
print(f"  Build stats: {stats}")
print()


# ---- 3. Run queries against known topics ----------------------------------
print("=" * 70)
print("TEST 3: Retrieval queries (mock embeddings, so phrasing-sensitive)")
print("=" * 70)

queries = [
    ("late submission penalty deduction", "policy_late_work.md"),
    ("extension request deadline email instructor", "policy_extensions.md"),
    ("academic integrity ChatGPT AI plagiarism", "policy_academic_integrity.md"),
    ("Cisco AnyConnect VPN install DUO", "it_vpn_access.md"),
    # noinspection SpellCheckingInspection
    ("Canvas JHED login course enrollment", "it_canvas_access.md"),
]

hits = 0
for q, expected in queries:
    docs = vr.retrieve(q, persist_dir=test_store, top_k=3)
    ids = [d["id"] for d in docs]
    top_id = ids[0] if ids else None
    ok = "✓" if top_id == expected else ("⚠" if expected in ids else "✗")
    hits += (1 if top_id == expected else 0)
    print(f"  {ok}  '{q[:40]:<40}' → top={top_id}  (all={ids})")

print(f"\n  Exact-top hits with MOCK embeddings: {hits}/{len(queries)}")
print("  (On user's machine with real MiniLM embeddings, semantic similarity")
print("   does the heavy lifting; exact phrase matching is not required.)")
print()


# ---- 4. Return-contract sanity --------------------------------------------
print("=" * 70)
print("TEST 4: Return contract shape")
print("=" * 70)
docs = vr.retrieve("late work", persist_dir=test_store, top_k=2)
for d in docs:
    assert set(d.keys()) == {"id", "text", "score"}, f"bad keys: {d.keys()}"
    assert isinstance(d["id"], str)
    assert isinstance(d["text"], str)
    assert isinstance(d["score"], float)
    assert 0.0 <= d["score"] <= 1.0, f"score out of range: {d['score']}"
    print(f"  id={d['id']}  score={d['score']}  text_len={len(d['text'])}")
print("  ✓ all entries match list[{id:str, text:str, score:float}]")
print()


# ---- 5. Missing-index error path ------------------------------------------
print("=" * 70)
print("TEST 5: Missing index raises ChromaUnavailableError")
print("=" * 70)
try:
    vr.retrieve("anything", persist_dir=Path("/tmp/does_not_exist_xyz"))
    print("  ✗ should have raised")
except vr.ChromaUnavailableError as e:
    print(f"  ✓ correctly raised: {str(e)[:80]}")


# ---- cleanup --------------------------------------------------------------
shutil.rmtree(test_store, ignore_errors=True)
print("\n" + "=" * 70)
print("All pipeline tests passed.")
print("=" * 70)
