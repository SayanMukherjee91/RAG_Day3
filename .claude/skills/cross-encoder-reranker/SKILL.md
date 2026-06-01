---
name: cross-encoder-reranker
description: Generate a cross-encoder re-ranker script (reranker.py) that sits between retrieval and answer generation in a parent-child RAG pipeline. It re-scores each (query, parent-chunk) candidate jointly with a local cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2, CPU, lazily loaded and memoised), sorts by the resulting relevance logit, stamps each kept Document's metadata with a rerank_score, and returns the top-N most relevant chunks for the answer LLM. The retriever's MMR ranking reflects coarse bi-encoder embedding similarity; the cross-encoder is a far stronger relevance signal because the query and chunk attend to each other in one transformer pass. Invoke when the user wants to scaffold a re-ranking / precision-boosting step on top of retriever.py.
---

# 1. Skill Name

**cross-encoder-reranker** — scaffolds `reranker.py`, the precision-boosting stage that sits **between** `retriever.py` (candidate generation) and `rag_answer.py` (answer generation). The retriever returns a candidate pool ranked by **MMR over child embeddings** — fast, but a coarse *bi-encoder* relevance signal. The re-ranker re-scores each `(query, parent-chunk)` pair with a **cross-encoder** (query and chunk attend to each other in a single transformer pass), then keeps only the top-N most relevant parents for the LLM. This is the standard "retrieve wide, re-rank narrow" pattern.

# 2. When to Use Skill

Use this skill when the user asks for any of the following:

- "Add a re-ranker to my RAG pipeline"
- "Re-rank the retrieved chunks before the LLM"
- "My retrieval recall is fine but precision is poor — cut the candidate pool down"
- "Use a cross-encoder to score query/chunk relevance"
- "Scaffold the step between `retriever.py` and `rag_answer.py`"
- "Keep only the 2 best chunks out of the 6 retrieved"

The user typically provides nothing — the script picks up its candidates from `retriever.retrieve(query, k=N)` and re-ranks them. The model name and `top_n` are module-level constants for easy override.

# 3. Key Features

- **Cross-encoder re-scoring** with `cross-encoder/ms-marco-MiniLM-L-6-v2` — trained on MS MARCO passage ranking; outputs one relevance logit per `(query, passage)` pair (unbounded, higher = more relevant). Far stronger than the bi-encoder cosine similarity used at retrieval time, because the query and the chunk are encoded *together*.
- **Runs locally on CPU.** Downloaded from the HuggingFace hub on first use (~80 MB) and cached on disk thereafter. No API key, no network at query time after the first download.
- **Lazy, memoised model load** via `functools.lru_cache(maxsize=1)`: merely importing `reranker` does **not** pull in `torch` / `sentence-transformers`; the model is loaded on the first `rerank`/`score` call and reused for the process lifetime (so the Streamlit app doesn't reload it per query).
- **`rerank_score` stamped onto metadata** of each kept Document for downstream visibility (UI display, debugging, logging) — the app surfaces it in the parent expander.
- **Two entry points:** `score(query, parents)` returns the full `[(parent, score), ...]` list sorted by descending relevance (non-mutating, nothing dropped); `rerank(query, parents, top_n)` returns just the top-N Documents (the common case).
- **Tunable knobs** as module constants: `RERANKER_MODEL`, `DEFAULT_TOP_N` (chunks forwarded to the answer LLM), `MAX_LENGTH` (tokenizer truncation — parents can exceed 512 tokens, so longer ones are truncated for scoring only; the full body is still passed to the LLM).
- **CLI sanity-check:** `python reranker.py "query"` retrieves 6 candidates via `retriever.retrieve` and prints every candidate's score with a `<-- kept` marker on the top-N, so you can eyeball whether the re-ranking is sensible.
- **Empty-input safe:** `score([])` returns `[]`; `rerank` over an empty pool returns `[]`.
- **A/B friendly:** `rag_answer.answer(..., use_rerank=False)` can bypass this stage to compare against the raw MMR order.

# 4. How It Works

When invoked, this skill:

1. Verifies `sentence-transformers` is installed (it pulls in `torch`).
2. Writes `reranker.py` at the project root with the structure below.
3. Reminds the user that the first call downloads the model (~80 MB) and that `retriever.py` must already exist for the CLI mode to work.

**Per-call flow:**

```
query (string), candidates: List[Document]  (from retriever.retrieve)
   │
   ▼
_get_model()                 # lru_cache(1): load CrossEncoder once, lazily
   │
   ▼
pairs = [(query, p.page_content) for p in candidates]
   │
   ▼
model.predict(pairs)         # numpy array of relevance logits (CPU)
   │
   ▼
sort candidates by score, descending           (score())
   │
   ▼
take top_n; stamp doc.metadata["rerank_score"]  (rerank())
   │
   ▼
return top_n parents -> rag_answer -> ChatOpenAI
```

**Generated file template:**

```python
"""Cross-encoder re-ranker.

Sits between retrieval and answer generation. The retriever returns a
candidate pool of parent chunks ranked by MMR over child embeddings;
that ranking reflects *embedding* similarity, which is a fast but coarse
relevance signal. A cross-encoder re-scores each ``(query, chunk)`` pair
jointly -- the query and chunk attend to each other inside one
transformer pass -- which is a far stronger relevance signal than the
bi-encoder embeddings used at retrieval time.

Pipeline::

    retriever.retrieve(query, k=N)        # N candidate parents (MMR)
      |
      v
    rerank(query, candidates, top_n=2)    # cross-encoder re-scores
      |                                   # -> keep the 2 most relevant
      v
    rag_answer  -> ChatOpenAI

The model (``cross-encoder/ms-marco-MiniLM-L-6-v2``) runs locally on CPU.
It is downloaded from the HuggingFace hub on first use (~80 MB) and then
cached on disk. The loaded model is memoised for the process lifetime so
repeated queries (e.g. in the Streamlit app) do not reload it.

Run standalone to sanity-check the model::

    python reranker.py "your query here"
"""

from functools import lru_cache

# Cross-encoder trained on MS MARCO passage ranking. Outputs a single
# relevance logit per (query, passage) pair -- higher means more relevant.
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DEFAULT_TOP_N = 2     # chunks forwarded to the answer LLM
MAX_LENGTH = 512      # tokenizer truncation; parents can exceed this


@lru_cache(maxsize=1)
def _get_model():
    """Load (and memoise) the cross-encoder.

    Imported lazily so that merely importing this module does not pull in
    torch / sentence-transformers until a rerank is actually requested.
    """
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, max_length=MAX_LENGTH)


def score(query, parents):
    """Return ``[(parent, score), ...]`` sorted by descending relevance.

    Scores are the raw cross-encoder logits (unbounded; higher = more
    relevant). The input list is not mutated.
    """
    if not parents:
        return []

    model = _get_model()
    pairs = [(query, p.page_content) for p in parents]
    scores = model.predict(pairs)  # numpy array of floats

    ranked = sorted(
        zip(parents, (float(s) for s in scores)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return ranked


def rerank(query, parents, top_n=DEFAULT_TOP_N):
    """Re-rank ``parents`` against ``query`` and return the top ``top_n``.

    Each returned Document gets a ``rerank_score`` added to its metadata
    for downstream visibility (display, debugging). Returns the documents
    in descending relevance order.
    """
    ranked = score(query, parents)
    top = ranked[:top_n]

    result = []
    for doc, s in top:
        # Annotate for visibility; harmless if the doc is reused elsewhere.
        doc.metadata["rerank_score"] = s
        result.append(doc)
    return result


def _src(metadata):
    src = metadata.get("source", "?")
    if isinstance(src, str):
        return src.split("\\")[-1].split("/")[-1]
    return src


if __name__ == "__main__":
    import sys

    from retriever import retrieve

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:]).strip()
    else:
        query = input("Query: ").strip()
    if not query:
        print("No query provided.")
        sys.exit(1)

    candidates, _ = retrieve(query, k=6)
    print(f"\nQuery: {query}")
    print(f"Retrieved {len(candidates)} candidate parents; re-ranking...\n")

    ranked = score(query, candidates)
    for rank, (doc, s) in enumerate(ranked, 1):
        marker = "  <-- kept" if rank <= DEFAULT_TOP_N else ""
        print(f"  {rank}. score={s:7.3f}  {_src(doc.metadata)}{marker}")
```

**Run with:**
```powershell
python reranker.py "what did Tesla study"
python reranker.py                          # prompts on stdin
```

**Or import programmatically** (the way `rag_answer.py` uses it):
```python
from retriever import retrieve
from reranker import rerank

candidates, child_hits = retrieve(query, k=6)   # retrieve wide
parents = rerank(query, candidates, top_n=2)     # re-rank narrow
for p in parents:
    print(p.metadata["rerank_score"], p.metadata.get("h2"))
```

**Wiring into the answer step:**
```python
candidates, _ = retrieve(query, k=CANDIDATE_K)   # e.g. 6
parents = rerank(query, candidates, top_n=RERANK_TOP_N)  # e.g. 2
context = "\n\n---\n\n".join(p.page_content for p in parents)
# ... send context to ChatOpenAI ...
```

# 5. Edge Cases

| Case | Behavior |
|------|----------|
| Empty `parents` list | `score` / `rerank` return `[]` immediately — no model load, no error |
| First-ever call (model not cached) | ~80 MB download from HuggingFace hub; subsequent calls load from disk cache. Set `HF_HOME` to relocate the cache |
| No internet on first call | `CrossEncoder(...)` raises during download. Pre-download once on a connected machine, or vendor the model files |
| `top_n` larger than the candidate count | Returns all candidates (sorted); no padding, no error |
| Parent body longer than `MAX_LENGTH` tokens | Truncated by the tokenizer **for scoring only**. The full `page_content` is still what gets returned and sent to the LLM. Raise `MAX_LENGTH` (e.g. 1024) if your parents are large and the tail carries signal |
| Same Document object reused across calls | `rerank` mutates `doc.metadata["rerank_score"]` in place; the latest call's score wins. Harmless for display, but deep-copy first if you need per-call scores preserved |
| Ties in score | `sorted` is stable, so tied candidates keep their incoming (MMR) order |
| Scores are negative | Normal — cross-encoder logits are unbounded; only the *relative* order matters, not the sign |
| `sentence-transformers` not installed | `ImportError` on first `score`/`rerank` (lazy import), not at module import time |
| Running on GPU | `CrossEncoder` auto-detects CUDA if `torch` sees a GPU; pass `device="cuda"`/`"cpu"` to force |
| Query is empty string | `__main__` exits early with "No query provided."; programmatic callers get a (useless) ranking |
| HuggingFace rate-limit warning ("set HF_TOKEN") | Cosmetic on first download; set `HF_TOKEN` to silence and raise limits |

# 6. Advanced Configuration

**Swap in a stronger re-ranker.** MiniLM is fast but small. For higher quality:

```python
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"        # multilingual, strong
# or
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"   # bigger MS MARCO
```

Larger models are slower per pair; keep the candidate pool small (`k` in `retrieve`) so re-ranking stays cheap.

**Normalise scores to [0, 1]** if you want a probability-like signal for thresholding:

```python
import numpy as np
scores = 1 / (1 + np.exp(-model.predict(pairs)))   # sigmoid
```

**Drop low-confidence chunks** instead of always keeping `top_n`:

```python
def rerank(query, parents, top_n=DEFAULT_TOP_N, min_score=None):
    ranked = score(query, parents)
    if min_score is not None:
        ranked = [(d, s) for d, s in ranked if s >= min_score]
    top = ranked[:top_n]
    for doc, s in top:
        doc.metadata["rerank_score"] = s
    return [d for d, _ in top]
```

This lets the answerer say "no relevant context" when even the best chunk scores below threshold.

**Re-rank on a richer text than `page_content`.** If your parents carry a separate `chunk_summary` or you want to fold in the section header trail, build the pair text explicitly:

```python
def _pair_text(p):
    section = " > ".join(str(p.metadata[h]) for h in ("h1","h2","h3") if p.metadata.get(h))
    return f"{section}\n{p.page_content}"
pairs = [(query, _pair_text(p)) for p in parents]
```

**Use a hosted re-ranking API** (no local torch) — e.g. Cohere or Voyage:

```python
import cohere
co = cohere.Client()
def score(query, parents):
    if not parents:
        return []
    docs = [p.page_content for p in parents]
    res = co.rerank(model="rerank-english-v3.0", query=query, documents=docs, top_n=len(docs))
    return [(parents[r.index], r.relevance_score) for r in res.results]
```

Keep the `rerank()` wrapper identical so callers don't change.

**Batch / parallelism.** `CrossEncoder.predict` accepts `batch_size`:

```python
scores = model.predict(pairs, batch_size=32, show_progress_bar=False)
```

Raise `batch_size` on GPU; the default is fine for the small candidate pools (≤12) this pipeline produces.

**Required dependencies** (install in your venv):

```powershell
pip install sentence-transformers      # pulls in torch + transformers
```

No `.env` / API key is required for this stage — the model runs locally. (The surrounding `retriever.py` / `rag_answer.py` still need `OPENAI_API_KEY`.)
