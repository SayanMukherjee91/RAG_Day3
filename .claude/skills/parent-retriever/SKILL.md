---
name: parent-retriever
description: Generate a parent-document retriever script (retriever.py) that takes a query, runs MMR (Maximal Marginal Relevance) similarity search over the child-chunk embeddings in the Chroma testingsamples collection at chroma_db/, deduplicates the hits by parent_id, and resolves the top-K unique parent Documents from an InMemoryStore re-hydrated from parent_chunks.jsonl. Similarity search happens at the small (~500 token) child level for fine-grained matching; the returned chunks are the larger (<=1200 token) parents for richer context to the LLM. Vision-enriched image chunks are first-class retrieval units: an image child can be a hit and resolves to its own single-child parent, so figures/charts are retrieved just like text. Invoke when the user wants to scaffold the retrieval / query-time half of a parent-child RAG pipeline.
---

# 1. Skill Name

**parent-retriever** — scaffolds `retriever.py`, the query-time half of the parent-child RAG pipeline. Similarity search runs over the **child** embeddings (small, fine-grained matches via MMR for diversity); the returned chunks are the **parents** (larger, fuller context for the LLM). This is the standard "parent-document retriever" pattern.

The script is **content-agnostic**: it works identically whether children are text, table partials, or Vision-enriched image blocks. An image child (carrying `is_image`/`image_*` metadata) competes in the same MMR pool and, when it wins, resolves to its own single-child parent — so a query about a chart or figure surfaces that image's description/OCR/data just like prose. No image-specific code is required.

# 2. When to Use Skill

Use this skill when the user asks for any of the following:

- "Create a retriever for the Chroma store"
- "Build the query-side of my parent-child pipeline"
- "Search children, return parents"
- "MMR retriever that returns parent chunks"
- "Diversify retrieval results"
- "Scaffold the retrieval step on top of `embed_children.py`"

The user typically provides nothing — the script picks up the same defaults as `chunk-embedder` (`chroma_db/`, collection `testingsamples`, model `text-embedding-3-small`) and `parental-chunker` (`parent_chunks.jsonl`). All four locations are module-level constants for easy override.

# 3. Key Features

- **MMR (Maximal Marginal Relevance) similarity search** over the child embeddings — balances relevance and diversity so the returned chunks aren't near-duplicates of each other
- **Tunable MMR knobs** as module constants: `DEFAULT_K` (final unique parents), `DEFAULT_CHILDREN_K` (children fetched via MMR, oversampled for dedup headroom), `DEFAULT_FETCH_K` (candidate pool MMR diversifies from), `DEFAULT_LAMBDA` (0 = max diversity, 1 = pure relevance)
- **Search-on-children, return-parents:** child hits are looked up to find their `parent_id`, deduped preserving MMR-ranked order, then resolved to parent Documents — the canonical parent-document-retriever pattern
- **Multimodal-ready, no special-casing:** text, table, and image children share one collection and one MMR pool. An image hit resolves to its single-child image parent (whose body is the self-contained `[[IMAGE id=...]]` block); returned parents/children carry image metadata (`is_image`, `image_id`, `image_description`, `image_data`, `image_ocr_text`, …) so callers can flag, filter, or render figures distinctly
- **Parent store re-hydrated on every call** from `parent_chunks.jsonl` into a `langchain_core.stores.InMemoryStore` keyed by `parent_id`. No long-running server needed; survives process restarts because the JSONL is on disk
- **Returns `(parents, child_hits)`** so callers can introspect the underlying child matches alongside the parents — useful for debugging precision/recall
- **CLI + library both work:** `python retriever.py "query"` for one-shot use, `python retriever.py` (no arg) prompts on stdin, or `from retriever import retrieve` for programmatic invocation
- **Pretty-printed output** in `__main__`: per-parent header trail, source filename, child_count, parent_id, body, plus the MMR config that produced the result so you can reason about diversity
- **Fail-fast on missing API key:** raises a clear error if `OPENAI_API_KEY` is missing from `.env` (needed for embedding the query)
- **Fail-fast on missing `parent_chunks.jsonl`** with a clear hint pointing at `parentalchunking.py`
- **Same embedding model as `chunk-embedder`** by default (`text-embedding-3-small`) — switching the model in one place would force re-embedding both indices to keep dimensions consistent

# 4. How It Works

When invoked, this skill:

1. Verifies the same dependencies as `chunk-embedder` are installed (`langchain-chroma`, `chromadb`, `langchain-openai`, `python-dotenv`).
2. Writes `retriever.py` at the project root with the structure below.
3. Reminds the user that `OPENAI_API_KEY` must be set in `.env`, that `chroma_db/testingsamples` must already be populated (run `embed_children.py`), and that `parent_chunks.jsonl` must exist (run `parentalchunking.py`).

**Per-call flow:**

```
query (string)
   │
   ▼
OpenAIEmbeddings(text-embedding-3-small).embed_query
   │
   ▼
Chroma(persist_directory=chroma_db, collection=testingsamples)
   │
   ▼
vectorstore.max_marginal_relevance_search(
    query,
    k=children_k,         # children to return
    fetch_k=fetch_k,      # candidate pool to diversify from
    lambda_mult=lambda    # diversity vs relevance
)
   │
   ▼
List[Document] of CHILDREN (ordered by MMR)
   │
   ▼
walk in order; collect unique parent_ids (first occurrence wins)
   stop when we have K unique parent_ids
   │
   ▼
parent_store = InMemoryStore re-hydrated from parent_chunks.jsonl
   │
   ▼
parent_store.mget(ordered_parent_ids)
   │
   ▼
return (parents, child_hits)
```

**Generated file template:**

```python
"""Parent-document retriever using MMR over child embeddings.

Pipeline:
  1. Embed the query (OpenAI ``text-embedding-3-small``).
  2. MMR search over the ``testingsamples`` Chroma collection
     (children) at ``chroma_db/``.
  3. For each child hit, look up ``parent_id`` in its metadata.
  4. Dedup the ordered parent_id list (preserving MMR-ranked order).
  5. Resolve parent Documents from an ``InMemoryStore`` re-hydrated
     from ``parent_chunks.jsonl``.
  6. Return the top-``k`` unique parents.

Run with::

    python retriever.py "your query here"
    python retriever.py                       # prompts for input

Or import programmatically::

    from retriever import retrieve
    parents, children = retrieve("alternating current vs direct current", k=3)
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore
from langchain_openai import OpenAIEmbeddings

load_dotenv()

ROOT = Path(__file__).resolve().parent
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "testingsamples"
EMBEDDING_MODEL = "text-embedding-3-small"
PARENT_JSONL = ROOT / "parent_chunks.jsonl"

DEFAULT_K = 3                # unique parents to return
DEFAULT_CHILDREN_K = 12      # children fetched via MMR (oversample for dedup)
DEFAULT_FETCH_K = 40         # candidate pool MMR diversifies from
DEFAULT_LAMBDA = 0.5         # MMR diversity (0 = max diversity, 1 = pure similarity)


def _load_parent_store(path):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python parentalchunking.py` first."
        )
    parents = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            pid = row.get("parent_id") or row["metadata"].get("parent_id")
            if not pid:
                continue
            parents[pid] = Document(
                page_content=row["page_content"],
                metadata=row["metadata"],
            )
    store = InMemoryStore()
    store.mset(list(parents.items()))
    return store


def _vectorstore():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing or unset in .env -- required for query embedding."
        )
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(CHROMA_DIR),
    )


def retrieve(
    query,
    k=DEFAULT_K,
    children_k=DEFAULT_CHILDREN_K,
    fetch_k=DEFAULT_FETCH_K,
    lambda_mult=DEFAULT_LAMBDA,
):
    """Return the top-``k`` unique parent Documents for ``query``.

    MMR runs over the child collection; results are deduplicated by
    ``parent_id`` (first occurrence wins). Returns
    ``(parents, child_hits)`` for debugging visibility.
    """
    vs = _vectorstore()
    parent_store = _load_parent_store(PARENT_JSONL)

    child_hits = vs.max_marginal_relevance_search(
        query,
        k=children_k,
        fetch_k=fetch_k,
        lambda_mult=lambda_mult,
    )

    ordered_parent_ids = []
    seen = set()
    for child in child_hits:
        pid = child.metadata.get("parent_id")
        if pid and pid not in seen:
            ordered_parent_ids.append(pid)
            seen.add(pid)
            if len(ordered_parent_ids) >= k:
                break

    fetched = parent_store.mget(ordered_parent_ids)
    parents = [p for p in fetched if p is not None]
    return parents, child_hits


def _format_section(metadata):
    return " > ".join(
        str(metadata[h]) for h in ("h1", "h2", "h3", "h4", "h5", "h6")
        if metadata.get(h)
    )


def _print_result(query, parents, child_hits):
    print(f"\nQuery: {query}\n")
    print(f"Retrieved {len(child_hits)} children via MMR "
          f"(children_k={DEFAULT_CHILDREN_K}, fetch_k={DEFAULT_FETCH_K}, "
          f"lambda_mult={DEFAULT_LAMBDA})")
    print(f"Returning top {len(parents)} unique parent chunks:\n")

    for i, p in enumerate(parents, 1):
        src = p.metadata.get("source", "?")
        if isinstance(src, str):
            src = src.split("\\")[-1].split("/")[-1]
        section = _format_section(p.metadata)
        print(f"=========== Parent {i} ===========")
        print(f"parent_id : {p.metadata.get('parent_id')}")
        print(f"source    : {src}")
        if section:
            print(f"section   : {section}")
        print(f"children  : {p.metadata.get('child_count', '?')}")
        print(f"length    : {len(p.page_content)} chars")
        print(p.page_content)
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:]).strip()
    else:
        query = input("Query: ").strip()
    if not query:
        print("No query provided.")
        sys.exit(1)

    parents, child_hits = retrieve(query)
    _print_result(query, parents, child_hits)
```

**Run with:**
```powershell
python retriever.py "what did Tesla study"
python retriever.py                          # prompts on stdin
```

**Or import programmatically:**
```python
from retriever import retrieve
parents, child_hits = retrieve("alternating current vs direct current", k=3)
for p in parents:
    print(p.metadata["parent_id"], p.metadata.get("h2"))
```

**Feeding parents to an LLM:**
```python
from openai import OpenAI
client = OpenAI()

parents, _ = retrieve(query, k=3)
context = "\n\n---\n\n".join(p.page_content for p in parents)
resp = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "Answer using only the provided context."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ],
)
```

# 5. Edge Cases

| Case | Behavior |
|------|----------|
| `OPENAI_API_KEY` missing or placeholder | `RuntimeError` before any retrieval |
| `parent_chunks.jsonl` missing | `FileNotFoundError` pointing at `parentalchunking.py` |
| `chroma_db/` missing or empty `testingsamples` collection | `max_marginal_relevance_search` returns `[]` → no children → no parents → empty list |
| Embedding model in Chroma collection doesn't match `EMBEDDING_MODEL` | Dimension mismatch error from Chroma. Delete `chroma_db/`, re-run `embed_children.py` |
| Child hit's `parent_id` not in `parent_chunks.jsonl` (stale JSONL) | That child is silently dropped during `mget`. If all hits drop, returns `[]` |
| Fewer than `k` unique parents in the children pool | Returns whatever was found — could be 0, 1, or 2 instead of 3. Increase `DEFAULT_CHILDREN_K` / `DEFAULT_FETCH_K` to oversample more |
| Multiple children sharing the same `parent_id` (common for sub-chunked parents) | Only the first occurrence in MMR order survives dedup; later occurrences are skipped — those children's signal still counts toward MMR diversity selection |
| An image child is a top MMR hit | Resolves to its own single-child parent (`child_count=1`, `is_image=True`); the returned parent body is the `[[IMAGE id=...]]` block with Description / Context / Purpose / Data / OCR / Key Insights — ready to hand to the LLM |
| Query targets a figure/chart but the value lives only in the chart | Retrieved iff the image chunk's Vision text (description/data table/OCR) embeds near the query. Ensure the image was enriched with a structured `Data:` table at chunk time; otherwise dense-only retrieval may miss numeric lookups |
| Mix of text and image parents in the top-K | Returned in MMR-ranked order with no type preference; use a metadata filter (see Advanced Configuration) if you want image-only or text-only results |
| `lambda_mult=1.0` | MMR degenerates to pure similarity; results may be near-duplicates if children cluster |
| `lambda_mult=0.0` | Pure diversity; results may include weakly-related chunks. `0.5` is a sensible default |
| Query is empty string | `embed_query("")` may return an embedding, but the search will be useless; `__main__` exits early with "No query provided." |
| Query has trailing whitespace / mixed quotes | Stripped via `.strip()` in `__main__`; programmatic callers responsible for normalisation |
| `children_k > fetch_k` | `fetch_k` is the candidate pool — must be `>= children_k`. Increase `DEFAULT_FETCH_K` if you raise `DEFAULT_CHILDREN_K` |
| Parent body contains very long table enrichment | Returned as-is; the LLM consuming the result must handle long context (parents target ≤1200 tok, so this is bounded) |
| Network / rate-limit error on `embed_query` | `OpenAIEmbeddings.embed_query` raises; wrap the `retrieve` call in try/except for graceful degradation |
| Re-running with the same query | Deterministic given identical Chroma state + identical MMR params. MMR's heuristic does NOT introduce randomness |

# 6. Advanced Configuration

**Switch to pure similarity (no MMR).** Replace the search call:

```python
child_hits = vs.similarity_search(query, k=children_k)
```

Useful if your corpus is small or already topically homogeneous (no diversity needed).

**Switch to similarity with score threshold.** Filter low-confidence hits:

```python
child_hits_scored = vs.similarity_search_with_relevance_scores(query, k=children_k)
child_hits = [d for d, s in child_hits_scored if s >= 0.6]
```

**Tune K and MMR parameters per call:**

```python
parents, _ = retrieve(query, k=5, children_k=20, fetch_k=80, lambda_mult=0.3)
```

Higher `fetch_k` improves MMR diversity at the cost of more embedding comparisons (cheap, all local). Higher `children_k` increases the chance of hitting K unique parents when children cluster.

**Pre-filter children by metadata** (e.g. only chunks from a given source file or section):

```python
child_hits = vs.max_marginal_relevance_search(
    query, k=children_k, fetch_k=fetch_k, lambda_mult=lambda_mult,
    filter={"source": r"C:\path\to\nikola_tesla_biography.pdf"},
)
```

Chroma supports `$eq`, `$ne`, `$in`, `$nin`, `$and`, `$or` in the filter dict.

**Filter by chunk type (image vs text).** Image children carry `is_image=True`; use it to scope retrieval:

```python
# Only image chunks (figure/chart search)
child_hits = vs.max_marginal_relevance_search(query, k=children_k, fetch_k=fetch_k,
                                               filter={"is_image": True})

# Exclude images (text-only retrieval)
child_hits = vs.max_marginal_relevance_search(query, k=children_k, fetch_k=fetch_k,
                                               filter={"is_image": {"$ne": True}})
```

A small router (e.g. "does the query mention a chart/figure/diagram?") can flip between these to bias retrieval toward or away from images.

**Use LangChain's `MultiVectorRetriever` directly** (gives you LCEL compatibility, callbacks, etc.):

```python
from langchain.retrievers import MultiVectorRetriever
from langchain.retrievers.multi_vector import SearchType

retriever = MultiVectorRetriever(
    vectorstore=vectorstore,
    docstore=parent_store,
    id_key="parent_id",
    search_type=SearchType.mmr,
    search_kwargs={"k": 12, "fetch_k": 40, "lambda_mult": 0.5},
)
parents = retriever.invoke(query)   # returns dedup'd parents directly
```

The custom `retrieve()` in the generated script does the same thing but exposes both child hits and parents so you can inspect what matched.

**Hybrid retrieval (BM25 + MMR-dense).** Combine sparse and dense:

```python
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

# Build BM25 over the children's page_content
bm25 = BM25Retriever.from_documents([
    Document(page_content=d, metadata=m) for d, m in zip(child_docs, child_metas)
])
bm25.k = 12
dense = vs.as_retriever(search_type="mmr",
                        search_kwargs={"k": 12, "fetch_k": 40, "lambda_mult": 0.5})
hybrid = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.4, 0.6])
child_hits = hybrid.invoke(query)
```

Then apply the parent dedup + lookup as before.

**Persist the parent store** instead of rebuilding it on every call. Useful if `parent_chunks.jsonl` is large. Wrap a `LocalFileStore` in `create_kv_docstore`:

```python
from langchain.storage import LocalFileStore, create_kv_docstore
parent_store = create_kv_docstore(LocalFileStore("./parent_kvstore"))
# populate once after build_parent_and_child_chunks:
parent_store.mset([(p.metadata["parent_id"], p) for p in parents])
```

The `mget` interface is identical.

**Re-rank top parents with a cross-encoder.** After dedup, score parent bodies against the query using a stronger model:

```python
from sentence_transformers import CrossEncoder
ce = CrossEncoder("BAAI/bge-reranker-v2-m3")
pairs = [(query, p.page_content) for p in parents]
scores = ce.predict(pairs)
parents = [p for _, p in sorted(zip(scores, parents), key=lambda t: -t[0])]
```

In this project that step already exists as `reranker.py` (scaffolded by the **cross-encoder-reranker** skill). The typical wiring retrieves a wider candidate pool, then narrows it:

```python
from reranker import rerank
candidates, _ = retrieve(query, k=6)          # retrieve wide
parents = rerank(query, candidates, top_n=2)   # cross-encoder narrows
```

Cross-encoder re-ranking is especially useful for image chunks: the dense bi-encoder may rank a figure's description loosely, but the cross-encoder re-scores the full image block (OCR + data table included) jointly against the query, often promoting the right figure to the top.

**Stream the response to the LLM.** With parents in hand, send them as context to your model of choice (OpenAI, Anthropic, Voyage AI). The parents already include their own `[Context]` preamble describing what each chunk is about, which most LLMs use effectively without further prompt engineering.

**Required dependencies** (install in your venv):

```powershell
pip install langchain langchain-core langchain-openai langchain-chroma chromadb
pip install python-dotenv
```

**`.env` setup** — file at project root:

```
OPENAI_API_KEY=sk-...your-key-here...
```

Ensure `.env` is in `.gitignore` before committing.
