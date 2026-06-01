---
name: chunk-embedder
description: Generate an embedding script (embed_children.py) that reads child chunks from child_chunks.jsonl, embeds them with OpenAI text-embedding-3-small (1536-dim), and persists them into a Chroma collection at ./chroma_db/. Each row's chunk_id is used as the Chroma document ID so re-runs are idempotent (already-embedded children are skipped). Each child's parent_id back-pointer is preserved in metadata so a downstream MultiVectorRetriever can do the parent-document-retriever lookup. Invoke when the user wants to scaffold the embedding + persistence step of a parent-child RAG pipeline.
---

# 1. Skill Name

**chunk-embedder** — scaffolds `embed_children.py`, the embedding + persistence stage of the parent-child RAG pipeline. It reads `child_chunks.jsonl` produced by the `parental-chunker` skill, embeds each child with OpenAI `text-embedding-3-small`, and writes the vectors into a Chroma collection at `./chroma_db/` keyed by the child's `chunk_id`. The companion parent store (produced by the same chunker) is kept separately so a `MultiVectorRetriever` can fan out from child hits to their parent documents at retrieval time.

# 2. When to Use Skill

Use this skill when the user asks for any of the following:

- "Embed the children into Chroma"
- "Index the child_chunks.jsonl into a vector store"
- "Build the embedding step for my parent-child retriever"
- "Create / populate the testingsamples Chroma collection"
- "Persist embeddings under chroma_db/"
- "Scaffold the retriever-side embedding script"

The user typically provides nothing — sensible defaults are baked into the script (`child_chunks.jsonl`, `./chroma_db/`, collection `testingsamples`, model `text-embedding-3-small`). All four are exposed as module-level constants for easy editing.

# 3. Key Features

- **Reads `child_chunks.jsonl` row by row** — the JSONL format the `parental-chunker` skill writes, with `chunk_id`, `parent_id`, `page_content`, and `metadata` per line
- **OpenAI `text-embedding-3-small` by default** — 1536-dim, modern, cheap, no local model download
- **Idempotent re-runs:** uses each child's `chunk_id` as the Chroma document ID; on re-run, already-embedded IDs are detected via `vectorstore.get(ids=...)` and skipped, so only net-new children are sent to the embedding API
- **Optional `reset=True` mode:** deletes existing entries with matching IDs before re-embedding (useful when re-chunking the same source with different parameters)
- **Metadata sanitization:** Chroma metadata only accepts `str`/`int`/`float`/`bool`. The script drops `None` values and JSON-encodes any list/dict it encounters, so table-related metadata (`table_numbers`, often missing on some children) and image-related metadata (`image_ids` list, plus scalar `is_image`/`image_id`/`image_description`/`image_data`/`image_ocr_text`/… carried by image chunks) never crash the insert
- **`parent_id` preserved on every child:** untouched in metadata so a downstream `MultiVectorRetriever` (with the rebuilt parent store as docstore) can do parent-document lookup directly
- **Persistent Chroma store:** uses `langchain_chroma.Chroma` with `persist_directory=./chroma_db/`. State survives process restarts; the SQLite + HNSW segment files are all `chroma_db/` needs to back up
- **Configurable via module-level constants:** `CHILD_JSONL`, `CHROMA_DIR`, `COLLECTION`, `EMBEDDING_MODEL`
- **Fail-fast on missing API key:** raises a clear error if `OPENAI_API_KEY` is missing from `.env`
- **Fail-fast on missing JSONL:** clear error pointing at the parent-chunker script if `child_chunks.jsonl` doesn't exist

# 4. How It Works

When invoked, this skill:

1. Verifies `langchain-chroma`, `chromadb`, `langchain-openai`, and `python-dotenv` are installed (instruct the user to `pip install langchain-chroma chromadb` if not).
2. Writes `embed_children.py` at the project root with the structure below.
3. Reminds the user that `OPENAI_API_KEY` must be set in `.env`.
4. Optionally pre-creates the Chroma persistent store with the target collection (so the folder exists with an empty SQLite even before the first embed run).

**Per-run flow:**

```
.env (OPENAI_API_KEY)
  │
  ▼
embed_children(reset=False)
  │
  ├── _load_children(CHILD_JSONL)
  │     │   reads child_chunks.jsonl line by line
  │     │   sanitises metadata (drop None, JSON-encode non-scalars)
  │     ▼
  │   docs[],  ids[]  (chunk_id per row)
  │
  ├── OpenAIEmbeddings(model="text-embedding-3-small")
  │
  ├── Chroma(collection_name="testingsamples",
  │          embedding_function=embeddings,
  │          persist_directory="./chroma_db")
  │
  ├── existing = vectorstore.get(ids=ids)
  │     │
  │     ├── reset=True  -> delete matching IDs, embed all
  │     ├── all already in -> early return, nothing to do
  │     └── otherwise   -> embed only the missing subset
  │
  ├── vectorstore.add_documents(docs, ids=ids)
  │
  ▼
prints collection total; returns the Chroma vectorstore handle
```

**Generated file template:**

```python
"""Embed child chunks from ``child_chunks.jsonl`` into the Chroma
``testingsamples`` collection persisted under ``chroma_db/`` using
OpenAI ``text-embedding-3-small`` embeddings (1536-dim).

Run after ``python parentalchunking.py`` has produced
``child_chunks.jsonl``. Each row's ``chunk_id`` is used as the Chroma
document ID, so re-runs are idempotent: already-embedded children are
skipped by default. Pass ``reset=True`` to delete and re-embed.

The parent ``InMemoryStore`` lives in process memory only -- when
retrieving, rebuild it by re-running ``build_parent_and_child_chunks``
or by loading ``parent_chunks.jsonl`` separately. Children carry
``parent_id`` in metadata so retrieval can be wired into a
``MultiVectorRetriever`` against the rebuilt parent store.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

load_dotenv()

ROOT = Path(__file__).resolve().parent
CHILD_JSONL = ROOT / "child_chunks.jsonl"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "testingsamples"
EMBEDDING_MODEL = "text-embedding-3-small"

_ALLOWED_META_TYPES = (str, int, float, bool)


def _clean_metadata(meta):
    """Chroma metadata values must be str/int/float/bool. Drop None;
    JSON-encode any list/dict so the embed call doesn't reject the row."""
    out = {}
    for k, v in meta.items():
        if v is None:
            continue
        if isinstance(v, _ALLOWED_META_TYPES):
            out[k] = v
        else:
            out[k] = json.dumps(v, ensure_ascii=False)
    return out


def _load_children(path):
    docs, ids = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            chunk_id = row.get("chunk_id") or row["metadata"].get("chunk_id")
            if not chunk_id:
                raise ValueError(f"Row missing chunk_id: {row.get('chunk_index')}")
            docs.append(Document(
                page_content=row["page_content"],
                metadata=_clean_metadata(row["metadata"]),
            ))
            ids.append(chunk_id)
    return docs, ids


def embed_children(reset=False):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing or unset in .env -- required for embeddings."
        )
    if not CHILD_JSONL.exists():
        raise FileNotFoundError(
            f"{CHILD_JSONL} not found. Run `python parentalchunking.py` first."
        )

    docs, ids = _load_children(CHILD_JSONL)
    print(f"Loaded {len(docs)} child chunks from {CHILD_JSONL.name}")

    print(f"Embedding model: {EMBEDDING_MODEL}")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    existing = vectorstore.get(ids=ids)
    already_in = set(existing.get("ids", []))

    if reset and already_in:
        vectorstore.delete(ids=list(already_in))
        print(f"Reset: deleted {len(already_in)} existing entries")
    elif already_in:
        pairs = [(d, i) for d, i in zip(docs, ids) if i not in already_in]
        if not pairs:
            print(f"All {len(ids)} children already embedded; nothing to add.")
            total = vectorstore.get()["ids"]
            print(f"Collection '{COLLECTION}' total: {len(total)}")
            return vectorstore
        docs = [p[0] for p in pairs]
        ids = [p[1] for p in pairs]
        print(f"Skipping {len(already_in)} already-embedded; adding {len(docs)} new")

    vectorstore.add_documents(docs, ids=ids)
    total = vectorstore.get()["ids"]
    print(f"Embedded {len(docs)} children into '{COLLECTION}' at {CHROMA_DIR}")
    print(f"Collection '{COLLECTION}' total: {len(total)}")
    return vectorstore


if __name__ == "__main__":
    embed_children(reset=False)
```

**Run with:**
```powershell
python embed_children.py
```

**Or import programmatically:**
```python
from embed_children import embed_children
vectorstore = embed_children(reset=False)    # incremental
# or: embed_children(reset=True)             # full re-embed
```

**Downstream retrieval (parent-document-retriever pattern):**
```python
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.retrievers import MultiVectorRetriever
from parentalchunking import build_parent_and_child_chunks
from directory_loader import load_directory

# Re-hydrate parents (the InMemoryStore is process-scoped; rebuild on retrieval start)
docs = load_directory(folder, force_reload=True)
parent_store, _, _ = build_parent_and_child_chunks(docs)

vectorstore = Chroma(
    collection_name="testingsamples",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory=r"./chroma_db",
)
retriever = MultiVectorRetriever(
    vectorstore=vectorstore,
    docstore=parent_store,
    id_key="parent_id",
)
parents_for_query = retriever.invoke("alternating current vs direct current")
```

# 5. Edge Cases

| Case | Behavior |
|------|----------|
| `OPENAI_API_KEY` missing or placeholder | Raises `RuntimeError` before any work |
| `child_chunks.jsonl` missing | Raises `FileNotFoundError` pointing at `parentalchunking.py` |
| Row missing `chunk_id` (top-level and in metadata) | Raises `ValueError` with the `chunk_index` for diagnosis |
| First run on an empty collection | All children embedded; `Collection 'testingsamples' total` matches input count |
| Second run with no new children | Every ID already present → "All N children already embedded; nothing to add." → no API call, no insert |
| Re-run after adding new files via `directory-loader` + `parental-chunker` | New `chunk_id`s detected as missing; only the delta is embedded (API cost grows linearly with new content only) |
| Re-run with `reset=True` | Matching IDs deleted, then all input re-embedded — useful for changing the embedding model or metadata schema (note: switching models on an existing collection causes a dimension mismatch — see *Advanced Configuration*) |
| Metadata contains `None` | Silently dropped (Chroma rejects `None`) |
| Metadata contains a list or dict (e.g. `table_numbers`, `image_ids`) | JSON-encoded to a string before insert; can be re-parsed by callers |
| Image chunk row (`is_image=True`, with `image_description` / `image_data` / `image_ocr_text` / etc.) | Embedded like any other child — the image block text is its `page_content`; scalar image fields stored as metadata; `image_ids` list JSON-encoded. No special handling required |
| Switching embedding models on a non-empty collection | Dimension mismatch — Chroma raises on `add_documents`. Either delete `chroma_db/` and re-embed, or use a new collection name |
| Empty `child_chunks.jsonl` | `Loaded 0 child chunks`; no API call; no insert; collection unchanged |
| Chroma `persist_directory` doesn't exist | `Chroma(...)` creates it automatically (sqlite + segment dir) |
| Concurrent runs on the same `chroma_db/` | SQLite locking — last writer wins; safest to serialize runs |
| OpenAI rate limit / network error mid-batch | `add_documents` raises; partially-embedded rows remain in the collection; re-running picks up only the still-missing rows |
| `child_chunks.jsonl` rows reordered between runs | Order in Chroma is irrelevant; IDs (not positions) drive idempotency |

# 6. Advanced Configuration

**Switch to a different OpenAI embedding model.** Edit `EMBEDDING_MODEL`:

```python
EMBEDDING_MODEL = "text-embedding-3-large"   # 3072-dim, higher quality
EMBEDDING_MODEL = "text-embedding-ada-002"   # 1536-dim, legacy
```

If you switch on an existing collection, the new dimensionality won't match the stored vectors. Either:
- Delete the collection: `chromadb.PersistentClient(path=CHROMA_DIR).delete_collection(COLLECTION)`
- Or use a new collection name and keep both side by side.

**Use a local / open-source embedding model** (e.g. BGE, E5, GTE). Replace `OpenAIEmbeddings` with `HuggingFaceEmbeddings`:

```python
# pip install langchain-huggingface sentence-transformers
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",        # 1024-dim, multilingual, long context
    model_kwargs={"device": "cpu"},  # or "cuda"
    encode_kwargs={"normalize_embeddings": True},
)
```

The rest of the pipeline (Chroma + IDs + metadata) is identical. First run downloads weights (~2.3 GB for bge-m3) into `~/.cache/huggingface/`.

**Use Anthropic embeddings** via Voyage AI (Anthropic's recommended embedding partner):

```python
# pip install langchain-voyageai
from langchain_voyageai import VoyageAIEmbeddings
embeddings = VoyageAIEmbeddings(model="voyage-3", voyage_api_key=os.getenv("VOYAGE_API_KEY"))
```

**Change the collection name** (e.g. one collection per source domain):

```python
COLLECTION = "prod_documents"
```

**Move the persist directory.** Edit `CHROMA_DIR`:

```python
CHROMA_DIR = Path(r"D:\rag\stores\testingsamples")
```

`chroma_db/` contents are SQLite + binary segment files — safe to copy/back up as a directory tree.

**Read from a different input JSONL.** If you have multiple chunk sources or have renamed the file:

```python
CHILD_JSONL = ROOT / "v2_child_chunks.jsonl"
```

**Embed in parallel batches.** Default `add_documents` already batches under the hood for OpenAI, but for very large corpora you can pre-chunk by source:

```python
from itertools import islice
def batches(seq, n):
    it = iter(seq); b = list(islice(it, n))
    while b:
        yield b; b = list(islice(it, n))
for batch in batches(list(zip(docs, ids)), 256):
    vectorstore.add_documents([d for d,_ in batch], ids=[i for _,i in batch])
```

**Keep parent docs in Chroma too** (not just the InMemoryStore). Create a separate `parent_chunks` collection and embed parents the same way — useful when you want a fallback semantic search at the parent level. Keep the parent store too for the child→parent lookup.

```python
from langchain_chroma import Chroma
parent_vs = Chroma(collection_name="testingsamples_parents",
                    embedding_function=embeddings,
                    persist_directory=str(CHROMA_DIR))
parent_docs, parent_ids = _load_parents(ROOT / "parent_chunks.jsonl")
parent_vs.add_documents(parent_docs, ids=parent_ids)
```

**Hybrid (BM25 + dense) retrieval.** Wrap Chroma with `EnsembleRetriever`:

```python
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
bm25 = BM25Retriever.from_documents(docs); bm25.k = 4
dense = vectorstore.as_retriever(search_kwargs={"k": 4})
retriever = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.4, 0.6])
```

**Required dependencies** (install in your venv):

```powershell
pip install langchain langchain-core langchain-openai langchain-chroma chromadb
pip install python-dotenv
```

**`.env` setup** — file at project root:

```
OPENAI_API_KEY=sk-...your-key-here...
```

Ensure `.env` is in `.gitignore` before committing. The `chroma_db/` directory contains your embeddings and is usually NOT committed (regenerable from `child_chunks.jsonl`); add it to `.gitignore` too.
