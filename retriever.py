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
