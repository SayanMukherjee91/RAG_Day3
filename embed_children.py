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
    """Chroma metadata values must be str/int/float/bool. Drop everything
    else (None, lists, dicts) so the embed call doesn't reject the row."""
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
