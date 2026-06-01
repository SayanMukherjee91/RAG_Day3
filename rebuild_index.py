"""One-shot clean rebuild of the whole index.

Force-reloads the source folder, re-chunks (with the improved image/Vision
enrichment), drops the stale Chroma collection entirely (so duplicate
image vectors from earlier runs are removed), and re-embeds the fresh
children. Prints a verification summary at the end.
"""
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from directory_loader import load_directory
from parentalchunking import build_parent_and_child_chunks, save_chunks_to_jsonl
from embed_children import embed_children, COLLECTION, CHROMA_DIR, EMBEDDING_MODEL
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

FOLDER = r"C:\Users\mukhe\OneDrive\Desktop\Books"


def log(msg):
    print(msg, flush=True)


def main():
    log("[1/4] Loading source folder (force reload)...")
    docs = load_directory(FOLDER, force_reload=True)
    log(f"      loaded {len(docs)} document(s)")

    log("[2/4] Chunking (parent/child + image Vision enrichment)...")
    _, parents, children = build_parent_and_child_chunks(docs)
    save_chunks_to_jsonl(parents, children)
    n_img = sum(1 for c in children if c.metadata.get("is_image"))
    log(f"      parents={len(parents)} children={len(children)} image_children={n_img}")

    log("[3/4] Dropping stale Chroma collection...")
    Chroma(
        collection_name=COLLECTION,
        embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(CHROMA_DIR),
    ).delete_collection()
    log("      dropped")

    log("[4/4] Embedding fresh children...")
    vs = embed_children(reset=False)
    total = len(vs.get()["ids"])
    log(f"      collection now has {total} vectors")

    log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        log("REBUILD FAILED: " + repr(e))
        traceback.print_exc()
        sys.exit(1)
