"""Ingestion pipeline that connects to a local folder, identifies each
file's type by extension, and loads its content into LangChain
``Document`` objects using the appropriate framework
(TextLoader, CSVLoader, PDFMinerLoader, UnstructuredWordDocumentLoader).

State tracking:
    A JSON sidecar (``.directory_loader_state.json``) next to this
    script records the (size, mtime) signature of every file
    previously loaded, keyed by absolute folder path. On each call,
    only files whose signature is missing or has changed since the
    last successful load are re-processed. Pass ``force_reload=True``
    to bypass the cache and load everything.
"""

import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    CSVLoader,
    PDFMinerLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)

from image_extractor import IMAGE_FILE_SUFFIXES
from image_pipeline import has_image_support, prepare_text_with_images

LOADER_REGISTRY = {
    ".txt": lambda p: TextLoader(p, encoding="utf-8"),
    ".csv": lambda p: CSVLoader(p, encoding="utf-8"),
    ".pdf": lambda p: PDFMinerLoader(p),
    ".docx": lambda p: UnstructuredWordDocumentLoader(p),
    ".doc": lambda p: UnstructuredWordDocumentLoader(p),
}

# Extensions whose images we extract + Vision-enrich before chunking.
IMAGE_AWARE_SUFFIXES = {".pdf", ".docx", ".doc"} | IMAGE_FILE_SUFFIXES

STATE_FILE = Path(__file__).resolve().parent / ".directory_loader_state.json"


def _loader_for(file_path: Path):
    suffix = file_path.suffix.lower()
    factory = LOADER_REGISTRY.get(suffix)
    if factory is None:
        return None
    return factory(str(file_path))


def _is_supported(file_path: Path):
    suffix = file_path.suffix.lower()
    return suffix in LOADER_REGISTRY or suffix in IMAGE_FILE_SUFFIXES


def _load_file(file_path: Path, vision_llm=None):
    """Load one file into Document(s).

    Image-aware types (.pdf/.docx/.doc and image files) are first run
    through the detect -> extract -> Vision-enrich pipeline. If images are
    found, their markers are replaced by self-contained image blocks and a
    single Document carrying the enriched text is returned. If no images
    are found, .pdf/.docx fall back to their normal text loader; standalone
    image files with nothing extractable are skipped (empty list)."""
    suffix = file_path.suffix.lower()

    if suffix in IMAGE_AWARE_SUFFIXES and has_image_support(str(file_path)):
        prepared = prepare_text_with_images(str(file_path), vision_llm=vision_llm)
        if prepared is not None:
            text, image_meta = prepared
            metadata = {
                "source": str(file_path),
                "has_images": image_meta["image_count"] > 0,
                "image_count": image_meta["image_count"],
                "image_ids": image_meta["image_ids"],
            }
            return [Document(page_content=text, metadata=metadata)]
        if suffix in IMAGE_FILE_SUFFIXES:
            # An image file with no extractable image -> nothing to load.
            return []

    loader = _loader_for(file_path)
    if loader is None:
        return []
    return loader.load()


def _build_vision_llm():
    """Construct the Vision LLM once for a load pass. Returns ``None`` if no
    API key is configured -- image enrichment then surfaces its own error
    only when an image is actually encountered."""
    import os

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        return None
    from langchain_openai import ChatOpenAI
    from vision_enrichment import VISION_MODEL
    return ChatOpenAI(model=VISION_MODEL, temperature=0)


def _load_state():
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _file_signature(path: Path):
    st = path.stat()
    return {"size": st.st_size, "mtime": st.st_mtime}


def load_directory(folder_path: str, recursive: bool = True, force_reload: bool = False):
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder_path}")

    state = {} if force_reload else _load_state()
    folder_key = str(folder.resolve())
    seen = state.get(folder_key, {})

    pattern = "**/*" if recursive else "*"
    new_docs = []
    updated_seen = {}
    n_new = 0
    n_updated = 0
    n_unchanged = 0
    n_failed = 0

    # Build the Vision LLM once and reuse it across every image-aware file.
    vision_llm = _build_vision_llm()

    for file_path in folder.glob(pattern):
        if not file_path.is_file():
            continue
        if file_path.resolve() == STATE_FILE:
            continue

        if not _is_supported(file_path):
            print(f"[SKIP]   {file_path.name} (unsupported: {file_path.suffix})")
            continue

        abs_path = str(file_path.resolve())
        sig = _file_signature(file_path)
        prev_sig = seen.get(abs_path)
        is_new = prev_sig is None
        is_changed = (
            prev_sig is not None
            and (prev_sig.get("size") != sig["size"]
                 or prev_sig.get("mtime") != sig["mtime"])
        )

        if not (is_new or is_changed):
            n_unchanged += 1
            updated_seen[abs_path] = sig
            print(f"[CACHE]  {file_path.name} unchanged -- skipping")
            continue

        tag = "NEW    " if is_new else "UPDATED"
        try:
            docs = _load_file(file_path, vision_llm=vision_llm)
            new_docs.extend(docs)
            updated_seen[abs_path] = sig
            if is_new:
                n_new += 1
            else:
                n_updated += 1
            n_imgs = sum(d.metadata.get("image_count", 0) for d in docs)
            extra = f", {n_imgs} image(s) enriched" if n_imgs else ""
            print(f"[{tag}] {file_path.name} -> {len(docs)} doc(s){extra}")
        except Exception as e:
            n_failed += 1
            # Preserve prior signature so the next run still flags it as changed and retries.
            if prev_sig is not None:
                updated_seen[abs_path] = prev_sig
            print(f"[FAIL]   {file_path.name}: {e}")

    state[folder_key] = updated_seen
    _save_state(state)

    print(f"\nSummary: {n_new} new, {n_updated} updated, {n_unchanged} unchanged, {n_failed} failed")
    return new_docs


if __name__ == "__main__":
    folder = r"C:\Users\mukhe\OneDrive\Desktop\Books"
    docs = load_directory(folder)
    print(f"\nNewly loaded documents: {len(docs)}\n")

    for i, doc in enumerate(docs):
        print(f"=========== Document {i + 1} ===========")
        print(f"Metadata: {doc.metadata}")
        print(f"Content:\n{doc.page_content}")
        print()
