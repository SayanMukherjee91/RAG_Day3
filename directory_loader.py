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

from langchain_community.document_loaders import (
    CSVLoader,
    PDFMinerLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)

LOADER_REGISTRY = {
    ".txt": lambda p: TextLoader(p, encoding="utf-8"),
    ".csv": lambda p: CSVLoader(p, encoding="utf-8"),
    ".pdf": lambda p: PDFMinerLoader(p),
    ".docx": lambda p: UnstructuredWordDocumentLoader(p),
    ".doc": lambda p: UnstructuredWordDocumentLoader(p),
}

STATE_FILE = Path(__file__).resolve().parent / ".directory_loader_state.json"


def _loader_for(file_path: Path):
    suffix = file_path.suffix.lower()
    factory = LOADER_REGISTRY.get(suffix)
    if factory is None:
        return None
    return factory(str(file_path))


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

    for file_path in folder.glob(pattern):
        if not file_path.is_file():
            continue
        if file_path.resolve() == STATE_FILE:
            continue

        loader = _loader_for(file_path)
        if loader is None:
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
            docs = loader.load()
            new_docs.extend(docs)
            updated_seen[abs_path] = sig
            if is_new:
                n_new += 1
            else:
                n_updated += 1
            print(f"[{tag}] {file_path.name} -> {type(loader).__name__} -> {len(docs)} doc(s)")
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
