---
name: directory-loader
description: Generate a LangChain ingestion pipeline script (directory_loader.py) that walks a local folder, detects each file's type by extension, and loads .txt / .csv / .pdf / .docx files into Document objects. The loader is incremental by default - it records a (size, mtime) signature per file in a JSON state sidecar and only re-loads files that are new or modified since the last successful run. Invoke when the user wants to build or scaffold a document ingestion loader for a specific folder.
---

# 1. Skill Name

**directory-loader** — scaffolds `directory_loader.py`, a LangChain-based ingestion pipeline that connects to a local folder, loads supported documents into `Document` objects, and uses a JSON sidecar to remember which files have already been loaded so subsequent runs only re-process new or modified files.

# 2. When to Use Skill

Use this skill when the user asks for any of the following:

- "Create a directory loader for `<path>`"
- "Build an ingestion pipeline for the folder at `<path>`"
- "Load all documents in `<path>` into LangChain"
- "Scaffold a document loader script for `<path>`"
- "I want a loader that only picks up newly uploaded / new files"
- "Add incremental ingestion so we don't re-process unchanged files"

The user must provide **one input**: an absolute folder path on the local filesystem. Everything else is generated automatically.

# 3. Key Features

- **Multi-format support:** `.txt`, `.csv`, `.pdf`, `.docx`, `.doc`
- **Extension-based dispatch:** `LOADER_REGISTRY` maps each extension to the correct LangChain loader
- **Incremental loading by default:** records a `(size, mtime)` signature per file in `.directory_loader_state.json` next to the script; on each call, only files whose signature is missing (new) or different (modified) are loaded
- **Per-folder state:** the sidecar is keyed by the **absolute folder path**, so the same script can incrementally manage multiple folders without collisions
- **`force_reload=True` opt-out:** bypasses the cache and reloads every file (useful for full re-chunking or after format changes)
- **Per-file status tags:**
  - `[NEW]` — first time seen
  - `[UPDATED]` — seen before, but size or mtime changed
  - `[CACHE]` — seen before with matching signature → skipped, not returned
  - `[SKIP]` — extension not in `LOADER_REGISTRY`
  - `[FAIL]` — loader raised; prior signature preserved so the file retries next run
- **Failure-safe state updates:** a load failure does NOT overwrite a previously-good signature, so the file remains flagged as "changed" and is automatically retried on the next call
- **State-file self-exclusion:** the sidecar is silently skipped if it happens to live inside the watched folder
- **Run summary line:** `Summary: N new, U updated, C unchanged, F failed`
- **Per-file error isolation:** one bad file does not abort the batch
- **Recursive walk (default on):** traverses subfolders via `Path.glob("**/*")`
- **Returns a flat `list[Document]`** of only the **new + updated** files' Documents — ready for splitters, embeddings, or retrievers

# 4. How It Works

When invoked, this skill:

1. Reads the folder path provided by the user.
2. Verifies the path is non-empty (raises if missing).
3. Writes `directory_loader.py` at the project root with the structure below.
4. Hardcodes the user's path into the `__main__` block so the script is runnable with `python directory_loader.py`.

**Per-call flow:**

```
load_directory(folder, recursive=True, force_reload=False)
   │
   ▼
load state from .directory_loader_state.json
(or {} if force_reload=True or sidecar missing/corrupt)
   │
   ▼
seen = state[abs_folder_path]   # {abs_file_path: {"size":..., "mtime":...}}
   │
   ▼
for each file in folder.glob("**/*"):
   ├─ skip if not a regular file
   ├─ skip if path == state sidecar
   ├─ skip with [SKIP] if extension unsupported
   │
   ├─ sig = (size, mtime)
   ├─ prev = seen.get(abs_path)
   │
   ├─ if prev is None              -> [NEW], load, record sig
   ├─ if prev != sig               -> [UPDATED], load, record sig
   ├─ else                         -> [CACHE], record sig, do not load
   │
   └─ on load failure              -> [FAIL], keep prev sig if present
   │
   ▼
state[abs_folder_path] = updated_seen
write sidecar
   │
   ▼
return new_or_updated_docs   # flat list[Document]; CACHE files NOT included
```

**Generated file template:**

```python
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
    ".txt":  lambda p: TextLoader(p, encoding="utf-8"),
    ".csv":  lambda p: CSVLoader(p, encoding="utf-8"),
    ".pdf":  lambda p: PDFMinerLoader(p),
    ".docx": lambda p: UnstructuredWordDocumentLoader(p),
    ".doc":  lambda p: UnstructuredWordDocumentLoader(p),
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
    n_new = n_updated = n_unchanged = n_failed = 0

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
            and (prev_sig.get("size")  != sig["size"]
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
            if prev_sig is not None:
                updated_seen[abs_path] = prev_sig   # preserve so retry next run
            print(f"[FAIL]   {file_path.name}: {e}")

    state[folder_key] = updated_seen
    _save_state(state)

    print(f"\nSummary: {n_new} new, {n_updated} updated, {n_unchanged} unchanged, {n_failed} failed")
    return new_docs


if __name__ == "__main__":
    folder = r"<USER_PROVIDED_PATH>"
    docs = load_directory(folder)
    print(f"\nNewly loaded documents: {len(docs)}\n")

    for i, doc in enumerate(docs):
        print(f"=========== Document {i + 1} ===========")
        print(f"Metadata: {doc.metadata}")
        print(f"Content:\n{doc.page_content}")
        print()
```

Substitute `<USER_PROVIDED_PATH>` with the path supplied by the user. Use a Windows raw string (`r"..."`) so backslashes are not interpreted as escapes.

**Run with:**
```powershell
python directory_loader.py
```

**Or import programmatically:**
```python
from directory_loader import load_directory

# Incremental: returns only new + modified files
docs = load_directory(r"C:\path\to\folder")

# Bulk: returns all files, refreshes state file from scratch
docs = load_directory(r"C:\path\to\folder", force_reload=True)
```

**Downstream pattern.** When this loader is paired with a chunker (e.g. `chunk_documents(docs)`), the chunker only sees the new/changed Documents, so it produces only the new chunks needing to be embedded. For dev/smoke-test entry points where you want to re-run end-to-end on the full corpus, pass `force_reload=True` from the chunker's `__main__`.

# 5. Edge Cases

| Case | Behavior |
|------|----------|
| First run, no state file present | All discovered files marked `[NEW]`, sidecar created with their signatures |
| Subsequent run, no changes | Every supported file logged as `[CACHE]`, **returns `[]`** |
| File modified (content changed → mtime changes) | Logged as `[UPDATED]`, returned in the result list |
| File touched but content unchanged (mtime updated) | Logged as `[UPDATED]` and re-loaded — `(size, mtime)` doesn't detect content equivalence; use a content hash if `touch`-style false positives matter |
| File deleted from folder | Silently dropped from state (not in `updated_seen`); no error raised |
| File renamed | Old path drops out of state; new path logged as `[NEW]` — the same content reloads under a different key |
| File copied/cloned to a new path | New path logged as `[NEW]` even if content is identical to an existing entry |
| State file is missing or corrupt JSON | Falls back to empty state; everything re-loads as `[NEW]` on this call |
| State file lives inside the watched folder | Silently self-excluded via `file_path.resolve() == STATE_FILE` |
| `force_reload=True` | Cache ignored on read; sidecar is **overwritten** with fresh signatures for everything successfully loaded |
| Load failure on a **new** file | `[FAIL]`, no entry written → file is `[NEW]` again next run |
| Load failure on a **changed** file | `[FAIL]`, prior signature preserved → file is `[UPDATED]` again next run |
| Folder does not exist | Raises `FileNotFoundError` |
| Path is a file, not a directory | Raises `NotADirectoryError` |
| Folder is empty | Returns `[]`, summary reports all zeros |
| File has unsupported extension (e.g. `.jpg`, `.xlsx`) | Logged as `[SKIP]`, not tracked in state |
| PDF requires OCR (scanned image) | `PDFMinerLoader` returns little/no text — see Advanced Configuration |
| File path contains non-ASCII characters | Handled by `pathlib`; ensure terminal encoding is UTF-8 (`chcp 65001` on Windows) |
| Symlinks pointing outside the folder | Followed by `Path.glob`; add a check if you need to restrict |
| Filesystem with low-resolution mtime (e.g. some network mounts, FAT32) | Small edits may not bump mtime → loader can miss them; use a content hash or call with `force_reload=True` |
| Concurrent runs against the same state file | Last writer wins — runs are not coordinated. Serialize external triggers or add file locking if needed |

# 6. Advanced Configuration

**Re-load everything (refresh the cache).** Pass `force_reload=True`:

```python
docs = load_directory(folder, force_reload=True)
```

**Clear the cache manually.** Delete the sidecar:

```powershell
Remove-Item .\.directory_loader_state.json
```

**Use a content hash instead of `(size, mtime)`.** More robust on flaky filesystems, but reads every file every call. Replace `_file_signature`:

```python
import hashlib
def _file_signature(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return {"hash": h.hexdigest()}
```

You can also combine: cheap `(size, mtime)` for the fast path, only fall back to hashing when sizes match but mtimes differ.

**Add a new file type.** Extend `LOADER_REGISTRY`:

```python
from langchain_community.document_loaders import UnstructuredHTMLLoader
LOADER_REGISTRY[".html"] = lambda p: UnstructuredHTMLLoader(p)
```

**Switch the PDF strategy.** For OCR/layout-aware parsing of scanned PDFs:

```python
# Requires: pip install "unstructured[pdf]" unstructured_inference
# Also requires system binaries: poppler + tesseract
from langchain_community.document_loaders import UnstructuredPDFLoader
LOADER_REGISTRY[".pdf"] = lambda p: UnstructuredPDFLoader(p, strategy="hi_res")
```

For per-page Document objects (instead of one Document per PDF):

```python
from langchain_community.document_loaders import PyPDFLoader
LOADER_REGISTRY[".pdf"] = lambda p: PyPDFLoader(p)
```

**Disable recursive traversal.** Pass `recursive=False`:

```python
docs = load_directory(folder, recursive=False)
```

**Filter by file pattern.** Replace the `folder.glob(pattern)` line with a more specific glob (e.g. `folder.glob("**/*.pdf")`) or chain `itertools.chain` across multiple globs.

**Customize CSV parsing.** Pass extra args to `CSVLoader`:

```python
LOADER_REGISTRY[".csv"] = lambda p: CSVLoader(
    p,
    encoding="utf-8",
    csv_args={"delimiter": ";", "quotechar": '"'},
    source_column="id",
)
```

**Add metadata enrichment.** After `loader.load()`, mutate `doc.metadata` to inject folder name, ingestion timestamp, file size, etc., before extending `new_docs`. The signature recorded in state is independent of `doc.metadata`, so this is safe.

**Parallelize loading.** Wrap the per-file loop in a `ThreadPoolExecutor` — most loaders are I/O bound and parallelize well. Make sure the `updated_seen` dict is written under a lock if you do this concurrently.

```python
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=8) as ex:
    results = list(ex.map(lambda p: _load_one(p), files))
```

**Move the sidecar.** By default the sidecar lives next to the script. To put it somewhere else (e.g. a hidden subdir of the watched folder), change:

```python
STATE_FILE = Path(folder_path) / ".directory_loader_state.json"
```

Note: if the sidecar lives **inside** the watched folder, the `file_path.resolve() == STATE_FILE` guard inside the loop will still keep it from being treated as a data file.

**Required dependencies** (install in your venv):

```powershell
pip install langchain langchain-community langchain-core
pip install pdfminer.six                # for PDFMinerLoader
pip install "unstructured[docx]"        # for UnstructuredWordDocumentLoader
```
