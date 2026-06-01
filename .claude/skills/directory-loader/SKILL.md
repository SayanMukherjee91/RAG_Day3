---
name: directory-loader
description: Generate a LangChain ingestion pipeline script (directory_loader.py) that walks a local folder, detects each file's type by extension, and loads .txt / .csv / .pdf / .docx / image files into Document objects. Image-aware types (PDF, DOCX, and standalone image files) are routed through a detect -> extract -> Vision-LLM enrichment pipeline so embedded images become self-contained, indexable image blocks before chunking; DOCX is parsed with python-docx (text + tables-as-markdown), avoiding the unstructured/python-magic dependency. The loader is incremental by default - it records a (size, mtime) signature per file in a JSON state sidecar and only re-loads files that are new or modified since the last successful run. Invoke when the user wants to build or scaffold a document ingestion loader for a specific folder, including one that handles images / multimodal documents.
---

# 1. Skill Name

**directory-loader** — scaffolds `directory_loader.py`, a LangChain-based ingestion pipeline that connects to a local folder, loads supported documents into `Document` objects, and uses a JSON sidecar to remember which files have already been loaded so subsequent runs only re-process new or modified files.

It is **image-aware**: PDFs, DOCX files, and standalone image files are routed through a `detect -> extract -> Vision-LLM enrich` pipeline (companion modules `image_extractor.py`, `image_pipeline.py`, `vision_enrichment.py`) so any embedded image is replaced inline by a self-contained, indexable image block *before* chunking. Files with no images fall back to the appropriate text loader.

# 2. When to Use Skill

Use this skill when the user asks for any of the following:

- "Create a directory loader for `<path>`"
- "Build an ingestion pipeline for the folder at `<path>`"
- "Load all documents in `<path>` into LangChain"
- "Scaffold a document loader script for `<path>`"
- "I want a loader that only picks up newly uploaded / new files"
- "Add incremental ingestion so we don't re-process unchanged files"
- "Load documents **and the images inside them**" / "handle multimodal docs / scanned figures / charts"
- "Also ingest standalone image files (.png/.jpg) from the folder"

The user must provide **one input**: an absolute folder path on the local filesystem. Everything else is generated automatically.

# 3. Key Features

- **Multi-format support:** `.txt`, `.csv`, `.pdf`, `.docx`, `.doc`, plus image files (`.png`, `.jpg`, `.jpeg`, `.gif`, `.bmp`, `.webp`, `.tif`, `.tiff`)
- **Extension-based dispatch:** `LOADER_REGISTRY` maps text extensions to LangChain loaders; `IMAGE_AWARE_SUFFIXES` marks the types that first try the image pipeline
- **Image-aware ingestion:** for PDF/DOCX/image files, `_load_file` calls `prepare_text_with_images` (detect embedded images → extract bytes + mark boundaries → Vision-LLM describe → replace each marker with an image block). The returned `Document` carries `has_images`, `image_count`, and `image_ids` metadata
- **Graceful text fallback:** a PDF with no images falls back to `PDFMinerLoader` (higher-fidelity text); DOCX is always parsed via `python-docx` (text + tables-as-markdown), which **avoids the `unstructured`/`python-magic`** dependency (the latter can hard-crash on Windows); a standalone image file with nothing extractable returns `[]`
- **Vision LLM built once per run:** `_build_vision_llm()` constructs the multimodal model a single time and reuses it across all image-aware files; returns `None` (and defers any error) when `OPENAI_API_KEY` is unset, so text-only corpora load without a key
- **Incremental loading by default:** records a `(size, mtime)` signature per file in `.directory_loader_state.json` next to the script; on each call, only files whose signature is missing (new) or different (modified) are loaded
- **Per-folder state:** the sidecar is keyed by the **absolute folder path**, so the same script can incrementally manage multiple folders without collisions
- **`force_reload=True` opt-out:** bypasses the cache and reloads every file (re-runs image enrichment too — useful for full re-chunking or after a Vision-prompt change)
- **Per-file status tags:**
  - `[NEW]` — first time seen (suffixed with `, N image(s) enriched` when images were found)
  - `[UPDATED]` — seen before, but size or mtime changed
  - `[CACHE]` — seen before with matching signature → skipped, not returned
  - `[SKIP]` — extension not supported at all
  - `[FAIL]` — loader raised; prior signature preserved so the file retries next run
- **Failure-safe state updates:** a load failure does NOT overwrite a previously-good signature, so the file remains flagged as "changed" and is automatically retried on the next call
- **State-file self-exclusion:** the sidecar is silently skipped if it happens to live inside the watched folder
- **Run summary line:** `Summary: N new, U updated, C unchanged, F failed`
- **Per-file error isolation:** one bad file does not abort the batch
- **Recursive walk (default on):** traverses subfolders via `Path.glob("**/*")`
- **Returns a flat `list[Document]`** of only the **new + updated** files' Documents — ready for the (image-aware) chunker, embeddings, or retrievers

# 4. How It Works

When invoked, this skill:

1. Reads the folder path provided by the user.
2. Verifies the path is non-empty (raises if missing).
3. Writes `directory_loader.py` at the project root with the structure below.
4. Confirms the companion image modules (`image_extractor.py`, `image_pipeline.py`, `vision_enrichment.py`) exist — they provide `IMAGE_FILE_SUFFIXES`, `has_image_support`, and `prepare_text_with_images`. Scaffold them first if the user wants image support.
5. Hardcodes the user's path into the `__main__` block so the script is runnable with `python directory_loader.py`.

**Per-call flow:**

```
load_directory(folder, recursive=True, force_reload=False)
   │
   ▼
load state from .directory_loader_state.json
(or {} if force_reload=True or sidecar missing/corrupt)
   │
   ▼
vision_llm = _build_vision_llm()        # built once; None if no API key
seen = state[abs_folder_path]           # {abs_file_path: {"size":..., "mtime":...}}
   │
   ▼
for each file in folder.glob("**/*"):
   ├─ skip if not a regular file
   ├─ skip if path == state sidecar
   ├─ skip with [SKIP] if extension unsupported
   │
   ├─ sig = (size, mtime); prev = seen.get(abs_path)
   ├─ if prev is None  -> [NEW]      ┐
   ├─ if prev != sig   -> [UPDATED]  ├─ _load_file(file, vision_llm)
   ├─ else             -> [CACHE], record sig, do not load
   │                                 │
   │   _load_file dispatch:          ▼
   │     pdf/docx/image  -> prepare_text_with_images(...)
   │        ├─ images found -> Document(enriched text, has_images/image_ids)
   │        ├─ none (pdf)   -> PDFMinerLoader fallback
   │        ├─ none (docx)  -> python-docx text (inside prepare_*)
   │        └─ none (image) -> []  (nothing extractable)
   │     txt/csv        -> LOADER_REGISTRY loader
   │
   └─ on load failure -> [FAIL], keep prev sig if present
   │
   ▼
state[abs_folder_path] = updated_seen; write sidecar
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

Image-aware types (.pdf / .docx / image files) are first routed through
the detect -> extract -> Vision-LLM enrich pipeline so embedded images
become self-contained image blocks before chunking.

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
    ".txt":  lambda p: TextLoader(p, encoding="utf-8"),
    ".csv":  lambda p: CSVLoader(p, encoding="utf-8"),
    ".pdf":  lambda p: PDFMinerLoader(p),
    ".docx": lambda p: UnstructuredWordDocumentLoader(p),
    ".doc":  lambda p: UnstructuredWordDocumentLoader(p),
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
    n_new = n_updated = n_unchanged = n_failed = 0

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

# Incremental: returns only new + modified files (runs image enrichment on them)
docs = load_directory(r"C:\path\to\folder")

# Bulk: returns all files, refreshes state file from scratch, re-enriches images
docs = load_directory(r"C:\path\to\folder", force_reload=True)
```

**Downstream pattern.** When this loader is paired with the image-aware chunker (e.g. `build_parent_and_child_chunks(docs)`), the chunker only sees the new/changed Documents and treats each embedded-image block as its own atomic chunk. For dev/smoke-test entry points where you want to re-run end-to-end on the full corpus, pass `force_reload=True` from the chunker's `__main__`.

# 5. Edge Cases

| Case | Behavior |
|------|----------|
| First run, no state file present | All discovered files marked `[NEW]`, sidecar created with their signatures |
| Subsequent run, no changes | Every supported file logged as `[CACHE]`, **returns `[]`** |
| File modified (content changed → mtime changes) | Logged as `[UPDATED]`, returned in the result list (images re-enriched) |
| File touched but content unchanged (mtime updated) | Logged as `[UPDATED]` and re-loaded — `(size, mtime)` doesn't detect content equivalence; use a content hash if `touch`-style false positives matter |
| PDF/DOCX **with** embedded images | Routed through the Vision pipeline; each image becomes a `[[IMAGE id=...]]` block inline. `Document.metadata` gets `has_images=True`, `image_count`, `image_ids`. Log line shows `, N image(s) enriched` |
| PDF **without** images | Falls back to `PDFMinerLoader` (text only); `has_images` not set |
| DOCX **without** images | Parsed via `python-docx` inside `prepare_text_with_images` (text + tables-as-markdown); the `unstructured`/`python-magic` path is never hit |
| Standalone image file (`.png` etc.) | Loaded as a one-image Document (filename becomes the surrounding text). With no extractable image (e.g. corrupt) → returns `[]`, counted as loaded-but-empty |
| `OPENAI_API_KEY` missing | `_build_vision_llm()` returns `None`; text-only files still load. The FIRST image-bearing file then raises inside enrichment → that file logs `[FAIL]` and retries next run once a key is set |
| Image below `MIN_IMAGE_DIM` (decorative icon/bullet) | Skipped by `image_extractor`; treated as "no images" → text fallback. Tune `MIN_IMAGE_DIM` to change the threshold |
| Vision API rate-limit / network error mid-file | Enrichment raises → file logs `[FAIL]`, prior signature preserved, retried next run |
| File deleted from folder | Silently dropped from state; no error raised |
| File renamed / copied | Old path drops out; new path logged as `[NEW]` (re-enriches images even if content identical) |
| State file is missing or corrupt JSON | Falls back to empty state; everything re-loads as `[NEW]` |
| State file lives inside the watched folder | Silently self-excluded via `file_path.resolve() == STATE_FILE` |
| `force_reload=True` | Cache ignored; sidecar **overwritten** with fresh signatures; **all** images re-enriched (Vision cost incurred again) |
| Load failure on a **new** file | `[FAIL]`, no entry written → `[NEW]` again next run |
| Load failure on a **changed** file | `[FAIL]`, prior signature preserved → `[UPDATED]` again next run |
| Folder does not exist / path is a file | Raises `FileNotFoundError` / `NotADirectoryError` |
| Folder is empty | Returns `[]`, summary all zeros |
| Unsupported extension (e.g. `.xlsx`, `.pptx`) | Logged as `[SKIP]`, not tracked in state |
| File path contains non-ASCII characters | Handled by `pathlib`; ensure terminal encoding is UTF-8 (`chcp 65001` on Windows) |
| Low-resolution mtime filesystem (FAT32, some network mounts) | Small edits may not bump mtime → loader can miss them; use a content hash or `force_reload=True` |
| Concurrent runs against the same state file | Last writer wins — runs are not coordinated. Serialize triggers or add file locking |

# 6. Advanced Configuration

**Re-load everything (refresh cache + re-enrich images).** Pass `force_reload=True`:

```python
docs = load_directory(folder, force_reload=True)
```

**Clear the cache manually.** Delete the sidecar:

```powershell
Remove-Item .\.directory_loader_state.json
```

**Swap the Vision model.** The model name lives in `vision_enrichment.py` (`VISION_MODEL`); `_build_vision_llm` reads it. Point it at any multimodal `ChatOpenAI` model (e.g. `gpt-4.1`, `gpt-4o`):

```python
# vision_enrichment.py
VISION_MODEL = "gpt-4.1"
```

**Tune the decorative-image filter.** Small images (logos, bullets, rule lines) are skipped below `MIN_IMAGE_DIM` in `image_extractor.py`:

```python
MIN_IMAGE_DIM = 64   # px on either side; raise to skip more, lower to keep more
```

**Disable image enrichment entirely** (treat every file as text-only). Remove the image branch from `_load_file`, drop the `image_*` imports, and revert `.docx`/`.doc` to the `LOADER_REGISTRY` loaders. (Note: on Windows, `UnstructuredWordDocumentLoader` pulls in `python-magic`, which may crash — prefer keeping the `python-docx` path.)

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

**Add a new text file type.** Extend `LOADER_REGISTRY`:

```python
from langchain_community.document_loaders import UnstructuredHTMLLoader
LOADER_REGISTRY[".html"] = lambda p: UnstructuredHTMLLoader(p)
```

**Add a new image extension.** Extend `IMAGE_FILE_SUFFIXES` in `image_extractor.py` (and the extractor's PIL handling will pick it up).

**Disable recursive traversal.** Pass `recursive=False`.

**Filter by file pattern.** Replace `folder.glob(pattern)` with a more specific glob (e.g. `folder.glob("**/*.pdf")`).

**Customize CSV parsing.** Pass extra args to `CSVLoader`:

```python
LOADER_REGISTRY[".csv"] = lambda p: CSVLoader(
    p, encoding="utf-8",
    csv_args={"delimiter": ";", "quotechar": '"'}, source_column="id",
)
```

**Parallelize loading.** Wrap the per-file loop in a `ThreadPoolExecutor` — text loaders are I/O bound. **Caveat:** image-bearing files make Vision API calls; cap `max_workers` to respect rate limits, and write `updated_seen` under a lock.

**Required dependencies** (install in your venv):

```powershell
pip install langchain langchain-community langchain-core langchain-openai
pip install pdfminer.six          # PDFMinerLoader (image-free PDF text)
pip install PyMuPDF               # fitz: PDF image extraction with positions
pip install python-docx Pillow    # DOCX text/tables + image geometry
pip install python-dotenv         # .env loading for the Vision model key
```

Companion modules required for image support (scaffold these too): `image_extractor.py`, `image_pipeline.py`, `vision_enrichment.py`.

**`.env` setup** — file at project root (needed only when images are present):

```
OPENAI_API_KEY=sk-...your-key-here...
```

Ensure `.env` is in `.gitignore` before committing.
