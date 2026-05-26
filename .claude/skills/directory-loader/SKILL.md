---
name: directory-loader
description: Generate a LangChain ingestion pipeline script (directory_loader.py) that walks a local folder, detects each file's type by extension, and loads .txt / .csv / .pdf / .docx files into Document objects. Invoke when the user wants to build or scaffold a document ingestion loader for a specific folder.
---

# 1. Skill Name

**directory-loader** — scaffolds `directory_loader.py`, a LangChain-based ingestion pipeline that connects to a local folder and loads supported documents into `Document` objects.

# 2. When to Use Skill

Use this skill when the user asks for any of the following:

- "Create a directory loader for `<path>`"
- "Build an ingestion pipeline for the folder at `<path>`"
- "Load all documents in `<path>` into LangChain"
- "Scaffold a document loader script for `<path>`"

The user must provide **one input**: an absolute folder path on the local filesystem. Everything else is generated automatically.

# 3. Key Features

- **Multi-format support:** `.txt`, `.csv`, `.pdf`, `.docx`, `.doc`
- **Extension-based dispatch:** `LOADER_REGISTRY` maps each extension to the correct LangChain loader
- **Per-file error isolation:** one bad file does not abort the batch — failures are logged and skipped
- **Recursive walk (default on):** traverses subfolders via `Path.glob("**/*")`
- **Skip-on-unknown:** unsupported extensions are reported but not raised
- **Rich console output:** each file shows the loader used and the number of `Document` objects produced
- **Returns a flat `list[Document]`** ready for splitters, embeddings, or retrievers

# 4. How It Works

When invoked, this skill:

1. Reads the folder path provided by the user.
2. Verifies the path is non-empty (raises if missing).
3. Writes `directory_loader.py` at the project root with the structure below.
4. Hardcodes the user's path into the `__main__` block so the script is runnable with `python directory_loader.py`.

**Generated file template:**

```python
"""Ingestion pipeline that connects to a local folder, identifies each
file's type by extension, and loads its content into LangChain
``Document`` objects using the appropriate framework
(TextLoader, CSVLoader, PDFMinerLoader, UnstructuredWordDocumentLoader).
"""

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


def _loader_for(file_path: Path):
    suffix = file_path.suffix.lower()
    factory = LOADER_REGISTRY.get(suffix)
    if factory is None:
        return None
    return factory(str(file_path))


def load_directory(folder_path: str, recursive: bool = True):
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder_path}")

    pattern = "**/*" if recursive else "*"
    all_docs = []

    for file_path in folder.glob(pattern):
        if not file_path.is_file():
            continue

        loader = _loader_for(file_path)
        if loader is None:
            print(f"[SKIP] {file_path.name} (unsupported: {file_path.suffix})")
            continue

        try:
            docs = loader.load()
            all_docs.extend(docs)
            print(f"[OK]   {file_path.name} -> {type(loader).__name__} -> {len(docs)} doc(s)")
        except Exception as e:
            print(f"[FAIL] {file_path.name}: {e}")

    return all_docs


if __name__ == "__main__":
    folder = r"<USER_PROVIDED_PATH>"
    docs = load_directory(folder)
    print(f"\nTotal documents loaded: {len(docs)}\n")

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
docs = load_directory(r"C:\path\to\folder")
```

# 5. Edge Cases

| Case | Behavior |
|------|----------|
| Folder does not exist | Raises `FileNotFoundError` with the offending path |
| Path is a file, not a directory | Raises `NotADirectoryError` |
| Folder is empty | Returns `[]`, prints `Total documents loaded: 0` |
| File has unsupported extension (e.g. `.jpg`, `.xlsx`) | Logged as `[SKIP]`, processing continues |
| Single file fails to load (corrupt, locked, missing deps) | Logged as `[FAIL] <name>: <error>`, batch continues |
| PDF requires OCR (scanned image) | `PDFMinerLoader` will return little/no text — see Advanced Configuration |
| File path contains non-ASCII characters | Handled by `pathlib`, but ensure terminal encoding is UTF-8 (`chcp 65001` on Windows) |
| Hidden files / dotfiles | Included if they have a supported extension; filter by adding `if file_path.name.startswith("."): continue` |
| Symlinks pointing outside the folder | Followed by `Path.glob`; add a check if you need to restrict |
| Very large folder | Loading is sequential; consider batching or `concurrent.futures` for parallelism |

# 6. Advanced Configuration

**Add a new file type.** Extend `LOADER_REGISTRY` with one line:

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

**Add metadata enrichment.** After `loader.load()`, mutate `doc.metadata` to inject folder name, ingestion timestamp, file size, etc., before extending `all_docs`.

**Parallelize loading.** Wrap the per-file loop in a `ThreadPoolExecutor` — most loaders are I/O bound and parallelize well:

```python
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=8) as ex:
    results = list(ex.map(lambda p: _load_one(p), files))
```

**Required dependencies** (install in your venv):

```powershell
pip install langchain langchain-community langchain-core
pip install pdfminer.six                # for PDFMinerLoader
pip install "unstructured[docx]"        # for UnstructuredWordDocumentLoader
```
