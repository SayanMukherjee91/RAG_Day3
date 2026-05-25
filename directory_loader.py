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
    folder = r"C:\Users\mukhe\OneDrive\Desktop\Books"
    docs = load_directory(folder)
    print(f"\nTotal documents loaded: {len(docs)}\n")

    for i, doc in enumerate(docs):
        print(f"=========== Document {i + 1} ===========")
        print(f"Metadata: {doc.metadata}")
        print(f"Content:\n{doc.page_content}")
        print()
