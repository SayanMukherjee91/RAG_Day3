from pathlib import Path

from langchain_community.document_loaders import (
    CSVLoader,
    PDFMinerLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)


def load_document(file_path: str):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = path.suffix.lower()

    if suffix == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")
    elif suffix == ".csv":
        loader = CSVLoader(str(path), encoding="utf-8")
    elif suffix == ".pdf":
        loader = PDFMinerLoader(str(path))
    elif suffix in (".docx", ".doc"):
        loader = UnstructuredWordDocumentLoader(str(path))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return loader.load()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python loader.py <file_path>")
        sys.exit(1)

    docs = load_document(sys.argv[1])
    print(f"Loaded {len(docs)} document(s)")
    for i, doc in enumerate(docs):
        print(f"\n--- Document {i} ---")
        print(f"Metadata: {doc.metadata}")
        print(f"Content preview: {doc.page_content[:200]}")