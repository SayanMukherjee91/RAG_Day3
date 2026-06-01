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

IMAGE_AWARE_SUFFIXES = {".pdf", ".docx", ".doc"} | IMAGE_FILE_SUFFIXES


def load_document(file_path: str):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = path.suffix.lower()

    # Image-aware path: detect -> extract -> Vision-enrich, then return a
    # single Document whose text has each image replaced by an image block.
    if suffix in IMAGE_AWARE_SUFFIXES and has_image_support(str(path)):
        prepared = prepare_text_with_images(str(path))
        if prepared is not None:
            text, image_meta = prepared
            return [Document(page_content=text, metadata={
                "source": str(path),
                "has_images": image_meta["image_count"] > 0,
                "image_count": image_meta["image_count"],
                "image_ids": image_meta["image_ids"],
            })]
        if suffix in IMAGE_FILE_SUFFIXES:
            return []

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