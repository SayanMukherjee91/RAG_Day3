"""Pre-chunking image pipeline: detect -> extract -> vision-enrich -> replace.

Orchestrates the two image stages so loaders can call a single function:

    detect/extract images   (image_extractor.extract_images_with_markers)
            |
            v
    Vision LLM enrichment    (vision_enrichment.enrich_marked_text)
            |
            v
    text with each image marker replaced by a self-contained image block

The result is plain document text in which every image has become an
atomic, fully-described block tagged with its image id. Downstream the
chunker treats each such block as its own chunk.

Returns ``None`` when the file has no extractable images, signalling the
caller to fall back to its normal text-only loader (preserving the higher
fidelity text those loaders produce for image-free documents).
"""

from pathlib import Path

from image_extractor import extract_docx, extract_images_with_markers, supports
from vision_enrichment import enrich_marked_text


def has_image_support(file_path):
    return supports(file_path)


def prepare_text_with_images(file_path, vision_llm=None):
    """Run detect -> extract -> vision-enrich for ``file_path``.

    Returns ``(enriched_text, image_meta)`` where ``image_meta`` is::

        {
          "image_ids": [...],
          "image_count": N,
          "images": { image_id: {fields..., width, height, page, mime} }
        }

    or ``None`` if the file carries no extractable images AND has a usable
    text-only loader to fall back to.

    DOCX is always handled here (text + any images) via python-docx, so the
    caller never falls back to the ``unstructured`` loader. PDFs with no
    images return ``None`` so the caller can use PDFMiner's higher-fidelity
    text instead.
    """
    suffix = Path(file_path).suffix.lower()

    if suffix in (".docx", ".doc"):
        marked_text, registry = extract_docx(file_path)
    else:
        marked_text, registry = extract_images_with_markers(file_path)
        if not registry:
            return None

    if registry:
        enriched_text, blocks_by_id = enrich_marked_text(marked_text, registry, vision_llm)
    else:
        # DOCX with no images: text-only, no Vision calls.
        enriched_text, blocks_by_id = marked_text, {}

    images = {}
    for image_id, entry in registry.items():
        fields = blocks_by_id.get(image_id, {}).get("fields", {})
        images[image_id] = {
            **fields,
            "mime": entry.get("mime"),
            "width": entry.get("width"),
            "height": entry.get("height"),
            "page": entry.get("page"),
            "source_type": entry.get("source_type"),
        }

    image_meta = {
        "image_ids": list(registry.keys()),
        "image_count": len(registry),
        "images": images,
    }
    return enriched_text, image_meta


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python image_pipeline.py <file_path>")
        sys.exit(1)

    result = prepare_text_with_images(sys.argv[1])
    if result is None:
        print("No extractable images; loader would use plain text.")
        sys.exit(0)
    text, meta = result
    print(f"Enriched {meta['image_count']} image(s): {meta['image_ids']}\n")
    print(text[:2000])
