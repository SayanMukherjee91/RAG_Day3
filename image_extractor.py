"""Image detection + extraction stage (the "image parser").

This is the deterministic detector that runs *before* chunking. It opens a
source file, detects whether it contains any images, and if so:

  1. Extracts each embedded image's raw bytes and its position in the
     document's reading order.
  2. Produces the document text with a single-line boundary marker
     ``[[IMAGE:<image_id>]]`` inserted at each image's position.
  3. Returns an image registry mapping ``image_id`` -> extracted bytes,
     mime type, geometry, and the surrounding prose (used later as the
     "context with respect to the document" hint for the Vision LLM).

Supported sources:
  * ``.pdf``  -- via PyMuPDF (``fitz``): text + image blocks per page,
                 interleaved in reading order; image bytes come straight
                 out of the page's structured-text dictionary.
  * ``.docx`` -- via ``python-docx``: paragraphs and tables walked in
                 document order; inline ``<a:blip>`` drawings become
                 markers; tables are rendered as markdown pipe tables so
                 the downstream table-aware chunker still sees them.
  * image files (``.png/.jpg/.jpeg/.gif/.bmp/.webp/.tiff``) -- via PIL:
                 the whole file is a single image.

Tiny/decorative images (smaller than ``MIN_IMAGE_DIM`` on either side)
are skipped so logos, bullets, and rule lines are not enriched.

The public entry point is :func:`extract_images_with_markers`, which
returns ``(marked_text, registry)``. ``registry`` is empty when the file
has no (qualifying) images, in which case the caller may fall back to its
normal text-only loader.
"""

import io
import uuid
from pathlib import Path

IMAGE_FILE_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff",
}

# Images whose width or height (in px) is below this are treated as
# decorative and skipped (icons, bullets, separator rules, ...).
MIN_IMAGE_DIM = 64

# Number of surrounding characters captured on each side of a marker as
# document context for the Vision LLM.
CONTEXT_WINDOW_CHARS = 400

MARKER_PREFIX = "[[IMAGE:"
MARKER_SUFFIX = "]]"


def _new_image_id():
    return f"img_{uuid.uuid4().hex[:8]}"


def _marker(image_id):
    return f"{MARKER_PREFIX}{image_id}{MARKER_SUFFIX}"


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def _extract_pdf(path):
    import fitz  # PyMuPDF

    registry = {}
    out_parts = []
    doc = fitz.open(str(path))
    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            data = page.get_text("dict")
            blocks = data.get("blocks", [])
            # Reading order: top-to-bottom, then left-to-right.
            blocks = sorted(blocks, key=lambda b: (round(b.get("bbox", [0, 0])[1], 1),
                                                   round(b.get("bbox", [0, 0])[0], 1)))
            for block in blocks:
                if block.get("type") == 0:  # text block
                    text = _pdf_text_block_to_str(block)
                    if text.strip():
                        out_parts.append(text)
                elif block.get("type") == 1:  # image block
                    width = int(block.get("width", 0) or 0)
                    height = int(block.get("height", 0) or 0)
                    img_bytes = block.get("image")
                    if not img_bytes:
                        continue
                    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
                        continue
                    ext = (block.get("ext") or "png").lower()
                    image_id = _new_image_id()
                    registry[image_id] = {
                        "image_id": image_id,
                        "bytes": img_bytes,
                        "mime": f"image/{'jpeg' if ext in ('jpg', 'jpeg') else ext}",
                        "source_type": "pdf",
                        "page": page_index + 1,
                        "width": width,
                        "height": height,
                    }
                    out_parts.append(_marker(image_id))
            out_parts.append("")  # page break -> blank line
    finally:
        doc.close()
    return "\n".join(out_parts), registry


def _pdf_text_block_to_str(block):
    lines = []
    for line in block.get("lines", []):
        spans = line.get("spans", [])
        text = "".join(span.get("text", "") for span in spans)
        if text:
            lines.append(text)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

def _extract_docx(path):
    import docx
    from docx.document import Document as _DocxDocument
    from docx.oxml.ns import qn
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    from PIL import Image

    document = docx.Document(str(path))
    registry = {}
    out_parts = []

    def _register_blip(rid):
        try:
            part = document.part.related_parts[rid]
            blob = part.blob
        except (KeyError, AttributeError):
            return None
        try:
            with Image.open(io.BytesIO(blob)) as im:
                width, height = im.size
                fmt = (im.format or "PNG").lower()
        except Exception:
            width = height = 0
            fmt = "png"
        if width and height and (width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM):
            return None
        image_id = _new_image_id()
        registry[image_id] = {
            "image_id": image_id,
            "bytes": blob,
            "mime": f"image/{'jpeg' if fmt in ('jpg', 'jpeg') else fmt}",
            "source_type": "docx",
            "page": None,
            "width": width,
            "height": height,
        }
        return image_id

    def _paragraph_to_parts(paragraph):
        pieces = []
        for run in paragraph.runs:
            blips = run._element.findall(".//" + qn("a:blip"))
            for blip in blips:
                rid = blip.get(qn("r:embed")) or blip.get(qn("r:link"))
                if rid:
                    image_id = _register_blip(rid)
                    if image_id:
                        pieces.append(_marker(image_id))
            if run.text:
                pieces.append(run.text)
        # Drawings can also live directly on the paragraph (not inside a run).
        for blip in paragraph._p.findall(".//" + qn("a:blip")):
            rid = blip.get(qn("r:embed")) or blip.get(qn("r:link"))
            if rid and rid not in _seen_rids:
                image_id = _register_blip(rid)
                if image_id:
                    pieces.append(_marker(image_id))
        return pieces

    def _table_to_markdown(table):
        rows = []
        for r_idx, row in enumerate(table.rows):
            cells = [" ".join(c.text.split()) for c in row.cells]
            rows.append("| " + " | ".join(cells) + " |")
            if r_idx == 0:
                rows.append("| " + " | ".join(["---"] * len(cells)) + " |")
        return "\n".join(rows)

    _seen_rids = set()
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, document)
            # Track rIds seen via runs so the paragraph-level sweep doesn't
            # double-register the same drawing.
            for blip in child.findall(".//" + qn("a:blip")):
                rid = blip.get(qn("r:embed")) or blip.get(qn("r:link"))
                if rid:
                    _seen_rids.add(rid)
            pieces = _paragraph_to_parts(paragraph)
            joined = "".join(p if p.startswith(MARKER_PREFIX) else p for p in pieces)
            # Markers need to sit on their own line for the chunker; rebuild
            # the paragraph with markers separated out.
            line = _join_paragraph_pieces(pieces)
            if line.strip():
                out_parts.append(line)
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            md = _table_to_markdown(table)
            if md.strip():
                out_parts.append(md)

    return "\n\n".join(out_parts), registry


def _join_paragraph_pieces(pieces):
    """Join run pieces into paragraph text, putting any image marker on its
    own line so the chunker can treat it as an atomic boundary."""
    out = []
    buf = []
    for piece in pieces:
        if piece.startswith(MARKER_PREFIX):
            if buf:
                out.append("".join(buf))
                buf = []
            out.append(piece)
        else:
            buf.append(piece)
    if buf:
        out.append("".join(buf))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Standalone image files
# ---------------------------------------------------------------------------

def _extract_image_file(path):
    from PIL import Image

    blob = Path(path).read_bytes()
    try:
        with Image.open(io.BytesIO(blob)) as im:
            width, height = im.size
            fmt = (im.format or "PNG").lower()
    except Exception:
        width = height = 0
        fmt = Path(path).suffix.lstrip(".").lower() or "png"
    image_id = _new_image_id()
    registry = {
        image_id: {
            "image_id": image_id,
            "bytes": blob,
            "mime": f"image/{'jpeg' if fmt in ('jpg', 'jpeg') else fmt}",
            "source_type": "image",
            "page": None,
            "width": width,
            "height": height,
        }
    }
    # The filename is the only textual context an image-only file carries.
    marked_text = f"{Path(path).stem}\n\n{_marker(image_id)}"
    return marked_text, registry


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def supports(file_path):
    suffix = Path(file_path).suffix.lower()
    return suffix in (".pdf", ".docx", ".doc") or suffix in IMAGE_FILE_SUFFIXES


def extract_docx(file_path):
    """Extract DOCX text (paragraphs + tables-as-markdown) and images via
    python-docx. Unlike :func:`extract_images_with_markers`, the text is
    ALWAYS returned (registry may be empty), so the DOCX loader never has to
    fall back to ``unstructured`` (whose ``python-magic`` dependency crashes
    the interpreter on this Windows environment). Returns ``(text, registry)``
    with surrounding-context attached to each registry entry."""
    text, registry = _extract_docx(Path(file_path))
    if registry:
        _attach_surrounding_context(text, registry)
    return text, registry


def extract_images_with_markers(file_path):
    """Detect and extract images from ``file_path``.

    Returns ``(marked_text, registry)``. ``registry`` is empty (and
    ``marked_text`` is ``None``) when the file type carries no extractable
    images, signalling the caller to use its normal text loader instead.
    Each registry entry gains ``context_before`` / ``context_after`` keys
    holding the prose immediately around its marker.
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        marked_text, registry = _extract_pdf(path)
    elif suffix in (".docx", ".doc"):
        marked_text, registry = _extract_docx(path)
    elif suffix in IMAGE_FILE_SUFFIXES:
        marked_text, registry = _extract_image_file(path)
    else:
        return None, {}

    if not registry:
        # No qualifying images -- let the caller fall back to its text loader.
        return None, {}

    _attach_surrounding_context(marked_text, registry)
    return marked_text, registry


def _attach_surrounding_context(marked_text, registry):
    for image_id, entry in registry.items():
        marker = _marker(image_id)
        idx = marked_text.find(marker)
        if idx == -1:
            entry["context_before"] = ""
            entry["context_after"] = ""
            continue
        before = marked_text[:idx]
        after = marked_text[idx + len(marker):]
        # Strip any other markers out of the context windows.
        entry["context_before"] = _strip_markers(before[-CONTEXT_WINDOW_CHARS:]).strip()
        entry["context_after"] = _strip_markers(after[:CONTEXT_WINDOW_CHARS]).strip()


def _strip_markers(text):
    import re
    return re.sub(r"\[\[IMAGE:img_[0-9a-f]+\]\]", "", text)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python image_extractor.py <file_path>")
        sys.exit(1)

    text, reg = extract_images_with_markers(sys.argv[1])
    if not reg:
        print("No extractable images detected.")
        sys.exit(0)
    print(f"Detected {len(reg)} image(s):\n")
    for image_id, entry in reg.items():
        print(f"  {image_id}: {entry['mime']} "
              f"{entry.get('width')}x{entry.get('height')} "
              f"(page {entry.get('page')}, {len(entry['bytes'])} bytes)")
        print(f"    before: {entry['context_before'][:80]!r}")
        print(f"    after:  {entry['context_after'][:80]!r}")
    print("\n--- Marked text (first 1500 chars) ---")
    print(text[:1500])
