"""Vision-LLM enrichment stage.

Consumes the image registry produced by :mod:`image_extractor` and, for
each extracted image, calls an advanced multimodal model (``gpt-4o``) to
produce five fields:

  1. Image Description -- what the image shows.
  2. Context           -- how it relates to the surrounding document.
  3. Purpose           -- why the image is in the document / what it conveys.
  4. OCR Text          -- any text legible in the image (verbatim).
  5. Key Insights      -- the single main takeaway.

The original ``[[IMAGE:<id>]]`` boundary marker is then replaced in the
document text with an assembled, self-contained block that carries the
image id and the five fields. Because the block is fully self-describing,
the downstream chunker can treat it as one atomic chunk.

Block format (start/end sentinels make it trivially detectable and never
collide with markdown headers, code fences, or table syntax)::

    [[IMAGE id=img_ab12cd34]]
    Image ID: img_ab12cd34
    Image Description: ...
    Context: ...
    Purpose: ...
    OCR Text: ...
    Key Insights: ...
    [[/IMAGE]]
"""

import base64
import os
import re

from dotenv import load_dotenv

load_dotenv()

VISION_MODEL = "gpt-4.1"

# Block sentinels (also imported by the chunker for atomic detection).
IMAGE_BLOCK_START = "[[IMAGE id={image_id}]]"
IMAGE_BLOCK_END = "[[/IMAGE]]"
IMAGE_BLOCK_RE = re.compile(r"\[\[IMAGE id=(img_[0-9a-f]+)\]\].*?\[\[/IMAGE\]\]", re.DOTALL)
IMAGE_MARKER_RE = re.compile(r"\[\[IMAGE:(img_[0-9a-f]+)\]\]")

VISION_PROMPT = """You are analysing an image embedded in a larger document so it
can be indexed for retrieval. The image will appear with no other context at
search time, so your output must be fully self-contained.

Document context immediately BEFORE the image:
{context_before}

Document context immediately AFTER the image:
{context_after}

Produce output in EXACTLY this format, with EXACTLY these six labels in this
order. The prose fields (IMAGE_DESCRIPTION, CONTEXT, PURPOSE, KEY_INSIGHTS)
must NOT use markdown headers (#), bullet symbols, or pipe tables. The
DATA_TABLE field is the ONLY field allowed to contain a markdown pipe table.

IMAGE_DESCRIPTION: <2-4 sentences objectively describing what the image shows: type (photo, chart, diagram, screenshot, table-as-image, logo, etc.), the main visual elements, and any structure (axes, flow, layout). If it is a chart/graph, state the chart type, what each axis and each data series represents, and the overall quantitative pattern.>
CONTEXT: <2-3 sentences relating the image to the surrounding document: what topic/section it belongs to and what it illustrates relative to the nearby text.>
PURPOSE: <1-2 sentences on why this image is in the document -- what it is meant to communicate or support.>
DATA_TABLE: <If the image is a chart, graph, plot, or table, extract its underlying data as a markdown pipe table that explicitly maps EVERY category/label to its value(s), one row per category and one column per data series (e.g. a "Month" column plus a "2023" and a "2024" column). Keep every numeric value bound to its correct category AND series; include units. If the image carries no extractable data, write exactly: (none)>
OCR_TEXT: <Every remaining piece of text legible in the image, transcribed verbatim: title, axis titles, legend entries, captions, annotations. Preserve their wording. If there is no text, write exactly: (none)>
KEY_INSIGHTS: <1-2 sentences giving the single most important takeaway a reader should get from this image, citing specific values where relevant.>

Output only these six labelled sections. No preamble. No closing remarks."""

_LABELS = {
    "IMAGE_DESCRIPTION:": "description",
    "CONTEXT:": "context",
    "PURPOSE:": "purpose",
    "DATA_TABLE:": "data_table",
    "OCR_TEXT:": "ocr_text",
    "KEY_INSIGHTS:": "key_insights",
}


def _b64_data_uri(image_bytes, mime):
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _parse_vision_response(response):
    fields = {"description": "", "context": "", "purpose": "",
              "data_table": "", "ocr_text": "", "key_insights": ""}
    current = None
    buf = []
    for line in response.split("\n"):
        stripped = line.lstrip()
        matched = None
        for label, key in _LABELS.items():
            if stripped.startswith(label):
                matched = (label, key)
                break
        if matched:
            if current is not None:
                fields[current] = "\n".join(buf).strip()
            current = matched[1]
            buf = [stripped[len(matched[0]):].strip()]
        else:
            buf.append(line)
    if current is not None:
        fields[current] = "\n".join(buf).strip()
    return fields


def enrich_image(vision_llm, image_bytes, mime, context_before="", context_after=""):
    """Run the Vision LLM on one image and return the five parsed fields."""
    from langchain_core.messages import HumanMessage

    prompt = VISION_PROMPT.format(
        context_before=context_before or "(none)",
        context_after=context_after or "(none)",
    )
    message = HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": _b64_data_uri(image_bytes, mime)}},
    ])
    response = vision_llm.invoke([message]).content.strip()
    return _parse_vision_response(response)


def assemble_image_block(image_id, fields):
    """Build the self-contained, atomic image block that replaces a marker."""
    ocr = (fields.get("ocr_text") or "(none)").strip()
    data_table = (fields.get("data_table") or "(none)").strip()
    return (
        f"{IMAGE_BLOCK_START.format(image_id=image_id)}\n"
        f"Image ID: {image_id}\n"
        f"Image Description: {fields.get('description', '').strip()}\n"
        f"Context: {fields.get('context', '').strip()}\n"
        f"Purpose: {fields.get('purpose', '').strip()}\n"
        f"Data:\n{data_table}\n"
        f"OCR Text: {ocr}\n"
        f"Key Insights: {fields.get('key_insights', '').strip()}\n"
        f"{IMAGE_BLOCK_END}"
    )


def enrich_marked_text(marked_text, registry, vision_llm=None):
    """Replace every ``[[IMAGE:<id>]]`` marker in ``marked_text`` with its
    enriched, assembled image block.

    Returns ``(enriched_text, blocks_by_id)`` where ``blocks_by_id`` maps
    each image id to ``{"block": <str>, "fields": <dict>}`` so callers can
    stamp metadata.
    """
    if not registry:
        return marked_text, {}

    if vision_llm is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key.startswith("your-"):
            raise RuntimeError(
                "OPENAI_API_KEY is missing or unset in .env -- required for "
                "Vision-LLM image enrichment."
            )
        from langchain_openai import ChatOpenAI
        vision_llm = ChatOpenAI(model=VISION_MODEL, temperature=0)

    blocks_by_id = {}
    text = marked_text
    for image_id, entry in registry.items():
        fields = enrich_image(
            vision_llm,
            entry["bytes"],
            entry.get("mime", "image/png"),
            entry.get("context_before", ""),
            entry.get("context_after", ""),
        )
        block = assemble_image_block(image_id, fields)
        blocks_by_id[image_id] = {"block": block, "fields": fields}
        text = text.replace(f"[[IMAGE:{image_id}]]", block)

    return text, blocks_by_id


def parse_image_block(block_text):
    """Parse an assembled image block back into ``(image_id, fields)`` for
    metadata stamping by the chunker. Returns ``(None, {})`` if not a block."""
    m = re.match(r"\[\[IMAGE id=(img_[0-9a-f]+)\]\]", block_text.strip())
    if not m:
        return None, {}
    image_id = m.group(1)
    fields = {}
    label_map = {
        "Image Description:": "description",
        "Context:": "context",
        "Purpose:": "purpose",
        "Data:": "data_table",
        "OCR Text:": "ocr_text",
        "Key Insights:": "key_insights",
    }
    current = None
    buf = []
    for line in block_text.split("\n"):
        if line.strip() in (IMAGE_BLOCK_END,) or line.strip().startswith("[[IMAGE id="):
            continue
        if line.startswith("Image ID:"):
            continue
        matched = None
        for label, key in label_map.items():
            if line.startswith(label):
                matched = (label, key)
                break
        if matched:
            if current is not None:
                fields[current] = "\n".join(buf).strip()
            current = matched[1]
            buf = [line[len(matched[0]):].strip()]
        else:
            buf.append(line)
    if current is not None:
        fields[current] = "\n".join(buf).strip()
    return image_id, fields
