"""Markdown-aware token-based chunker for LangChain ``Document`` objects
with table-aware sub-chunking and per-table LLM enrichment.

Pipeline per document:

1. Split by markdown headers (H1-H6) using ``MarkdownHeaderTextSplitter``.
   Each section becomes a candidate chunk; section boundaries are
   never crossed. Documents without any headers are treated as a
   single implicit section.

2. Per section, before any sub-chunking:
   a. Mask fenced code blocks so pipes inside them are not mistaken
      for table rows.
   b. Detect every markdown table (header row, separator row, data
      rows) and assign each a document-level table number.
   c. Call the LLM ONCE per table to produce a structured enrichment
      block (Table Number, Summary, Schema, Row Interpretation).
   d. Replace each detected table with a short placeholder token
      (e.g. __TABLE_3__) in the section text. A custom length
      function makes the splitter treat each placeholder as having
      the assembled enrichment block's token size, so chunk boundary
      decisions account for the real (expanded) size, not the
      placeholder's literal length.

3. Run ``RecursiveCharacterTextSplitter`` on the placeholder-substituted
   section text using the placeholder-aware length function. Restore
   each placeholder with its full assembled enrichment block in the
   resulting sub-chunks.

4. If a table's assembled block alone exceeds the chunk size, the
   table is split at row boundaries: the first sub-chunk gets the
   full enrichment block, continuation sub-chunks include only the
   schema and a ``[Table N -- continued, part X of Y]`` label, and
   every continuation sub-chunk repeats the header + separator rows.

5. After all chunks are assembled, the existing context-summary LLM
   call runs once per chunk and prepends a 50-60 token [Context]
   prefix to ``page_content``.

Guarantees:
- No content overlap between distinct markdown sections.
- No table is ever split mid-row.
- Every table chunk carries its column-header row and separator row.
- Code-block pipes never trigger table detection.
- Existing public interface ``chunk_documents(docs, chunk_size, chunk_overlap)``
  is preserved.
"""

import os
import re
import uuid

import tiktoken
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore
from langchain_openai import ChatOpenAI
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from vision_enrichment import IMAGE_BLOCK_RE, parse_image_block

load_dotenv()

CHUNK_SIZE_TOKENS = 1200
CHUNK_OVERLAP_TOKENS = 30
CHILD_CHUNK_SIZE_TOKENS = 500
CHILD_CHUNK_OVERLAP_TOKENS = 20
ENCODING_NAME = "cl100k_base"
TABLE_MODEL = "gpt-4o"
CONTEXT_MODEL = "gpt-4.1"

HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
    ("#####", "h5"),
    ("######", "h6"),
]

DOC_SUMMARY_PROMPT = """You summarize whole documents for retrieval context.

<document>
{document}
</document>

Write ONE summary of the document in strictly 40 to 60 tokens. State the
document's subject, scope, and overall purpose or theme. Do not include
chunk-level detail.

Output only the summary text. No labels, no quotes, no preamble."""

CHUNK_SUMMARY_PROMPT = """You summarize a single chunk of a larger document.

<chunk>
{chunk}
</chunk>

Write ONE summary of this chunk in strictly 25 to 40 tokens. State what
this specific chunk is about and the key information, claim, or topic
it carries.

Output only the summary text. No labels, no quotes, no preamble."""

CONTEXT_SYNTHESIS_PROMPT = """You write retrieval-time contextual preambles.

Parent document summary:
{doc_summary}

Chunk summary:
{chunk_summary}

Write ONE preamble of strictly 50 to 70 tokens that covers, in this order:
(a) basic context of the parent document,
(b) basic context of the chunk,
(c) how this chunk relates to the parent document (its role, section, or
    position within the document).

Output only the preamble text in plain prose -- no labels, no bullet
points, no quotes, no preamble before it."""

CHILD_CONTEXT_SYNTHESIS_PROMPT = """You write retrieval-time contextual
preambles for small (child) chunks of a larger parent chunk.

Parent chunk context (already covers the source document and the parent
chunk's role within it):
{parent_context}

Smaller (child) chunk summary:
{child_summary}

Write ONE preamble of strictly 50 to 70 tokens that covers, in this order:
(a) a brief restatement of the parent chunk's context (which already
    includes its relation to the overall document),
(b) what this smaller chunk is about,
(c) how this smaller chunk relates to the parent chunk (its role,
    section, or position within the parent).

Output only the preamble text in plain prose -- no labels, no bullet
points, no quotes, no preamble before it."""

IMAGE_CONTEXT_SYNTHESIS_PROMPT = """You write retrieval-time contextual
preambles for an image embedded in a larger document.

Parent document summary:
{doc_summary}

Image description: {image_description}
Image purpose: {image_purpose}
Image key insight: {image_key_insights}

Write ONE preamble of strictly 50 to 70 tokens that covers, in this order:
(a) the basic context of the parent document,
(b) what this image shows or conveys,
(c) how this image relates to the document (its role, section, or what it
    illustrates within the document).

Output only the preamble text in plain prose -- no labels, no bullet
points, no quotes, no preamble before it."""

TABLE_ENRICHMENT_PROMPT = """You are enriching a markdown table for retrieval.

Section header trail:
{header_trail}

Preceding prose (may be empty):
{preceding_prose}

Raw table (markdown pipe format):
{table}

Produce output in EXACTLY this format with EXACTLY these four labels in this order:

TABLE_NUMBER: {table_number}
TABLE_SUMMARY: <3 to 5 sentence paragraph in plain prose. Describe what the table is about, the section/topic context, the key insight or comparison it communicates, and any notable patterns, extremes, or anomalies. The reader will see only this summary with no other context.>
SCHEMA_DESCRIPTION: <numbered list, one entry per column. Format each entry as: "N. ColumnName (data type) -- meaning or role of the column within the table's context; include units if applicable.">
ROW_INTERPRETATION: <plain prose paragraph. Describe what each row represents (entity, event, concept), whether rows are ordered (chronological/ranked/categorical) or unordered, whether any rows are totals/subtotals/averages or other special summary rows, and the count of data rows excluding the header row.>

Output only these four labelled sections. No preamble. No closing remarks. No additional commentary."""


TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEP_RE = re.compile(r"^\s*\|[\s\-:|]+\|\s*$")
FENCE_RE = re.compile(r"^\s*```")
PLACEHOLDER_RE = re.compile(r"__TABLE_\d+__|__CODE_\d+__")
NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-Z][^\n]{0,80})\s*$")


def _normalize_numbered_headings(text):
    """Convert PDF-style numbered headings (e.g. ``2. Career and Inventions``,
    ``1.2 Education``) into ATX markdown headers so the header splitter
    treats them as section boundaries. Header level = depth of the number
    (``2`` -> H1, ``1.2`` -> H2, ``1.2.1`` -> H3, etc.)."""
    out = []
    for raw_line in text.split("\n"):
        line = raw_line.rstrip()
        m = NUMBERED_HEADING_RE.match(line)
        if not m:
            out.append(raw_line)
            continue
        number = m.group(1)
        title = m.group(2).strip()
        stripped = line.strip()
        if len(stripped) > 80:
            out.append(raw_line)
            continue
        if stripped[-1] in ".?!:" and not stripped.endswith(number + "."):
            out.append(raw_line)
            continue
        if TABLE_LINE_RE.match(raw_line):
            out.append(raw_line)
            continue
        level = min(number.count(".") + 1, 6)
        out.append(f"{'#' * level} {number} {title}")
    return "\n".join(out)


def _build_token_splitter(chunk_size, chunk_overlap, length_function):
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=length_function,
    )


def _count_tokens(text, encoder):
    return len(encoder.encode(text))


def _header_trail(section_metadata, continued=False):
    parts = []
    for tag, prefix in (("h1", "#"), ("h2", "##"), ("h3", "###"),
                        ("h4", "####"), ("h5", "#####"), ("h6", "######")):
        if tag in section_metadata:
            parts.append(f"{prefix} {section_metadata[tag]}")
    if not parts:
        return ""
    if continued:
        parts[-1] = f"{parts[-1]} (continued)"
    return "\n".join(parts)


def _mask_code_blocks(text):
    """Replace fenced code blocks with placeholders so table detection skips them."""
    lines = text.split("\n")
    out_lines = []
    code_blocks = {}
    in_code = False
    buf = []
    cid = 0
    for line in lines:
        if FENCE_RE.match(line):
            if not in_code:
                in_code = True
                buf = [line]
            else:
                buf.append(line)
                ph = f"__CODE_{cid}__"
                code_blocks[ph] = "\n".join(buf)
                out_lines.append(ph)
                cid += 1
                buf = []
                in_code = False
        elif in_code:
            buf.append(line)
        else:
            out_lines.append(line)
    if in_code:
        out_lines.extend(buf)
    return "\n".join(out_lines), code_blocks


def _restore_code_blocks(text, code_blocks):
    for ph, original in code_blocks.items():
        text = text.replace(ph, original)
    return text


def _mask_image_blocks(text):
    """Replace each ``[[IMAGE id=...]]...[[/IMAGE]]`` block with a single-line
    placeholder so the markdown header splitter cannot break a block apart.
    Returns ``(masked_text, {placeholder: original_block})``."""
    blocks = {}
    counter = {"n": 0}

    def _sub(match):
        ph = f"__IMGBLOCK_{counter['n']}__"
        counter["n"] += 1
        blocks[ph] = match.group(0)
        return ph

    masked = IMAGE_BLOCK_RE.sub(_sub, text)
    return masked, blocks


def _restore_image_blocks(text, blocks):
    for ph, original in blocks.items():
        text = text.replace(ph, original)
    return text


def _make_image_doc(image_block, section_metadata, base_metadata, header_trail,
                    is_section_continuation):
    """Build the standalone, atomic Document for a single image block."""
    image_id, fields = parse_image_block(image_block)
    body = f"{header_trail}\n\n{image_block}".strip() if header_trail else image_block
    metadata = {
        **base_metadata,
        **section_metadata,
        "is_continuation": is_section_continuation,
        "is_image": True,
        "contains_image": True,
        "image_id": image_id,
        "image_description": fields.get("description", ""),
        "image_context": fields.get("context", ""),
        "image_purpose": fields.get("purpose", ""),
        "image_data": fields.get("data_table", ""),
        "image_ocr_text": fields.get("ocr_text", ""),
        "image_key_insights": fields.get("key_insights", ""),
    }
    return Document(page_content=body, metadata=metadata)


def _detect_tables(text):
    """Find all markdown tables in text. Returns list of (start_line, end_line_exclusive, table_text)."""
    lines = text.split("\n")
    tables = []
    i = 0
    while i < len(lines):
        if (TABLE_LINE_RE.match(lines[i])
                and i + 1 < len(lines)
                and TABLE_SEP_RE.match(lines[i + 1])):
            start = i
            i += 2
            while i < len(lines) and TABLE_LINE_RE.match(lines[i]):
                i += 1
            end = i
            tables.append((start, end, "\n".join(lines[start:end])))
        else:
            i += 1
    return tables


def _extract_preceding_prose(text, table_start_line, max_sentences=3):
    lines = text.split("\n")
    preceding = []
    for j in range(table_start_line - 1, -1, -1):
        line = lines[j].strip()
        if not line:
            if preceding:
                break
            continue
        if TABLE_LINE_RE.match(lines[j]) or PLACEHOLDER_RE.fullmatch(line):
            break
        preceding.insert(0, line)
        if sum(s.count(".") for s in preceding) >= max_sentences:
            break
    block = " ".join(preceding).strip()
    if not block:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", block)
    return " ".join(sentences[-max_sentences:]).strip()


def _replace_tables_with_placeholders(text, tables, table_id_start):
    """Returns (text_with_placeholders, list_of_placeholders, next_table_id).
    Each placeholder's index matches its index in `tables`."""
    lines = text.split("\n")
    out = []
    placeholders = []
    i = 0
    t_iter = iter(enumerate(tables))
    nxt = next(t_iter, None)
    tid = table_id_start
    while i < len(lines):
        if nxt is not None and i == nxt[1][0]:
            ph = f"__TABLE_{tid}__"
            placeholders.append(ph)
            out.append(ph)
            i = nxt[1][1]
            tid += 1
            nxt = next(t_iter, None)
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out), placeholders, tid


def _parse_enrichment(response, table_number):
    fields = {"table_number": str(table_number), "table_summary": "",
              "schema_description": "", "row_interpretation": ""}
    label_map = {
        "TABLE_NUMBER:": "table_number",
        "TABLE_SUMMARY:": "table_summary",
        "SCHEMA_DESCRIPTION:": "schema_description",
        "ROW_INTERPRETATION:": "row_interpretation",
    }
    current = None
    buf = []
    for line in response.split("\n"):
        stripped = line.lstrip()
        matched_label = None
        for label, key in label_map.items():
            if stripped.startswith(label):
                matched_label = (label, key)
                break
        if matched_label:
            if current is not None:
                fields[current] = "\n".join(buf).strip()
            current = matched_label[1]
            buf = [stripped[len(matched_label[0]):].strip()]
        else:
            buf.append(line)
    if current is not None:
        fields[current] = "\n".join(buf).strip()
    return fields


def _enrich_table(llm, table_text, header_trail, preceding_prose, table_number):
    prompt = TABLE_ENRICHMENT_PROMPT.format(
        header_trail=header_trail or "(none)",
        preceding_prose=preceding_prose or "(none)",
        table=table_text,
        table_number=table_number,
    )
    response = llm.invoke(prompt).content.strip()
    return _parse_enrichment(response, table_number)


def _assemble_enrichment_block(enrichment, table_text, table_number):
    return (
        f"[Table {table_number}]\n\n"
        f"Summary:\n{enrichment['table_summary']}\n\n"
        f"Schema:\n{enrichment['schema_description']}\n\n"
        f"Rows:\n{enrichment['row_interpretation']}\n\n"
        f"Original Table:\n{table_text}"
    )


def _assemble_continuation_block(enrichment, table_text_partial, table_number, part, total_parts):
    return (
        f"[Table {table_number} -- continued, part {part} of {total_parts}]\n\n"
        f"Schema (continued):\n{enrichment['schema_description']}\n\n"
        f"Original Table (continued):\n{table_text_partial}"
    )


def _make_aware_length_function(encoder, placeholder_assembled_tokens):
    """Length function that counts placeholders as their full assembled token size."""
    def length(text):
        total = _count_tokens(text, encoder)
        for ph, assembled_size in placeholder_assembled_tokens.items():
            n = text.count(ph)
            if n:
                ph_size = _count_tokens(ph, encoder)
                total += n * (assembled_size - ph_size)
        return total
    return length


def _split_table_at_rows(enriched, header_trail, base_metadata, section_metadata,
                         chunk_size, encoder, table_index_in_section):
    """Split an oversized table into row-level sub-chunks.
    Returns a list of Document objects."""
    table_text = enriched["table_text"]
    enrichment = enriched["enrichment"]
    table_number = enriched["table_number"]

    lines = table_text.split("\n")
    if len(lines) < 3:
        block = _assemble_enrichment_block(enrichment, table_text, table_number)
        body = f"{header_trail}\n\n{block}".strip() if header_trail else block
        return [_make_table_doc(body, base_metadata, section_metadata,
                                 enriched, table_index_in_section,
                                 is_partial=False, part=None, total_parts=1,
                                 is_section_continuation=False)]

    header_row, separator_row, data_rows = lines[0], lines[1], lines[2:]

    parts_rows = []
    pending = []
    for row in data_rows:
        candidate_rows = pending + [row]
        candidate_table = "\n".join([header_row, separator_row] + candidate_rows)
        if not parts_rows:
            candidate_block = _assemble_enrichment_block(enrichment, candidate_table, table_number)
        else:
            candidate_block = _assemble_continuation_block(enrichment, candidate_table,
                                                            table_number, len(parts_rows) + 1, 99)
        body = f"{header_trail}\n\n{candidate_block}".strip() if header_trail else candidate_block
        if _count_tokens(body, encoder) <= chunk_size or not pending:
            pending.append(row)
        else:
            parts_rows.append(pending)
            pending = [row]
    if pending:
        parts_rows.append(pending)

    total_parts = len(parts_rows)
    docs = []
    for idx, rows in enumerate(parts_rows):
        part = idx + 1
        is_first = idx == 0
        is_last = idx == total_parts - 1
        partial_table = "\n".join([header_row, separator_row] + rows)

        if is_first:
            block = _assemble_enrichment_block(enrichment, partial_table, table_number)
        else:
            block = _assemble_continuation_block(enrichment, partial_table,
                                                  table_number, part, total_parts)

        header_for_part = _header_trail(section_metadata, continued=not is_first) if section_metadata else header_trail
        body = f"{header_for_part}\n\n{block}".strip() if header_for_part else block

        if not is_last:
            body = f"{body}\n\n[table continued...]"

        docs.append(_make_table_doc(
            body, base_metadata, section_metadata, enriched, table_index_in_section,
            is_partial=total_parts > 1, part=part if total_parts > 1 else None,
            total_parts=total_parts, is_section_continuation=not is_first,
        ))
    return docs


def _make_table_doc(page_content, base_metadata, section_metadata, enriched,
                    table_index_in_section, is_partial, part, total_parts,
                    is_section_continuation):
    metadata = {
        **base_metadata,
        **section_metadata,
        "is_continuation": is_section_continuation,
        "contains_table": True,
        "table_index": table_index_in_section,
        "table_number": enriched["table_number"],
        "table_is_partial": is_partial,
        "table_part": part,
        "table_summary": enriched["enrichment"]["table_summary"],
        "table_schema": enriched["enrichment"]["schema_description"],
    }
    return Document(page_content=page_content, metadata=metadata)


def _restore_placeholders_in_text(text, placeholder_to_enriched):
    for ph, enriched in placeholder_to_enriched.items():
        if ph in text:
            block = _assemble_enrichment_block(
                enriched["enrichment"], enriched["table_text"], enriched["table_number"]
            )
            text = text.replace(ph, block)
    return text


def _placeholders_in(text, placeholder_to_enriched):
    return [ph for ph in placeholder_to_enriched if ph in text]


def _section_to_chunks(section_text, section_metadata, base_metadata,
                       chunk_size, chunk_overlap, encoder, llm, doc_table_counter):
    """Split a section into chunks, treating every image block as its own
    atomic chunk. The section is segmented at image-block boundaries;
    prose segments go through the full markdown + table aware pipeline,
    and each image block becomes a single standalone Document."""
    if not IMAGE_BLOCK_RE.search(section_text):
        return _prose_section_to_chunks(
            section_text, section_metadata, base_metadata,
            chunk_size, chunk_overlap, encoder, llm, doc_table_counter)

    header_trail = _header_trail(section_metadata, continued=False)
    chunks = []
    pos = 0
    emitted = False
    for match in IMAGE_BLOCK_RE.finditer(section_text):
        prose = section_text[pos:match.start()].strip()
        if prose:
            chunks.extend(_prose_section_to_chunks(
                prose, section_metadata, base_metadata,
                chunk_size, chunk_overlap, encoder, llm, doc_table_counter))
            emitted = True
        chunks.append(_make_image_doc(
            match.group(0), section_metadata, base_metadata, header_trail,
            is_section_continuation=emitted))
        emitted = True
        pos = match.end()

    tail = section_text[pos:].strip()
    if tail:
        chunks.extend(_prose_section_to_chunks(
            tail, section_metadata, base_metadata,
            chunk_size, chunk_overlap, encoder, llm, doc_table_counter))
    return chunks


def _prose_section_to_chunks(section_text, section_metadata, base_metadata,
                             chunk_size, chunk_overlap, encoder, llm, doc_table_counter):
    header_trail = _header_trail(section_metadata, continued=False)

    masked_text, code_blocks = _mask_code_blocks(section_text)
    tables = _detect_tables(masked_text)

    # Enrich each table (LLM call A)
    placeholder_to_enriched = {}
    placeholder_assembled_tokens = {}
    for tbl_idx, (start, end, table_text) in enumerate(tables):
        table_number = doc_table_counter["next"]
        doc_table_counter["next"] += 1
        preceding_prose = _extract_preceding_prose(masked_text, start)
        enrichment = _enrich_table(llm, table_text, header_trail, preceding_prose, table_number)
        assembled = _assemble_enrichment_block(enrichment, table_text, table_number)
        ph = f"__TABLE_{table_number}__"
        placeholder_to_enriched[ph] = {
            "table_index": tbl_idx,
            "table_number": table_number,
            "table_text": table_text,
            "enrichment": enrichment,
            "assembled_tokens": _count_tokens(assembled, encoder),
        }
        placeholder_assembled_tokens[ph] = _count_tokens(assembled, encoder)

    # Replace each detected table in masked text with its registered placeholder.
    if tables:
        lines = masked_text.split("\n")
        out = []
        t_iter = iter(zip(tables, placeholder_to_enriched.keys()))
        nxt = next(t_iter, None)
        i = 0
        while i < len(lines):
            if nxt is not None and i == nxt[0][0]:
                out.append(nxt[1])
                i = nxt[0][1]
                nxt = next(t_iter, None)
            else:
                out.append(lines[i])
                i += 1
        section_text_with_phs = "\n".join(out)
    else:
        section_text_with_phs = masked_text

    section_text_with_phs = _restore_code_blocks(section_text_with_phs, code_blocks)

    length_fn = _make_aware_length_function(encoder, placeholder_assembled_tokens)

    full_text = f"{header_trail}\n\n{section_text_with_phs}".strip() if header_trail else section_text_with_phs

    # Case A: whole section fits in one chunk
    if length_fn(full_text) <= chunk_size:
        restored = _restore_placeholders_in_text(full_text, placeholder_to_enriched)
        phs_in_chunk = _placeholders_in(full_text, placeholder_to_enriched)
        if phs_in_chunk:
            first_enriched = placeholder_to_enriched[phs_in_chunk[0]]
            return [_make_table_doc(
                restored, base_metadata, section_metadata, first_enriched,
                table_index_in_section=first_enriched["table_index"],
                is_partial=False, part=None, total_parts=1,
                is_section_continuation=False,
            )]
        return [Document(
            page_content=restored,
            metadata={**base_metadata, **section_metadata, "is_continuation": False},
        )]

    # Case B: section exceeds chunk_size -> split with aware splitter
    token_splitter = _build_token_splitter(chunk_size, chunk_overlap, length_fn)
    sub_texts = token_splitter.split_text(section_text_with_phs)

    chunks = []
    section_cont_index = 0
    for sub_text in sub_texts:
        is_section_continuation = section_cont_index > 0
        header_for_sub = _header_trail(section_metadata, continued=is_section_continuation)

        phs_in_sub = _placeholders_in(sub_text, placeholder_to_enriched)
        oversized = [ph for ph in phs_in_sub
                     if placeholder_to_enriched[ph]["assembled_tokens"] > chunk_size]

        if oversized:
            for ph in phs_in_sub:
                idx = sub_text.find(ph)
                before = sub_text[:idx].strip()
                if before:
                    restored_before = _restore_placeholders_in_text(
                        before, {p: e for p, e in placeholder_to_enriched.items() if p != ph})
                    body = f"{header_for_sub}\n\n{restored_before}".strip() if header_for_sub else restored_before
                    chunks.append(Document(
                        page_content=body,
                        metadata={**base_metadata, **section_metadata,
                                  "is_continuation": is_section_continuation},
                    ))
                    is_section_continuation = True
                    header_for_sub = _header_trail(section_metadata, continued=True)

                enriched = placeholder_to_enriched[ph]
                if enriched["assembled_tokens"] > chunk_size:
                    table_docs = _split_table_at_rows(
                        enriched, header_for_sub, base_metadata, section_metadata,
                        chunk_size, encoder, enriched["table_index"])
                    chunks.extend(table_docs)
                else:
                    block = _assemble_enrichment_block(
                        enriched["enrichment"], enriched["table_text"], enriched["table_number"])
                    body = f"{header_for_sub}\n\n{block}".strip() if header_for_sub else block
                    chunks.append(_make_table_doc(
                        body, base_metadata, section_metadata, enriched,
                        enriched["table_index"], is_partial=False, part=None,
                        total_parts=1, is_section_continuation=is_section_continuation))
                is_section_continuation = True
                header_for_sub = _header_trail(section_metadata, continued=True)
                sub_text = sub_text[idx + len(ph):]
            after = sub_text.strip()
            if after:
                restored_after = _restore_placeholders_in_text(after, placeholder_to_enriched)
                body = f"{header_for_sub}\n\n{restored_after}".strip() if header_for_sub else restored_after
                chunks.append(Document(
                    page_content=body,
                    metadata={**base_metadata, **section_metadata,
                              "is_continuation": True},
                ))
        else:
            restored = _restore_placeholders_in_text(sub_text, placeholder_to_enriched)
            body = f"{header_for_sub}\n\n{restored}".strip() if header_for_sub else restored
            if phs_in_sub:
                first_enriched = placeholder_to_enriched[phs_in_sub[0]]
                chunks.append(_make_table_doc(
                    body, base_metadata, section_metadata, first_enriched,
                    first_enriched["table_index"], is_partial=False, part=None,
                    total_parts=1, is_section_continuation=is_section_continuation,
                ))
            else:
                chunks.append(Document(
                    page_content=body,
                    metadata={**base_metadata, **section_metadata,
                              "is_continuation": is_section_continuation},
                ))
        section_cont_index += 1

    return chunks


def _split_document(doc, header_splitter, chunk_size, chunk_overlap, encoder, llm, doc_table_counter):
    # Mask image blocks first so the header splitter never breaks one apart
    # (e.g. if vision-generated prose happened to contain a leading '#').
    masked_doc, image_blocks = _mask_image_blocks(doc.page_content)
    normalized_text = _normalize_numbered_headings(masked_doc)
    sections = header_splitter.split_text(normalized_text)
    if not sections:
        sections = [Document(page_content=masked_doc, metadata={})]
    chunks = []
    for section in sections:
        chunks.extend(_section_to_chunks(
            section_text=_restore_image_blocks(section.page_content, image_blocks),
            section_metadata=section.metadata,
            base_metadata=doc.metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoder=encoder,
            llm=llm,
            doc_table_counter=doc_table_counter,
        ))
    return chunks


def _summarize_document(llm, full_doc_text):
    prompt = DOC_SUMMARY_PROMPT.format(document=full_doc_text)
    return llm.invoke(prompt).content.strip()


def _summarize_chunk(llm, chunk_text):
    prompt = CHUNK_SUMMARY_PROMPT.format(chunk=chunk_text)
    return llm.invoke(prompt).content.strip()


def _synthesize_context(llm, doc_summary, chunk_summary):
    prompt = CONTEXT_SYNTHESIS_PROMPT.format(
        doc_summary=doc_summary, chunk_summary=chunk_summary,
    )
    return llm.invoke(prompt).content.strip()


def _synthesize_image_context(llm, doc_summary, image_metadata):
    """Build the 50-70 token [Context] preamble for an image chunk: overall
    document summary + what the image conveys + the image's relation to the
    document. Driven by the Vision-LLM fields already on the chunk metadata,
    so no extra chunk-summary call is needed."""
    prompt = IMAGE_CONTEXT_SYNTHESIS_PROMPT.format(
        doc_summary=doc_summary or "(none)",
        image_description=image_metadata.get("image_description", "") or "(none)",
        image_purpose=image_metadata.get("image_purpose", "") or "(none)",
        image_key_insights=image_metadata.get("image_key_insights", "") or "(none)",
    )
    return llm.invoke(prompt).content.strip()


def chunk_documents(docs, chunk_size=CHUNK_SIZE_TOKENS, chunk_overlap=CHUNK_OVERLAP_TOKENS):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing or unset in .env -- required for chunk context summaries."
        )

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=True,
    )
    encoder = tiktoken.get_encoding(ENCODING_NAME)
    table_llm = ChatOpenAI(model=TABLE_MODEL, temperature=0)
    context_llm = ChatOpenAI(model=CONTEXT_MODEL, temperature=0)

    doc_text_by_source = {d.metadata.get("source"): d.page_content for d in docs}

    raw_chunks = []
    for doc in docs:
        doc_table_counter = {"next": 1}
        raw_chunks.extend(_split_document(
            doc, header_splitter, chunk_size, chunk_overlap, encoder, table_llm, doc_table_counter,
        ))

    doc_summary_by_source = {
        source: _summarize_document(context_llm, text)
        for source, text in doc_text_by_source.items()
        if text
    }

    enriched_chunks = []
    for chunk in raw_chunks:
        source = chunk.metadata.get("source")
        doc_summary = doc_summary_by_source.get(source, "")
        if chunk.metadata.get("is_image"):
            # Image chunks get an image-aware preamble (doc summary + what the
            # image conveys + its relation to the document) from the Vision
            # fields already on the metadata -- no separate chunk summary.
            chunk_summary = chunk.metadata.get("image_description", "")
            context = _synthesize_image_context(context_llm, doc_summary, chunk.metadata)
        else:
            chunk_summary = _summarize_chunk(context_llm, chunk.page_content)
            context = _synthesize_context(context_llm, doc_summary, chunk_summary)
        new_content = f"[Context] {context}\n\n{chunk.page_content}"
        enriched_chunks.append(Document(
            page_content=new_content,
            metadata={
                **chunk.metadata,
                "doc_summary": doc_summary,
                "chunk_summary": chunk_summary,
                "context_summary": context,
            },
        ))

    return enriched_chunks


# ----------------------------------------------------------------------------
# Parent-child chunking
# ----------------------------------------------------------------------------

def _strip_context_preamble(text):
    """Remove a leading ``[Context] ...\\n\\n`` block, if present."""
    if not text.startswith("[Context]"):
        return text
    idx = text.find("\n\n")
    if idx == -1:
        return text
    return text[idx + 2:]


def _synthesize_child_context(llm, parent_context, child_summary):
    prompt = CHILD_CONTEXT_SYNTHESIS_PROMPT.format(
        parent_context=parent_context, child_summary=child_summary,
    )
    return llm.invoke(prompt).content.strip()


def _split_body_into_header_and_content(body):
    """Split a stripped chunk body into ``(header_trail, content)``.
    ``header_trail`` is the leading contiguous block of ATX header lines
    (each non-empty line begins with ``#``). Returns ``("", body)`` when
    no leading header trail is present."""
    parts = body.split("\n\n", 1)
    head = parts[0]
    head_lines = [ln for ln in head.split("\n") if ln.strip()]
    if head_lines and all(ln.lstrip().startswith("#") for ln in head_lines):
        return head, (parts[1] if len(parts) > 1 else "")
    return "", body


def _merge_leaf_bodies(leaves):
    """Concatenate the bodies of consecutive same-section leaves into a
    parent body. The first leaf's header trail is kept once; subsequent
    leaves' duplicate header trails (including ``(continued)`` variants)
    are stripped before concatenation."""
    if not leaves:
        return ""
    bodies = [_strip_context_preamble(l.page_content) for l in leaves]
    first_header, first_content = _split_body_into_header_and_content(bodies[0])
    contents = [first_content]
    for body in bodies[1:]:
        _, content = _split_body_into_header_and_content(body)
        contents.append(content)
    merged = "\n\n".join(c for c in contents if c.strip())
    return f"{first_header}\n\n{merged}".strip() if first_header else merged


def _section_key(metadata):
    return tuple(metadata.get(h) for h in ("h1", "h2", "h3", "h4", "h5", "h6"))


def _group_leaves_into_parents(leaves, encoder, parent_size):
    """Group consecutive leaves that share the same source + section
    header trail into parents, greedily packing up to ``parent_size``
    tokens (measured on stripped bodies, ignoring the [Context] preamble).
    A single leaf that already exceeds ``parent_size`` becomes its own
    parent."""
    groups = []
    current = []
    current_tokens = 0
    current_key = None

    for leaf in leaves:
        body = _strip_context_preamble(leaf.page_content)
        body_tokens = _count_tokens(body, encoder)
        key = (leaf.metadata.get("source"), _section_key(leaf.metadata))

        # An image is an atomic unit: it always forms its own parent and is
        # never merged with surrounding prose.
        if leaf.metadata.get("is_image"):
            if current:
                groups.append(current)
            groups.append([leaf])
            current = []
            current_tokens = 0
            current_key = None
            continue

        if not current:
            current = [leaf]
            current_tokens = body_tokens
            current_key = key
            continue

        same_section = key == current_key
        fits = current_tokens + body_tokens <= parent_size
        if same_section and fits:
            current.append(leaf)
            current_tokens += body_tokens
        else:
            groups.append(current)
            current = [leaf]
            current_tokens = body_tokens
            current_key = key

    if current:
        groups.append(current)
    return groups


def build_parent_and_child_chunks(
    docs,
    parent_chunk_size=CHUNK_SIZE_TOKENS,
    parent_chunk_overlap=CHUNK_OVERLAP_TOKENS,
    child_chunk_size=CHILD_CHUNK_SIZE_TOKENS,
    child_chunk_overlap=CHILD_CHUNK_OVERLAP_TOKENS,
):
    """Build the full parent-child chunk hierarchy.

    Children are produced by running the full markdown + table aware
    chunker at ``child_chunk_size`` tokens, so every child gets:
    independent table detection, per-table LLM enrichment, row-level
    splitting of oversized tables (with header + separator repeated
    on every continuation), and a 3-step contextual preamble.

    Parents are then formed by greedily aggregating consecutive
    same-section children up to ``parent_chunk_size`` tokens.
    Section boundaries are never crossed. Each parent gets a fresh
    3-step [Context] preamble computed from its merged body and a
    UUID stored under ``parent_id``. Parents live in an
    ``InMemoryStore`` keyed by that UUID.

    Each child is finally re-stamped with:
      * ``parent_id`` pointing back to its parent
      * a parent-aware [Context] preamble (covers parent context, the
        child's own content, and the child's role within the parent)
      * ``child_index`` / ``child_total`` within its parent

    Returns ``(parent_store, parents, children)``. Children are
    intended for embedding and vector-database storage; parents are
    intended for in-memory lookup by ``parent_id`` at retrieval time.
    """
    leaves = chunk_documents(
        docs,
        chunk_size=child_chunk_size,
        chunk_overlap=child_chunk_overlap,
    )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing or unset in .env -- required for parent context summaries."
        )

    encoder = tiktoken.get_encoding(ENCODING_NAME)
    context_llm = ChatOpenAI(model=CONTEXT_MODEL, temperature=0)

    # Reuse the per-source doc summaries that `chunk_documents` already
    # produced and stamped onto every leaf's metadata. No extra LLM calls.
    doc_summary_by_source = {}
    for leaf in leaves:
        src = leaf.metadata.get("source")
        ds = leaf.metadata.get("doc_summary")
        if src and ds and src not in doc_summary_by_source:
            doc_summary_by_source[src] = ds

    groups = _group_leaves_into_parents(leaves, encoder, parent_chunk_size)

    inherited_section_keys = ("source", "h1", "h2", "h3", "h4", "h5", "h6")

    parent_store = InMemoryStore()
    parents = []
    children = []

    for group in groups:
        first = group[0]
        source = first.metadata.get("source")

        merged_body = _merge_leaf_bodies(group)
        doc_summary = doc_summary_by_source.get(source, "")
        is_image_parent = len(group) == 1 and first.metadata.get("is_image")
        if is_image_parent:
            parent_chunk_summary = first.metadata.get("image_description", "")
            parent_context = _synthesize_image_context(
                context_llm, doc_summary, first.metadata)
        else:
            parent_chunk_summary = _summarize_chunk(context_llm, merged_body)
            parent_context = _synthesize_context(context_llm, doc_summary, parent_chunk_summary)
        parent_content = f"[Context] {parent_context}\n\n{merged_body}"

        parent_id = str(uuid.uuid4())

        # Build children first so their chunk IDs can be stamped on the parent.
        group_children = []
        child_chunk_ids = []
        for i, leaf in enumerate(group):
            chunk_id = str(uuid.uuid4())
            child_chunk_ids.append(chunk_id)

            leaf_body = _strip_context_preamble(leaf.page_content)
            if leaf.metadata.get("is_image"):
                # Image child: relate the image directly to the overall
                # document (doc summary + image content + relation), 50-70 tok.
                child_chunk_summary = leaf.metadata.get("image_description", "")
                child_context = _synthesize_image_context(
                    context_llm, doc_summary, leaf.metadata)
            else:
                child_chunk_summary = leaf.metadata.get("chunk_summary") or \
                    _summarize_chunk(context_llm, leaf_body)
                child_context = _synthesize_child_context(
                    context_llm, parent_context, child_chunk_summary,
                )
            child_content = f"[Context] {child_context}\n\n{leaf_body}"

            child_metadata = {
                **{k: v for k, v in leaf.metadata.items() if k != "doc_summary"},
                "chunk_id": chunk_id,
                "parent_id": parent_id,
                "parent_context_summary": parent_context,
                "child_index": i,
                "child_total": len(group),
                "chunk_summary": child_chunk_summary,
                "context_summary": child_context,
            }
            group_children.append(Document(page_content=child_content, metadata=child_metadata))

        parent_metadata = {
            **{k: first.metadata[k] for k in inherited_section_keys if k in first.metadata},
            "parent_id": parent_id,
            "chunk_id": parent_id,
            "child_chunk_ids": list(child_chunk_ids),
            "child_count": len(group),
            "doc_summary": doc_summary,
            "chunk_summary": parent_chunk_summary,
            "context_summary": parent_context,
        }
        if all(l.metadata.get("contains_table") for l in group):
            parent_metadata["contains_table"] = True
            table_numbers = [l.metadata.get("table_number") for l in group
                             if l.metadata.get("table_number") is not None]
            if table_numbers:
                parent_metadata["table_numbers"] = sorted(set(table_numbers))

        # An image leaf is its own parent; carry its image metadata up so
        # retrieval/UI can flag the parent as an image chunk.
        if len(group) == 1 and first.metadata.get("is_image"):
            for k in ("is_image", "contains_image", "image_id",
                      "image_description", "image_context", "image_purpose",
                      "image_ocr_text", "image_key_insights"):
                if first.metadata.get(k) is not None:
                    parent_metadata[k] = first.metadata[k]

        parents.append(Document(page_content=parent_content, metadata=parent_metadata))
        children.extend(group_children)

    parent_store.mset([(p.metadata["parent_id"], p) for p in parents])
    return parent_store, parents, children


def save_chunks_to_jsonl(parents, children, root_dir=None):
    """Persist parents and children to ``parent_chunks.jsonl`` and
    ``child_chunks.jsonl`` under ``root_dir`` (defaults to the script's
    directory). Returns ``(parent_path, child_path)``."""
    import json as _json
    base = root_dir or os.path.dirname(__file__)
    parent_out = os.path.join(base, "parent_chunks.jsonl")
    with open(parent_out, "w", encoding="utf-8") as f:
        for i, p in enumerate(parents):
            f.write(_json.dumps({
                "chunk_index": i,
                "parent_id": p.metadata.get("parent_id"),
                "child_chunk_ids": p.metadata.get("child_chunk_ids", []),
                "page_content": p.page_content,
                "metadata": p.metadata,
            }, ensure_ascii=False) + "\n")
    child_out = os.path.join(base, "child_chunks.jsonl")
    with open(child_out, "w", encoding="utf-8") as f:
        for i, c in enumerate(children):
            f.write(_json.dumps({
                "chunk_index": i,
                "chunk_id": c.metadata.get("chunk_id"),
                "parent_id": c.metadata.get("parent_id"),
                "child_index": c.metadata.get("child_index"),
                "page_content": c.page_content,
                "metadata": c.metadata,
            }, ensure_ascii=False) + "\n")
    return parent_out, child_out


if __name__ == "__main__":
    from directory_loader import load_directory

    folder = r"C:\Users\mukhe\OneDrive\Desktop\Books"
    docs = load_directory(folder, force_reload=True)

    parent_store, parents, children = build_parent_and_child_chunks(docs)

    print(f"\nInput documents:    {len(docs)}")
    print(f"Parent chunks:      {len(parents)}  (<= {CHUNK_SIZE_TOKENS} tokens, table-aware)")
    print(f"Child chunks:       {len(children)} (<= {CHILD_CHUNK_SIZE_TOKENS} tokens, markdown-aware)")
    print(f"Parent overlap:     {CHUNK_OVERLAP_TOKENS} tokens (within oversized non-table sections)")
    print(f"Child overlap:      {CHILD_CHUNK_OVERLAP_TOKENS} tokens (within oversized sections of a parent)")
    print(f"Context preamble:   50-70 tokens (parent + child; prepended)\n")

    parent_out, child_out = save_chunks_to_jsonl(parents, children)
    print(f"Saved {len(parents)} parent chunks to {parent_out}")
    print(f"Saved {len(children)} child chunks to {child_out}\n")

    for i, p in enumerate(parents):
        print(f"--------- Parent {i + 1} (parent_id={p.metadata.get('parent_id')}) ---------")
        print(f"Source: {p.metadata.get('source', '?')}")
        print(f"Children ({p.metadata.get('child_count')}): {p.metadata.get('child_chunk_ids')}")
        if p.metadata.get("contains_table"):
            print(f"Contains tables: {p.metadata.get('table_numbers')}")
        print(f"Length: {len(p.page_content)} chars")
        print()

    for i, c in enumerate(children):
        print(f"--------- Child {i + 1} (chunk_id={c.metadata.get('chunk_id')}) ---------")
        print(f"Parent: {c.metadata.get('parent_id')}")
        print(f"Source: {c.metadata.get('source', '?')}")
        if c.metadata.get("contains_table"):
            extra = f" (partial part {c.metadata.get('table_part')})" if c.metadata.get("table_is_partial") else ""
            print(f"Contains Table {c.metadata.get('table_number')}{extra}")
        if c.metadata.get("is_continuation"):
            print("(continuation child)")
        print(f"Child {c.metadata.get('child_index')}/{c.metadata.get('child_total')}")
        print(f"Length: {len(c.page_content)} chars")
        print(c.page_content)
        print()
