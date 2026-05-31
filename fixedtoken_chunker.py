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

import tiktoken
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

load_dotenv()

CHUNK_SIZE_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 10
ENCODING_NAME = "cl100k_base"
CONTEXT_MODEL = "gpt-4o-mini"

HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
    ("#####", "h5"),
    ("######", "h6"),
]

CONTEXT_PROMPT = """You write very short contextual summaries.

<document>
{document}
</document>

<chunk>
{chunk}
</chunk>

Write ONE contextual summary of strictly 50 to 60 tokens that states:
1) what the overall document is about, and
2) what this specific chunk represents within that document.

Output only the summary text. No labels, no quotes, no preamble."""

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
    normalized_text = _normalize_numbered_headings(doc.page_content)
    sections = header_splitter.split_text(normalized_text)
    if not sections:
        sections = [Document(page_content=doc.page_content, metadata={})]
    chunks = []
    for section in sections:
        chunks.extend(_section_to_chunks(
            section_text=section.page_content,
            section_metadata=section.metadata,
            base_metadata=doc.metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoder=encoder,
            llm=llm,
            doc_table_counter=doc_table_counter,
        ))
    return chunks


def _generate_context(llm, full_doc_text, chunk_text):
    prompt = CONTEXT_PROMPT.format(document=full_doc_text, chunk=chunk_text)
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
    llm = ChatOpenAI(model=CONTEXT_MODEL, temperature=0)

    doc_text_by_source = {d.metadata.get("source"): d.page_content for d in docs}

    raw_chunks = []
    for doc in docs:
        doc_table_counter = {"next": 1}
        raw_chunks.extend(_split_document(
            doc, header_splitter, chunk_size, chunk_overlap, encoder, llm, doc_table_counter,
        ))

    enriched_chunks = []
    for chunk in raw_chunks:
        source = chunk.metadata.get("source")
        full_text = doc_text_by_source.get(source, "")
        context = _generate_context(llm, full_text, chunk.page_content)
        new_content = f"[Context] {context}\n\n{chunk.page_content}"
        enriched_chunks.append(Document(
            page_content=new_content,
            metadata={**chunk.metadata, "context_summary": context},
        ))

    return enriched_chunks


if __name__ == "__main__":
    import json
    from directory_loader import load_directory

    folder = r"C:\Users\mukhe\OneDrive\Desktop\Books"
    docs = load_directory(folder, force_reload=True)
    chunks = chunk_documents(docs)

    print(f"\nInput documents: {len(docs)}")
    print(f"Output chunks:   {len(chunks)}")
    print(f"Chunk body:      <= {CHUNK_SIZE_TOKENS} tokens (markdown sections + tables respected)")
    print(f"Sub-chunk overlap: {CHUNK_OVERLAP_TOKENS} tokens (only within oversized non-table sections)")
    print(f"Context summary: 50-60 tokens (prepended)\n")

    out_path = os.path.join(os.path.dirname(__file__), "chunks.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            f.write(json.dumps({
                "chunk_index": i,
                "page_content": chunk.page_content,
                "metadata": chunk.metadata,
            }, ensure_ascii=False) + "\n")
    print(f"Saved {len(chunks)} chunks to {out_path}\n")

    for i, chunk in enumerate(chunks):
        print(f"--------- Chunk {i + 1} ---------")
        print(f"Source: {chunk.metadata.get('source', '?')}")
        if chunk.metadata.get("contains_table"):
            extra = f" (partial part {chunk.metadata.get('table_part')})" if chunk.metadata.get("table_is_partial") else ""
            print(f"Contains Table {chunk.metadata.get('table_number')}{extra}")
        if chunk.metadata.get("is_continuation"):
            sub_idx = chunk.metadata.get("sub_chunk_index")
            sub_total = chunk.metadata.get("sub_chunk_total")
            if sub_idx is not None and sub_total is not None:
                print(f"Sub-chunk: {sub_idx}/{sub_total - 1} (continuation)")
        print(f"Length: {len(chunk.page_content)} chars")
        print(chunk.page_content)
        print()
