---
name: fixedtoken-chunker
description: Generate a markdown-aware token-based chunker script (fixedtoken_chunker.py) that splits LangChain Document objects into chunks respecting markdown section boundaries (H1-H6) and markdown tables. It normalizes PDF-style numbered headings into ATX headers, masks fenced code blocks before table detection, enriches every detected table with an LLM-generated summary + schema + row interpretation, row-splits oversized tables while repeating the header row on continuations, and prepends each chunk with a 50-60 token LLM-generated contextual summary. Invoke when the user wants to scaffold a structure-aware, table-aware chunking + contextual-retrieval pipeline.
---

# 1. Skill Name

**fixedtoken-chunker** — scaffolds `fixedtoken_chunker.py`, a markdown-aware, table-aware token-based chunker. It normalizes PDF-style numbered headings (e.g. `2. Career and Inventions`, `1.2 Education`) into ATX markdown headers, splits documents on H1–H6 boundaries, detects every markdown table in each section, calls the LLM once per table to produce a structured enrichment block (summary / schema / row interpretation), substitutes each table with a placeholder whose length function counts as the enrichment block's full token size, sub-chunks oversized sections with `RecursiveCharacterTextSplitter` while preserving header context, row-splits oversized tables at row boundaries (repeating header + separator rows on every continuation), and prepends a 50-60 token contextual summary to every chunk. Output is also persisted to `chunks.jsonl` for downstream indexing.

# 2. When to Use Skill

Use this skill when the user asks for any of the following:

- "Create a markdown-aware chunker"
- "Build a token-based chunker that handles tables"
- "Add contextual chunking / contextual retrieval to my pipeline"
- "Chunk documents while respecting section headings and tables"
- "Scaffold a chunker that works with my directory loader"
- "I need chunks where tables get summarized and never split mid-row"
- "Handle PDFs whose section headings are numbered (1, 1.1, 2.3.1...) instead of `#`"

The user must provide **one input**: an absolute folder path on the local filesystem (the same path used by the `directory-loader` skill — chunker reads documents loaded by `load_directory`). Token sizes, overlap, and model name use sensible defaults but can be overridden.

# 3. Key Features

- **Markdown section awareness:** `MarkdownHeaderTextSplitter` carves documents on H1–H6 boundaries before any token-level splitting
- **PDF-style numbered-heading normalization:** lines like `2. Career and Inventions` or `1.2 Education` are rewritten as ATX headers (`##`, `###`, …) so PDF-extracted prose is treated as structured markdown. Heading level = depth of the number (`2` → H1, `1.2` → H2, `1.2.1` → H3, capped at H6). Heuristics filter false positives (sentence-style lines ending in punctuation, lines > 80 chars, table rows)
- **No cross-section overlap:** each section is processed independently; chunk boundaries always coincide with section boundaries
- **Header hierarchy preserved on every sub-chunk:** the full header trail (`# Main\n## Sub\n### Detail`) is prepended; the deepest header is marked `(continued)` on every continuation sub-chunk
- **Markdown table detection:** every table (header row + separator row + data rows) is located in each section after fenced code blocks are masked, so pipes inside code never trigger false detection
- **Per-table LLM enrichment (one call per table):** produces a four-section block — `TABLE_NUMBER`, `TABLE_SUMMARY` (3–5 sentence prose), `SCHEMA_DESCRIPTION` (numbered list, one entry per column with data type + role), `ROW_INTERPRETATION` (what each row represents, whether ordered, whether totals/subtotals exist, row count). The header trail and up to three preceding sentences of prose are passed to the LLM as context
- **Placeholder-aware length function:** every detected table is replaced with a short `__TABLE_N__` placeholder in the section text, but the custom length function counts each placeholder as its full assembled enrichment block's token size. The recursive splitter's chunk-boundary decisions therefore reflect the real (expanded) chunk size, not the placeholder's literal length
- **Tables never split mid-row:** if a table's assembled block alone exceeds `chunk_size`, the table is split at row boundaries. The first sub-chunk carries the full enrichment block; every continuation sub-chunk carries the schema and a `[Table N -- continued, part X of Y]` label; every continuation repeats the header + separator rows
- **Code-block safety:** fenced code blocks are masked before table detection and restored afterwards — `#` and `|` characters inside code are never misinterpreted
- **Plain-text fallback:** documents without any recognized headers are treated as a single implicit section and sub-chunked normally
- **Token-measured splits:** chunk size and overlap measured in tiktoken tokens (`cl100k_base` by default)
- **Natural boundary preservation within sub-chunks:** separator priority `["\n\n", "\n", ". ", " ", ""]` means sub-chunk splits land on paragraph → line → sentence → word breaks
- **Default chunk size:** 800 tokens with 10-token overlap (overlap only applies *within* a sub-chunked non-table section)
- **Contextual summaries:** every chunk gets a 50–60 token `[Context]` preamble generated by `gpt-4o-mini` that explains (a) what the source document is about, (b) what role the chunk plays within it
- **Rich metadata:** each output `Document` carries `source`, header levels (`h1`–`h6`), `is_continuation`, `context_summary`, plus — for table-bearing chunks — `contains_table`, `table_index`, `table_number`, `table_is_partial`, `table_part`, `table_summary`, `table_schema`
- **JSONL output:** running the script saves all chunks as one JSON object per line to `chunks.jsonl` at the project root, in addition to printing each chunk
- **Fail-fast on missing API key:** raises a clear error if `OPENAI_API_KEY` is missing from `.env`

# 4. How It Works

When invoked, this skill:

1. Reads the folder path provided by the user.
2. Verifies `python-dotenv`, `langchain-openai`, `langchain-text-splitters`, `langchain-core`, and `tiktoken` are installed (instruct the user to `pip install` any missing packages).
3. Writes `fixedtoken_chunker.py` at the project root with the structure below.
4. Hardcodes the user's path into the `__main__` block so the script is runnable with `python fixedtoken_chunker.py`.
5. Reminds the user to populate `OPENAI_API_KEY` in `.env` (creating it if absent).

**Per-document pipeline:**

```
Document
   │
   ▼
_normalize_numbered_headings  (PDF "2. Career..." → "# 2 Career...")
   │
   ▼
MarkdownHeaderTextSplitter (H1–H6)
   │
   ▼
List[Section]   ── empty? fallback to one implicit section ──┐
   │                                                          │
   ▼                                                          │
For each section:                                            │
   1. mask fenced code blocks                                │
   2. detect every markdown table                            │
   3. for each table: LLM call → enrichment block            │
   4. replace table text with __TABLE_N__ placeholders       │
   5. restore code blocks                                    │
   │                                                          │
   ▼                                                          │
placeholder-aware length_fn(section) ≤ chunk_size?           │
   │                                                          │
   ├── yes → 1 chunk = [header_trail + section_with_tables_restored]
   │
   └── no  → RecursiveCharacterTextSplitter (placeholder-aware length)
              │
              ▼
            For each sub-chunk:
              • restore non-oversized tables inline
              • if any table's assembled block > chunk_size:
                    split that table at row boundaries
                    (header+separator repeated on every part,
                     enrichment on first part, schema on rest)
              • prepend header trail (deepest header marked
                "(continued)" on every continuation)
   │
   ▼
For each chunk: LLM (gpt-4o-mini) → 50-60 token [Context] → prepend
   │
   ▼
List[enriched Document]  → also written to chunks.jsonl
```

**Generated file template (key parts only — full file is ~680 lines):**

```python
"""Markdown-aware token-based chunker for LangChain Document objects
with table-aware sub-chunking and per-table LLM enrichment."""

import os
import re
import json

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
    ("#", "h1"), ("##", "h2"), ("###", "h3"),
    ("####", "h4"), ("#####", "h5"), ("######", "h6"),
]

CONTEXT_PROMPT = """You write very short contextual summaries.
<document>{document}</document>
<chunk>{chunk}</chunk>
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

Produce output in EXACTLY this format with EXACTLY these four labels:

TABLE_NUMBER: {table_number}
TABLE_SUMMARY: <3-5 sentences in plain prose>
SCHEMA_DESCRIPTION: <numbered list, one entry per column>
ROW_INTERPRETATION: <what each row represents, ordering, totals, row count>"""

TABLE_LINE_RE       = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEP_RE        = re.compile(r"^\s*\|[\s\-:|]+\|\s*$")
FENCE_RE            = re.compile(r"^\s*```")
PLACEHOLDER_RE      = re.compile(r"__TABLE_\d+__|__CODE_\d+__")
NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-Z][^\n]{0,80})\s*$")


def _normalize_numbered_headings(text): ...
def _mask_code_blocks(text):           ...
def _detect_tables(text):              ...
def _extract_preceding_prose(...):     ...
def _enrich_table(llm, ...):           ...        # one LLM call per table
def _assemble_enrichment_block(...):   ...
def _assemble_continuation_block(...): ...
def _make_aware_length_function(...):  ...        # placeholder-aware tokens
def _split_table_at_rows(...):         ...        # row-level continuation
def _section_to_chunks(...):           ...
def _split_document(...):              ...
def _generate_context(llm, doc, chunk):...        # [Context] preamble


def chunk_documents(docs, chunk_size=CHUNK_SIZE_TOKENS,
                    chunk_overlap=CHUNK_OVERLAP_TOKENS):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing or unset in .env -- required for chunk context summaries."
        )

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON, strip_headers=True,
    )
    encoder = tiktoken.get_encoding(ENCODING_NAME)
    llm = ChatOpenAI(model=CONTEXT_MODEL, temperature=0)

    doc_text_by_source = {d.metadata.get("source"): d.page_content for d in docs}

    raw_chunks = []
    for doc in docs:
        doc_table_counter = {"next": 1}
        raw_chunks.extend(_split_document(
            doc, header_splitter, chunk_size, chunk_overlap,
            encoder, llm, doc_table_counter,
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
    from directory_loader import load_directory

    folder = r"<USER_PROVIDED_PATH>"
    docs = load_directory(folder)
    chunks = chunk_documents(docs)

    print(f"\nInput documents: {len(docs)}")
    print(f"Output chunks:   {len(chunks)}")
    print(f"Chunk body:      <= {CHUNK_SIZE_TOKENS} tokens (sections + tables respected)")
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
            extra = f" (partial part {chunk.metadata.get('table_part')})" \
                    if chunk.metadata.get("table_is_partial") else ""
            print(f"Contains Table {chunk.metadata.get('table_number')}{extra}")
        if chunk.metadata.get("is_continuation"):
            print("(continuation chunk)")
        print(f"Length: {len(chunk.page_content)} chars")
        print(chunk.page_content)
        print()
```

Substitute `<USER_PROVIDED_PATH>` with the path supplied by the user. Use a Windows raw string (`r"..."`) so backslashes are not interpreted as escapes.

**Run with:**
```powershell
python fixedtoken_chunker.py
```

**Or import programmatically:**
```python
from directory_loader import load_directory
from fixedtoken_chunker import chunk_documents

docs = load_directory(r"C:\path\to\folder")
chunks = chunk_documents(docs)
```

# 5. Edge Cases

| Case | Behavior |
|------|----------|
| `OPENAI_API_KEY` missing or still placeholder | Raises `RuntimeError` before any splitting work, with a clear message |
| `.env` file absent | `load_dotenv()` is a no-op; falls back to process env. If still missing, raises as above |
| Document has no markdown headers and no numbered-heading lines | Treated as a single implicit section, sub-chunked if oversized |
| PDF with numbered headings (`2. Career`, `1.2 Education`) | Normalized to ATX headers and split into sections; level = depth of the number, capped at H6 |
| Numbered-heading-like sentence (e.g. `1. The first time I came here.`) | Filtered out (ends with sentence punctuation, > 80 chars, or matches a table row) — left as plain content |
| Document smaller than `chunk_size` tokens | Produces a single chunk; context summary still generated |
| Document with no text (empty PDF, blank txt) | Splitter returns 0 sections / chunks for that source; no LLM call made |
| Single non-table section exceeds `chunk_size` | Sub-chunked with 10-token overlap; header trail prepended; deepest header marked `(continued)` on every continuation |
| Section contains a table whose enrichment block alone exceeds `chunk_size` | Table is row-split: first part carries full enrichment block, every continuation repeats header + separator rows and carries schema + `[Table N -- continued, part X of Y]` label |
| Markdown table with no data rows (header + separator only) | Treated as a single tiny "table"; one enriched chunk produced |
| Fenced code block containing `|` characters | Masked before table detection — never misidentified as a table |
| Fenced code block containing `#` characters | Markdown header splitter does not split inside code blocks; code stays atomic |
| PDF where a table was rendered without `|` pipes (PDFMiner flattening) | The table-detection regex does not match — the content is treated as ordinary prose and chunked along section/sentence boundaries. No `contains_table` metadata, no LLM enrichment call. To capture such tables, the source PDF must preserve pipes or you must post-process the loader output |
| Malformed header (`#NoSpace`) | Not recognized as a header; treated as regular content |
| Empty section (header with no body before next header) | Header still included as a (very small) section/chunk |
| Headers that jump levels (H1 → H4) | Handled — H4 just becomes the deepest level in the trail; missing intermediate levels are not synthesized |
| Setext-style headers (`===` / `---` underlines) | Not recognized; use ATX (`#`) style for header awareness. Setext underlines coincidentally matching `TABLE_SEP_RE` are safe — table detection requires a real `|`-bracketed row before the separator |
| Non-ASCII text and emoji | Handled — tiktoken `cl100k_base` covers all Unicode |
| Source path missing from `doc_text_by_source` | Empty document text is passed to the LLM; summary is less informative but no crash |
| LLM returns enrichment with missing label | `_parse_enrichment` leaves that field as an empty string; chunk is still emitted, just with thinner table metadata |
| LLM returns context summary slightly outside the 50-60 token window | Used as-is; the model may drift ±5 tokens |
| OpenAI rate limit or network error | `llm.invoke` raises; the run aborts. Wrap in try/except if partial results are acceptable |
| Very large document (thousands of tokens) | Full text is passed in every per-chunk context call **and** per-table enrichment call — input cost grows. See Advanced Configuration for caching strategies |

# 6. Advanced Configuration

**Tune chunk size / overlap.**

```python
chunks = chunk_documents(docs, chunk_size=400, chunk_overlap=40)
```

**Restrict which header levels create boundaries.** Edit `HEADERS_TO_SPLIT_ON` (e.g. H1/H2 only):

```python
HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2")]
```

**Disable numbered-heading normalization.** Bypass `_normalize_numbered_headings` if your source documents have numbered prose that should NOT be treated as headings (e.g. a legal contract with numbered clauses):

```python
def _split_document(doc, header_splitter, ...):
    sections = header_splitter.split_text(doc.page_content)  # raw, no normalization
    ...
```

**Tighten the numbered-heading heuristics.** The default accepts lines that start with `<digits>(.digits)* <Capital ...>` and are ≤ 80 characters. To accept only top-level numbers (`1.`, `2.`, …) and reject sub-numbers, replace `NUMBERED_HEADING_RE`:

```python
NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+)\.\s+([A-Z][^\n]{0,80})\s*$")
```

**Swap the context-generation model.** Edit `CONTEXT_MODEL`:

```python
CONTEXT_MODEL = "gpt-4.1-mini"   # newer / cheaper
CONTEXT_MODEL = "gpt-4o"         # higher quality, higher cost
```

**Use Anthropic for context generation.** Replace `ChatOpenAI` with `ChatAnthropic` — particularly worthwhile here because prompt caching can hit on the per-document context block across every chunk of that document:

```python
# pip install langchain-anthropic
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-haiku-4-5-20251001", temperature=0)
```

**Use separate models for table enrichment vs. context summaries.** Table enrichment benefits more from a stronger model (one call per table) while context summaries are run per chunk (cost-sensitive):

```python
context_llm   = ChatOpenAI(model="gpt-4o-mini", temperature=0)
table_llm     = ChatOpenAI(model="gpt-4o",      temperature=0)
# then pass `table_llm` into _enrich_table and `context_llm` into _generate_context
```

**Cache the per-document context once.** For very long documents, generate a one-shot doc summary and reuse it in every chunk's context prompt:

```python
doc_summary_cache = {}
for chunk in raw_chunks:
    source = chunk.metadata.get("source")
    if source not in doc_summary_cache:
        doc_summary_cache[source] = llm.invoke(
            f"Summarize this document in 30 tokens:\n{doc_text_by_source[source]}"
        ).content.strip()
```

**Parallelize LLM calls.** Per-chunk and per-table calls are I/O bound — wrap in a `ThreadPoolExecutor` for ~5–10× speedup:

```python
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=8) as ex:
    contexts = list(ex.map(
        lambda c: _generate_context(llm,
            doc_text_by_source[c.metadata["source"]], c.page_content),
        raw_chunks,
    ))
```

**Change the encoder.** `cl100k_base` matches GPT-4 / GPT-3.5; for GPT-4o models specifically use `o200k_base`:

```python
ENCODING_NAME = "o200k_base"
```

**Customize sub-chunk separator priority.** Default is `["\n\n", "\n", ". ", " ", ""]`. To prefer sentence breaks over line breaks for prose:

```python
separators=["\n\n", ". ", "\n", "? ", "! ", " ", ""]
```

**Force-keep oversized tables intact (no row-splitting).** Replace the `_split_table_at_rows` branch in `_section_to_chunks` with a single emitted chunk containing the full enrichment block. This violates `chunk_size` for that one chunk but preserves table atomicity end-to-end.

**Override the table enrichment prompt.** Edit `TABLE_ENRICHMENT_PROMPT` to drop sections you don't need (e.g. skip `ROW_INTERPRETATION` for purely categorical reference tables) — but keep the four labels intact since `_parse_enrichment` keys off them.

**Change the JSONL output location.** Edit the `out_path` line in `__main__`:

```python
out_path = r"C:\path\to\chunks.jsonl"
```

To skip JSONL persistence entirely, delete the `with open(out_path, "w", ...)` block.

**Required dependencies** (install in your venv):

```powershell
pip install langchain langchain-core langchain-openai langchain-text-splitters
pip install python-dotenv tiktoken
```

**`.env` setup** — file at project root:

```
OPENAI_API_KEY=sk-...your-key-here...
```

Ensure `.env` is in `.gitignore` before committing.
