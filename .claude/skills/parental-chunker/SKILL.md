---
name: parental-chunker
description: Generate a parent-child chunking script (parentalchunking.py) for retrieval-augmented generation. Children (~500 tokens) are produced by the full markdown + table + image aware pipeline (per-table LLM enrichment, row-level splitting of oversized tables, header trail preservation, and atomic image blocks) and become the embedding targets. Parents (<=1200 tokens) are formed by greedily aggregating consecutive same-section children and live in an InMemoryStore keyed by UUID; each parent's metadata stores its own chunk_id plus the chunk_ids of its mapped children, and every child carries its parent_id back-pointer. Vision-enriched image blocks (from the image-aware loader) are treated as atomic units: each becomes its own child chunk and its own single-child parent, never merged with surrounding prose. Each child gets a 50-70 token parent-aware [Context] preamble (image children get an image-aware preamble: doc summary + what the image conveys + its relation to the doc); each parent gets a 50-70 token doc-aware [Context] preamble built from a three-step process (doc summary, parent chunk summary, synthesis). Invoke when the user wants to scaffold a parent-document retriever pipeline with structure-aware, table-aware, image-aware chunking and bidirectional parent <-> child metadata mapping.
---

# 1. Skill Name

**parental-chunker** — scaffolds `parentalchunking.py`, a parent-child chunking pipeline on top of the existing markdown + table + image aware chunker. Children (~500 tokens) are the embedding targets; parents (<=1200 tokens) are aggregations that stay in an in-memory key-value store for retrieval-time lookup. Children point back to their parent via `parent_id`; parents list their children via `child_chunk_ids` — the mapping is bidirectional and lives in metadata.

Vision-enriched **image blocks** produced upstream by the image-aware loader (delimited by `[[IMAGE id=...]] ... [[/IMAGE]]`) are first-class **atomic units**: a section is segmented at image boundaries, each image block becomes exactly one child chunk (never split, never co-mingled with prose), and each image leaf forms its own single-child parent. Image chunks get a dedicated image-aware `[Context]` preamble.

# 2. When to Use Skill

Use this skill when the user asks for any of the following:

- "Create a parent-child chunker"
- "Build a parent-document retriever pipeline"
- "Add hierarchical chunking with small chunks for embedding and big chunks for context"
- "Embed small chunks but retrieve their parents"
- "I want children pointing back to bigger parent chunks"
- "Scaffold a chunker that stores parents in an in-memory store and children in a vector DB"
- "Same markdown / table awareness as the regular chunker, but with parent-child mapping"
- "Treat each image / figure as its own chunk" / "make image descriptions atomic chunks"
- "Parent-child chunking for multimodal documents (text + images)"

The user must provide **one input**: an absolute folder path on the local filesystem (the path read by the `directory-loader` skill). Parent size, child size, overlaps, and model names use sensible defaults but can be overridden.

# 3. Key Features

- **Children built first, fully aware:** the full `chunk_documents` pipeline runs at the **child** budget (default 500 tokens). Children inherit everything from the underlying chunker — markdown section splitting, PDF numbered-heading normalization, code-block masking, per-table LLM enrichment (`TABLE_NUMBER` / `TABLE_SUMMARY` / `SCHEMA_DESCRIPTION` / `ROW_INTERPRETATION`), placeholder-aware length functions, row-level splitting of oversized tables with repeated header + separator rows on every continuation
- **Images are atomic chunks:** image blocks emitted by the loader (`[[IMAGE id=...]] ... [[/IMAGE]]`, carrying Description / Context / Purpose / Data table / OCR Text / Key Insights) are detected via `IMAGE_BLOCK_RE` and masked before the markdown header split (so vision prose containing `#` can't break a section). Each section is then segmented at image boundaries: prose segments go through the normal table-aware path (`_prose_section_to_chunks`); each image block is emitted whole as a single child via `_make_image_doc` — never sub-split, even if it exceeds the child budget
- **Image leaves become their own parent:** `_group_leaves_into_parents` flushes the current group and emits each image leaf as its own singleton group, so an image is never merged with surrounding prose at the parent level either. The single-image parent inherits the image's metadata
- **Parents by aggregation, not re-splitting:** consecutive same-section children are greedily packed into parents up to the parent budget (default 1200 tokens). Section boundaries (h1–h6) are never crossed; a single child that already exceeds the parent budget becomes its own parent
- **Header dedup on parent body:** the first child's header trail is kept once; matching trails on subsequent siblings (including `(continued)` variants) are stripped before concatenation
- **3-step contextual summary for parents:** `_summarize_document` (40–60 tok, **cached** per source) → `_summarize_chunk` of the parent's merged body (25–40 tok) → `_synthesize_context` (50–70 tok preamble covering doc context, parent context, and parent's role in the doc). Prepended as `[Context] …`
- **Parent-aware contextual summary for children:** each child reuses its `chunk_summary` from the underlying chunker (no extra call) → `_synthesize_child_context` produces a 50–70 token preamble covering (a) parent context, (b) child content, (c) child's relation to the parent. Prepended as `[Context] …`
- **Image-aware contextual summary:** image chunks bypass the generic summary path and use `_synthesize_image_context` (driven by the vision fields already on the metadata — no extra summary call) to produce a 50–70 token preamble covering (a) the overall document, (b) what the image shows/conveys, (c) how the image relates to the document. Applied to both the image **child** and its single-image **parent**, prepended as `[Context] …`
- **Bidirectional ID mapping in metadata:**
  - **Parent** metadata: `parent_id` (uuid4), `chunk_id` (= parent_id, alias for uniform retrieval), `child_chunk_ids` (ordered list of child uuids), `child_count`
  - **Child** metadata: `chunk_id` (uuid4), `parent_id` (back-pointer), `parent_context_summary`, `child_index`, `child_total`
- **InMemoryStore for parents:** `langchain_core.stores.InMemoryStore` keyed by `parent_id` — the canonical docstore for the parent-document-retriever pattern
- **Children as embedding targets:** returned as a flat `list[Document]`, intended to be embedded and written to a vector DB
- **Table-aware partial children inherit table metadata** (`contains_table`, `table_number`, `table_is_partial`, `table_part`, `table_summary`, `table_schema`)
- **Image children carry full image metadata** (`is_image`, `contains_image`, `image_id`, `image_description`, `image_context`, `image_purpose`, `image_data`, `image_ocr_text`, `image_key_insights`) so retrieval/UI can flag and filter them; a single-image parent inherits the same image fields
- **Parents inherit table flags only when every constituent child is a table chunk;** parents with mixed prose + table partials are not flagged
- **Separate models for separate jobs:**
  - `TABLE_MODEL = "gpt-4o"` — per-table enrichment (inside `chunk_documents`)
  - `CONTEXT_MODEL = "gpt-4.1"` — every doc/chunk/synthesis call, parent and child
- **Configurable budgets:**
  - `CHUNK_SIZE_TOKENS = 1200` / `CHUNK_OVERLAP_TOKENS = 30` (parents)
  - `CHILD_CHUNK_SIZE_TOKENS = 500` / `CHILD_CHUNK_OVERLAP_TOKENS = 20` (children)
- **JSONL dual-output:** `__main__` writes `parent_chunks.jsonl` (each row exposes top-level `parent_id` + `child_chunk_ids`) and `child_chunks.jsonl` (each row exposes top-level `chunk_id` + `parent_id` + `child_index`) for downstream indexing without touching metadata internals
- **Fail-fast on missing API key:** raises a clear error if `OPENAI_API_KEY` is missing from `.env`

# 4. How It Works

When invoked, this skill:

1. Reads the folder path provided by the user.
2. Verifies `python-dotenv`, `langchain-openai`, `langchain-text-splitters`, `langchain-core`, and `tiktoken` are installed.
3. Writes `parentalchunking.py` at the project root with the structure below.
4. Hardcodes the user's path into the `__main__` block so the script is runnable with `python parentalchunking.py`.
5. Reminds the user to populate `OPENAI_API_KEY` in `.env`.

**Full pipeline:**

```
docs (from directory-loader)
   │
   ▼
chunk_documents(docs, chunk_size=500, chunk_overlap=20)
   │   ├─ mask image blocks  ──► header split  ──► restore in each section
   │   ├─ MarkdownHeaderTextSplitter + numbered-heading normalization
   │   ├─ segment each section at image boundaries (IMAGE_BLOCK_RE):
   │   │     prose segment -> _prose_section_to_chunks (table-aware)
   │   │     image block   -> _make_image_doc (ONE atomic child)
   │   ├─ table detection (code-block-masked) on prose segments
   │   ├─ per-table LLM enrichment (TABLE_MODEL = gpt-4o)
   │   ├─ placeholder-aware recursive splitter; row-split oversized tables
   │   └─ [Context] preamble per leaf (image leaves -> image-aware preamble)
   │
   ▼
leaves   (each leaf carries source, h1..h6, doc_summary, chunk_summary,
          contains_table/table_number ... OR is_image/image_* ...)
   │
   ▼
_group_leaves_into_parents
   │   ├─ image leaf  -> its OWN singleton group (atomic; flushes current)
   │   ├─ same source + same (h1..h6) section trail
   │   └─ cumulative stripped-body tokens <= 1200
   │
   ▼
groups[List[leaf]]
   │
   ▼
for each group:
   │   ├─ assign chunk_id = uuid4() per leaf            -> child_chunk_ids[]
   │   ├─ regenerate child [Context]:
   │   │     _synthesize_child_context(parent_context, leaf.chunk_summary)
   │   ├─ _merge_leaf_bodies(group)                     -> parent body
   │   ├─ parent doc_summary (cached from leaf metadata, 0 new LLM calls)
   │   ├─ _summarize_chunk(parent body)                 -> parent chunk_summary
   │   ├─ _synthesize_context(doc_summary, chunk_summary) -> parent [Context]
   │   ├─ parent_id = uuid4()
   │   ├─ stamp metadata: parent_id, chunk_id (= parent_id), child_chunk_ids,
   │   │                  child_count, doc_summary, chunk_summary, context_summary,
   │   │                  contains_table (if all leaves are tables), table_numbers
   │   └─ children get: chunk_id, parent_id, parent_context_summary,
   │                    child_index, child_total, chunk_summary, context_summary
   │
   ▼
parent_store.mset([(parent_id, parent_doc) for parent in parents])
   │
   ▼
return (parent_store, parents, children)
```

**Generated file template** (key parts — full file is ~1000 lines and reuses the entire `fixedtoken_chunker.py` core; the new layer is shown):

```python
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

# Image-block detection + parsing helpers from the Vision-enrichment stage.
from vision_enrichment import IMAGE_BLOCK_RE, parse_image_block

load_dotenv()

CHUNK_SIZE_TOKENS         = 1200
CHUNK_OVERLAP_TOKENS      = 30
CHILD_CHUNK_SIZE_TOKENS   = 500
CHILD_CHUNK_OVERLAP_TOKENS = 20
ENCODING_NAME             = "cl100k_base"
TABLE_MODEL               = "gpt-4o"     # per-table enrichment
CONTEXT_MODEL             = "gpt-4.1"    # advanced model for context summaries

# ---- prompts (one per role) ----
DOC_SUMMARY_PROMPT          = """... 40-60 tokens, document subject/scope/theme ..."""
CHUNK_SUMMARY_PROMPT        = """... 25-40 tokens, key content of this chunk ..."""
CONTEXT_SYNTHESIS_PROMPT    = """... 50-70 tokens for PARENT: doc ctx + chunk ctx +
                                    chunk's role in doc ..."""
CHILD_CONTEXT_SYNTHESIS_PROMPT = """... 50-70 tokens for CHILD: parent ctx + child
                                       content + child's relation to parent ..."""
IMAGE_CONTEXT_SYNTHESIS_PROMPT = """... 50-70 tokens for an IMAGE: doc ctx + what the
                                       image shows + image's relation to the doc ..."""
TABLE_ENRICHMENT_PROMPT     = """... TABLE_NUMBER / TABLE_SUMMARY / SCHEMA / ROWS ..."""

# ---- core chunker (inherited from fixedtoken-chunker) ----
def _normalize_numbered_headings(text): ...
def _mask_code_blocks(text):           ...
def _detect_tables(text):              ...
def _enrich_table(llm, ...):           ...
def _split_table_at_rows(...):         ...
def _prose_section_to_chunks(...):     ...   # the former _section_to_chunks body

# ---- image atomic layer ----
def _mask_image_blocks(text):
    """Replace each [[IMAGE id=...]]...[[/IMAGE]] block with a single-line
    __IMGBLOCK_k__ placeholder so the header splitter can't break it."""

def _restore_image_blocks(text, blocks): ...

def _make_image_doc(image_block, section_metadata, base_metadata, header_trail,
                    is_section_continuation):
    """One atomic Document for an image block; parses the block via
    parse_image_block and stamps is_image / image_* metadata."""

def _section_to_chunks(section_text, section_metadata, base_metadata, ...):
    """Segment the section at IMAGE_BLOCK_RE boundaries: prose -> table-aware
    _prose_section_to_chunks; each image block -> one _make_image_doc."""
    if not IMAGE_BLOCK_RE.search(section_text):
        return _prose_section_to_chunks(section_text, ...)
    # else: walk matches, emit prose chunks + atomic image chunks in order

def chunk_documents(docs, chunk_size, chunk_overlap):
    # mask image blocks -> header split -> restore; image leaves get the
    # image-aware [Context] preamble, all others the generic 3-step one.
    ...

# ---- parent-child layer ----
def _strip_context_preamble(text):
    """Remove a leading '[Context] ...\\n\\n' block."""

def _split_body_into_header_and_content(body):
    """Returns (header_trail, content)."""

def _merge_leaf_bodies(leaves):
    """Concatenate stripped bodies; keep first header trail, strip duplicates."""

def _section_key(metadata):
    return tuple(metadata.get(h) for h in ("h1", "h2", "h3", "h4", "h5", "h6"))

def _group_leaves_into_parents(leaves, encoder, parent_size):
    """Greedy grouping: same (source, section) + cumulative tokens <= parent_size.
    An image leaf (metadata['is_image']) always flushes the current group and
    forms its own singleton group — never merged with prose."""

def _synthesize_child_context(llm, parent_context, child_summary): ...

def _synthesize_image_context(llm, doc_summary, image_metadata):
    """50-70 token preamble for an image: doc summary + what the image conveys
    + its relation to the doc, built from the image_* metadata (no extra
    summary call)."""


def build_parent_and_child_chunks(
    docs,
    parent_chunk_size=CHUNK_SIZE_TOKENS,
    parent_chunk_overlap=CHUNK_OVERLAP_TOKENS,
    child_chunk_size=CHILD_CHUNK_SIZE_TOKENS,
    child_chunk_overlap=CHILD_CHUNK_OVERLAP_TOKENS,
):
    leaves = chunk_documents(docs, chunk_size=child_chunk_size,
                              chunk_overlap=child_chunk_overlap)

    encoder = tiktoken.get_encoding(ENCODING_NAME)
    context_llm = ChatOpenAI(model=CONTEXT_MODEL, temperature=0)

    # Pull doc_summaries from the leaves' metadata (no extra LLM calls).
    doc_summary_by_source = {}
    for leaf in leaves:
        src = leaf.metadata.get("source")
        ds  = leaf.metadata.get("doc_summary")
        if src and ds and src not in doc_summary_by_source:
            doc_summary_by_source[src] = ds

    groups = _group_leaves_into_parents(leaves, encoder, parent_chunk_size)
    inherited_section_keys = ("source", "h1", "h2", "h3", "h4", "h5", "h6")

    parent_store = InMemoryStore()
    parents, children = [], []

    for group in groups:
        first = group[0]
        source = first.metadata.get("source")

        merged_body = _merge_leaf_bodies(group)
        doc_summary = doc_summary_by_source.get(source, "")
        is_image_parent = len(group) == 1 and first.metadata.get("is_image")
        if is_image_parent:
            parent_chunk_summary = first.metadata.get("image_description", "")
            parent_context = _synthesize_image_context(context_llm, doc_summary, first.metadata)
        else:
            parent_chunk_summary = _summarize_chunk(context_llm, merged_body)
            parent_context = _synthesize_context(context_llm, doc_summary, parent_chunk_summary)
        parent_content = f"[Context] {parent_context}\n\n{merged_body}"

        parent_id = str(uuid.uuid4())

        # Children first so chunk_ids land on the parent.
        group_children, child_chunk_ids = [], []
        for i, leaf in enumerate(group):
            chunk_id = str(uuid.uuid4())
            child_chunk_ids.append(chunk_id)
            leaf_body = _strip_context_preamble(leaf.page_content)
            if leaf.metadata.get("is_image"):
                child_chunk_summary = leaf.metadata.get("image_description", "")
                child_context = _synthesize_image_context(context_llm, doc_summary, leaf.metadata)
            else:
                child_chunk_summary = leaf.metadata.get("chunk_summary") \
                    or _summarize_chunk(context_llm, leaf_body)
                child_context = _synthesize_child_context(
                    context_llm, parent_context, child_chunk_summary)
            child_content = f"[Context] {child_context}\n\n{leaf_body}"
            child_metadata = {
                **{k: v for k, v in leaf.metadata.items() if k != "doc_summary"},
                "chunk_id": chunk_id,
                "parent_id": parent_id,
                "parent_context_summary": parent_context,
                "child_index": i, "child_total": len(group),
                "chunk_summary": child_chunk_summary,
                "context_summary": child_context,
            }
            group_children.append(Document(page_content=child_content,
                                            metadata=child_metadata))

        parent_metadata = {
            **{k: first.metadata[k] for k in inherited_section_keys if k in first.metadata},
            "parent_id": parent_id, "chunk_id": parent_id,
            "child_chunk_ids": list(child_chunk_ids), "child_count": len(group),
            "doc_summary": doc_summary,
            "chunk_summary": parent_chunk_summary,
            "context_summary": parent_context,
        }
        if all(l.metadata.get("contains_table") for l in group):
            parent_metadata["contains_table"] = True
            parent_metadata["table_numbers"] = sorted({
                l.metadata["table_number"] for l in group
                if l.metadata.get("table_number") is not None
            })

        # Single-image parent inherits the image's metadata.
        if len(group) == 1 and first.metadata.get("is_image"):
            for k in ("is_image", "contains_image", "image_id", "image_description",
                      "image_context", "image_purpose", "image_ocr_text",
                      "image_key_insights"):
                if first.metadata.get(k) is not None:
                    parent_metadata[k] = first.metadata[k]

        parents.append(Document(page_content=parent_content, metadata=parent_metadata))
        children.extend(group_children)

    parent_store.mset([(p.metadata["parent_id"], p) for p in parents])
    return parent_store, parents, children


if __name__ == "__main__":
    import json
    from directory_loader import load_directory

    folder = r"<USER_PROVIDED_PATH>"
    docs = load_directory(folder, force_reload=True)  # full-corpus smoke test
    parent_store, parents, children = build_parent_and_child_chunks(docs)

    # Save to parent_chunks.jsonl  (top-level parent_id + child_chunk_ids)
    # Save to child_chunks.jsonl   (top-level chunk_id + parent_id + child_index)
    ...
```

Substitute `<USER_PROVIDED_PATH>` with the path supplied by the user. Use a Windows raw string (`r"..."`) so backslashes are not interpreted as escapes.

**Run with:**
```powershell
python parentalchunking.py
```

**Or import programmatically:**
```python
from directory_loader import load_directory
from parentalchunking import build_parent_and_child_chunks

docs = load_directory(r"C:\path\to\folder")            # incremental — only new files
# or: load_directory(..., force_reload=True)           # bulk

parent_store, parents, children = build_parent_and_child_chunks(docs)

# children -> embed and put into vector DB
# parent_store -> retain in memory; lookup by parent_id at retrieval time
for child in children:
    parent = parent_store.mget([child.metadata["parent_id"]])[0]
    # ... feed parent.page_content to the LLM as expanded context
```

# 5. Edge Cases

| Case | Behavior |
|------|----------|
| `OPENAI_API_KEY` missing | Raises `RuntimeError` early; nothing chunked |
| Document has no markdown headers and no numbered-heading lines | Single implicit section; children fill from the top; parents accumulate until 1200 tok or section boundary |
| PDF with numbered headings (`2. Career`, `1.2 Education`) | Normalized to ATX headers by the underlying chunker; sections respected by both parent and child layers |
| Section produces a single child <= 1200 tok | One parent with exactly one child; `child_count=1`, `child_chunk_ids=[<one_uuid>]` |
| Single child > 1200 tok (e.g. one row-split table partial) | That child becomes its own parent; `child_count=1`; parent body equals the child body; parent's `contains_table=True` |
| Section produces N children that all fit in 1200 tok together | One parent with N children; `child_index` runs 0..N-1 |
| Children span a section boundary | Never grouped together — section change forces a new parent |
| Markdown table within a section | Table detected at child level, enriched once on `gpt-4o`, row-split if its assembled block exceeds 500 tok; each table partial is a separate child with full `table_*` metadata; the parent inherits `contains_table=True` only if every constituent child is a table partial |
| Image block within a section | Detected via `IMAGE_BLOCK_RE`, masked before the header split, then emitted as ONE atomic child (`is_image=True`, full `image_*` metadata). The prose before/after it is chunked separately |
| Image block larger than the child budget (long OCR/data table) | Still emitted as a **single** child — image atomicity overrides the token cap; it simply becomes an oversized chunk. Its parent is that one child |
| Image at the very start or end of a section | The empty prose segment is skipped; only the image child (and any non-empty prose) is emitted |
| Several images in one section | Each becomes its own child AND its own single-child parent; prose between them is chunked independently |
| Document with no images | `IMAGE_BLOCK_RE` matches nothing; `_section_to_chunks` delegates straight to `_prose_section_to_chunks` — behaviour identical to the text/table-only pipeline |
| Vision prose inside an image block contains a `#` line | Harmless — the block is masked before the markdown header split, so it can't be mis-split into a header section |
| `image_*` fields missing/blank on a leaf | `_make_image_doc` / `_synthesize_image_context` default them to `""`; the image-aware preamble is still produced from whatever fields exist |
| PDF table flattened without `|` pipes | Underlying chunker can't detect it; treated as prose at both child and parent level; no `contains_table` flag |
| Fenced code block containing `\|` or `#` | Masked before table detection at child level; never misidentified |
| Setext-style headers (`===` / `---`) | Not recognized; use ATX (`#`) style |
| Non-ASCII text and emoji | Handled — tiktoken `cl100k_base` covers all Unicode |
| Re-running on the same folder (via `directory-loader` with caching) | Default `load_directory(folder)` returns `[]` for unchanged folders, producing 0 parents and 0 children. Pass `force_reload=True` (or call with new files only) for net-new ingestion |
| `doc_summary` missing on some leaves | Defaults to `""`; parent's `[Context]` still computable from `chunk_summary` alone, just less specific to the source |
| Parent `chunk_summary` LLM returns outside 25–40 token target | Used as-is; the model may drift slightly |
| Child summary LLM returns outside 50–70 token target | Used as-is |
| OpenAI rate limit / network error during synthesis | `llm.invoke` raises; the run aborts. Wrap in try/except if partial results are acceptable |
| `len(group) == 0` | Cannot happen — the grouper only emits non-empty groups |
| Parent body has duplicate header trails from leaves | `_merge_leaf_bodies` strips matching trails; first leaf's trail kept once |

# 6. Advanced Configuration

**Tune parent and child sizes independently.**

```python
parent_store, parents, children = build_parent_and_child_chunks(
    docs,
    parent_chunk_size=2000, parent_chunk_overlap=50,
    child_chunk_size=400,   child_chunk_overlap=20,
)
```

**Swap context/synthesis model.** Edit `CONTEXT_MODEL`:

```python
CONTEXT_MODEL = "gpt-4o"          # cheaper but lower quality
CONTEXT_MODEL = "gpt-4.1-mini"    # faster
```

**Keep table enrichment on a stronger model and context on a cheaper one** (current default). Both LLM instances are created once in `chunk_documents` (`table_llm`) and `build_parent_and_child_chunks` (`context_llm`). To split them differently per call, parameterize the builder.

**Persist parents to disk instead of (or in addition to) `InMemoryStore`.** Wrap the store in a `LocalFileStore`:

```python
from langchain.storage import LocalFileStore, create_kv_docstore
parent_store = create_kv_docstore(LocalFileStore("./parent_store"))
```

The interface (`mset` / `mget`) is identical.

**Embed children into a vector DB and wire the parent-document-retriever pattern.**

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.retrievers import MultiVectorRetriever

vectorstore = Chroma.from_documents(children, OpenAIEmbeddings())
retriever = MultiVectorRetriever(
    vectorstore=vectorstore,
    docstore=parent_store,
    id_key="parent_id",
)
parent_hits = retriever.invoke("your query here")  # returns parents
```

**Tune grouping aggressiveness.** Replace `_group_leaves_into_parents` with a stricter or looser variant — e.g. require leaves to be from the same `child_index` range, or aggregate up to `parent_chunk_size * 1.5` to absorb stragglers. The grouping function returns `List[List[leaf]]` and is the only place this policy lives.

**Force section-only parents** (one parent per section, ignoring the token cap):

```python
def _group_leaves_into_parents(leaves, encoder, parent_size):
    groups, current, current_key = [], [], None
    for leaf in leaves:
        key = (leaf.metadata.get("source"), _section_key(leaf.metadata))
        if current and key != current_key:
            groups.append(current); current = []
        current.append(leaf); current_key = key
    if current: groups.append(current)
    return groups
```

**Skip table re-enrichment to save cost.** Run `chunk_documents` at the parent budget first, then re-split each parent's body with the recursive splitter (no `_section_to_chunks`). Children inherit table content as opaque text. Trade-off: child fragments of large tables lose enrichment metadata; the parent retains the full assembled block.

**Customize child preamble length.** Edit `CHILD_CONTEXT_SYNTHESIS_PROMPT` and change `"strictly 50 to 70 tokens"` to your target. The image preamble length lives in `IMAGE_CONTEXT_SYNTHESIS_PROMPT`.

**Group images with their surrounding prose instead of isolating them.** Remove the `is_image` short-circuit at the top of `_group_leaves_into_parents` — images then pack into parents like any other leaf (subject to the token cap). Trade-off: an image stops being independently retrievable as its own parent. Keep the short-circuit (the default) when you want figure-level retrieval.

**Disable image handling.** If your corpus has no images, the image layer is inert (no behaviour change, no extra cost). To strip it entirely, drop the `vision_enrichment` import and the image branches; `_section_to_chunks` becomes a direct alias of `_prose_section_to_chunks`.

**Parallelize the context LLM calls.** The per-group loop is I/O bound on the synthesis calls. Wrap in a `ThreadPoolExecutor`:

```python
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=8) as ex:
    parent_contexts = list(ex.map(
        lambda g: _synthesize_context(
            context_llm,
            doc_summary_by_source.get(g[0].metadata.get("source"), ""),
            _summarize_chunk(context_llm, _merge_leaf_bodies(g)),
        ),
        groups,
    ))
```

**Skip the smoke-test child printout.** Remove the per-child print loop at the bottom of `__main__` for large corpora; keep only the JSONL writes and the summary line.

**Change the JSONL output location.**

```python
parent_out = r"C:\path\to\parent_chunks.jsonl"
child_out  = r"C:\path\to\child_chunks.jsonl"
```

**Required dependencies** (install in your venv):

```powershell
pip install langchain langchain-core langchain-community langchain-openai langchain-text-splitters
pip install python-dotenv tiktoken
```

For **image-aware** chunking, this script imports `IMAGE_BLOCK_RE` and `parse_image_block` from `vision_enrichment.py`, and expects the image blocks to be produced upstream by the image-aware loader. Scaffold the companion modules (`image_extractor.py`, `image_pipeline.py`, `vision_enrichment.py`) and their deps (`PyMuPDF`, `python-docx`, `Pillow`) if you want images. If those modules are absent and you don't need images, remove the `vision_enrichment` import and the image layer (see §6).

**`.env` setup** — file at project root:

```
OPENAI_API_KEY=sk-...your-key-here...
```

Ensure `.env` is in `.gitignore` before committing.
