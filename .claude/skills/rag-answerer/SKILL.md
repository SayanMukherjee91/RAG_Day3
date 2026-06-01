---
name: rag-answerer
description: Generate a final-step RAG answer script (rag_answer.py) that calls the parent-document retriever, formats the retrieved parent chunks as context with source + section headers, and sends them to GPT-4o (temperature=0) along with the user's query to produce a grounded natural-language answer with inline citations. Image chunks arrive as [[IMAGE id=...]] blocks (Description / Context / Purpose / Data table / OCR / Key Insights); the system prompt teaches the model to read them as figure descriptions, prefer the Data table for exact numbers, and cite them as (source.pdf, figure <image_id>). Refuses cleanly when retrieval returns nothing or insufficient context. Invoke when the user wants to wire the retrieve+answer end-to-end on top of the parent-child RAG pipeline.
---

# 1. Skill Name

**rag-answerer** — scaffolds `rag_answer.py`, the final stage of the parent-child RAG pipeline. It composes `retriever.py` (top-K parent chunks via MMR) with an LLM call (default `gpt-4o`, `temperature=0`) and returns a grounded answer with inline `(source.pdf, section)` citations.

It is **multimodal-aware**: when a retrieved parent is an image chunk, its body is an `[[IMAGE id=...]] ... [[/IMAGE]]` block carrying the figure's Description / Context / Purpose / Data table / OCR Text / Key Insights. The system prompt explains this format, tells the model to prefer the **Data table** for exact figures, and to cite images as `(source.pdf, figure <image_id>)`. No image-specific code is needed — the block is plain text in `page_content`.

# 2. When to Use Skill

Use this skill when the user asks for any of the following:

- "Wire the retriever to an LLM"
- "Send the retrieved chunks to GPT-4"
- "Build the final answer step of my RAG"
- "Produce a grounded answer to a query"
- "Add a GPT-4 / Claude answer generator on top of my retriever"
- "I want a one-command RAG pipeline that returns the final answer"

The user typically provides nothing — defaults are baked in (`gpt-4o`, `k=3`, the existing `retriever.retrieve`). Model, K, and prompts are exposed as module-level constants for easy override.

# 3. Key Features

- **One-call query → answer:** `answer(query)` runs the full retrieve + generate flow and returns `{"answer", "parents", "child_hits"}` so callers can introspect both the LLM output and the retrieval that produced it
- **Composes `parent-retriever`:** imports `retrieve` from `retriever.py`, so any change to MMR knobs, embedding model, or parent store flows through automatically
- **Default model `gpt-4o`** at `temperature=0` for deterministic, grounded answers. One constant flip switches to `gpt-4o-mini` (cheap), `gpt-4.1` (newer), or a Claude / Voyage / local model via a `ChatOpenAI`/`ChatAnthropic` swap
- **Context formatting preserves provenance:** each parent is wrapped with a `[source: file | section: h1 > h2 > h3]` header before its body, on top of the chunker's existing `[Context]` preamble. The LLM gets a dual-layer signal (retrieval-level + chunk-level) for accurate citations
- **System prompt enforces grounding:** instructs the model to answer ONLY from the supplied context, cite source + section inline as `(source.pdf, section)`, and decline cleanly when the context is insufficient instead of hallucinating
- **Image-block literacy:** the system prompt describes the `[[IMAGE id=...]]` block layout so the model treats it as a faithful figure description, pulls exact numbers from the block's `Data:` table rather than guessing from prose, and cites figures as `(source.pdf, figure <image_id>)`
- **Graceful empty-retrieval handling:** if `retrieve(query)` returns no parents (empty Chroma collection, stale JSONL, no matches), returns a fixed *"No relevant context found"* string without an LLM call
- **CLI + library both work:** `python rag_answer.py "query"` for one-shot; `python rag_answer.py` (no args) prompts on stdin; `from rag_answer import answer` for programmatic use
- **Pretty-printed output:** shows the K retrieved parents with `source :: section` before the final answer block, so failures in either the retrieval or the generation stage are obvious from a single run
- **Returns `child_hits` alongside parents** so callers can debug which fine-grained child matches actually drove retrieval
- **Fail-fast on missing API key:** raises `RuntimeError` if `OPENAI_API_KEY` is missing

# 4. How It Works

When invoked, this skill:

1. Verifies `langchain-openai` and `python-dotenv` are installed (already required by `chunk-embedder` and `parent-retriever`).
2. Writes `rag_answer.py` at the project root.
3. Reminds the user that the dependencies upstream (`parent_chunks.jsonl` + populated Chroma `testingsamples` collection) must exist — the script imports `retriever.retrieve` which validates both.

**Per-call flow:**

```
query  (string)
   │
   ▼
retriever.retrieve(query, k=3)
   │         (MMR over children -> dedup by parent_id -> top-K unique parents)
   ▼
parents  +  child_hits
   │
   ├── parents empty? -> return {"answer": "No relevant context found...", ...}
   │
   ▼
for each parent:
   format as:  [source: <file> | section: <h1 > h2 > h3>]
              <parent.page_content>     # already includes [Context] preamble
   join with  '\n\n---\n\n'
   │
   ▼
system_prompt: "Answer using ONLY the context. Cite (source, section).
                If unknown, say so."
user_prompt:   "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
   │
   ▼
ChatOpenAI(model="gpt-4o", temperature=0).invoke([system, user])
   │
   ▼
return {"answer": response.content.strip(),
        "parents": parents,
        "child_hits": child_hits}
```

**Generated file template:**

```python
"""End-to-end RAG answer generator.

Pipeline:
    query -> retriever.retrieve(query, k=3) -> top-3 parent chunks
          -> ChatOpenAI(model="gpt-4o", temperature=0) -> final answer
"""

import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from retriever import retrieve

load_dotenv()

ANSWER_MODEL = "gpt-4o"
TOP_K = 3

SYSTEM_PROMPT = """You are a careful retrieval-augmented assistant.

Answer the user's question using ONLY the provided context. The context
contains one or more parent chunks. Each chunk begins with a [Context]
preamble summarising the source document and the chunk's role within
it, followed by a header line giving the source filename and section
header trail, followed by the chunk body.

Some chunks describe an image (figure, chart, diagram, screenshot). Their
body is an image block delimited by [[IMAGE id=...]] ... [[/IMAGE]] that
contains the image's Description, Context, Purpose, a Data table of the
image's underlying values, OCR Text, and Key Insights. Treat this block
as a faithful description of a figure in the source document; for exact
numbers prefer the values in its Data table.

Rules:
- Ground every factual claim in the provided chunks.
- If the chunks do not contain enough information to answer, say so
  clearly rather than guessing.
- Cite the source filename and section for the facts you use. Cite
  inline as (source.pdf, section). When the fact comes from an image
  block, cite it as (source.pdf, figure <image_id>).
- Be concise. Prefer plain prose. Use a short bulleted list only when
  the answer is naturally enumerative.
"""

USER_PROMPT = """Context:
{context}

Question: {query}

Answer:"""


def _format_section(metadata):
    return " > ".join(
        str(metadata[h]) for h in ("h1", "h2", "h3", "h4", "h5", "h6")
        if metadata.get(h)
    )


def _format_parent_for_context(parent):
    src = parent.metadata.get("source", "?")
    if isinstance(src, str):
        src = src.split("\\")[-1].split("/")[-1]
    section = _format_section(parent.metadata)
    header = f"[source: {src}"
    if section:
        header += f" | section: {section}"
    header += "]"
    return f"{header}\n{parent.page_content}"


def answer(query, k=TOP_K, model=ANSWER_MODEL):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing or unset in .env -- required for the answer LLM."
        )

    parents, child_hits = retrieve(query, k=k)
    if not parents:
        return {
            "answer": "No relevant context found in the knowledge base.",
            "parents": [],
            "child_hits": child_hits,
        }

    context = "\n\n---\n\n".join(_format_parent_for_context(p) for p in parents)
    user_message = USER_PROMPT.format(context=context, query=query)

    llm = ChatOpenAI(model=model, temperature=0)
    response = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ])

    return {
        "answer": response.content.strip(),
        "parents": parents,
        "child_hits": child_hits,
    }


def _print_result(query, result):
    print(f"\nQuery: {query}\n")
    print(f"Retrieved parents ({len(result['parents'])}):")
    for i, p in enumerate(result["parents"], 1):
        src = p.metadata.get("source", "?")
        if isinstance(src, str):
            src = src.split("\\")[-1].split("/")[-1]
        section = _format_section(p.metadata)
        line = f"  {i}. {src}"
        if section:
            line += f"  ::  {section}"
        print(line)
    print()
    print("=" * 60)
    print(f"Answer  (model: {ANSWER_MODEL})")
    print("=" * 60)
    print(result["answer"])
    print()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:]).strip()
    else:
        query = input("Query: ").strip()
    if not query:
        print("No query provided.")
        sys.exit(1)

    result = answer(query)
    _print_result(query, result)
```

**Run with:**
```powershell
python rag_answer.py "what did Tesla study"
python rag_answer.py                          # prompts on stdin
```

**Or import programmatically:**
```python
from rag_answer import answer

result = answer("alternating current vs direct current", k=3)
print(result["answer"])
for p in result["parents"]:
    print("  cited:", p.metadata.get("source"), p.metadata.get("h2"))
```

# 5. Edge Cases

| Case | Behavior |
|------|----------|
| `OPENAI_API_KEY` missing or placeholder | `RuntimeError` before any retrieval or LLM call |
| Empty Chroma collection / stale JSONL / no matches | `retrieve` returns `[]`; the script short-circuits with *"No relevant context found in the knowledge base."* and skips the LLM call (no cost) |
| Fewer than K parents found | The LLM is given whatever was retrieved (1 or 2 parents); the system prompt's *"say so clearly"* rule covers the gap |
| Query is empty | `__main__` exits with *"No query provided."*; programmatic callers can pass empty strings but should validate |
| Retrieved parents contain table enrichment blocks | Treated as opaque text; the LLM is good at reading the `[Table N]\nSummary:\n...\nOriginal Table:\n` structure thanks to the chunker's enrichment format |
| Retrieved parent is an image chunk | Its body is an `[[IMAGE id=...]]` block; the system prompt teaches the model to read it as a figure description and answer from its Description / Data table / OCR / Key Insights |
| Question asks for an exact figure shown only in a chart | Answered from the image block's `Data:` table when present (e.g. "March 2024 → $68,000"); the prompt explicitly tells the model to prefer the Data table over prose for numbers |
| Image chunk cited in the answer | Rendered as `(source.pdf, figure <image_id>)`; the `image_id` is visible inside the block (`Image ID: img_...`) so the model can quote it |
| Image was enriched without a usable `Data:` table | The model falls back to Description/OCR/Key Insights; precise per-category numbers may be unavailable — re-enrich the image with a structured Data table at chunk time |
| Retrieved parents reference different sources | The LLM cites each source separately; multi-source synthesis works out of the box |
| Retrieved parents have no headers (e.g. cover sheet / Quick Facts) | The wrapper falls back to `[source: file]` (no section); the LLM still cites by filename |
| `gpt-4o` rate-limit or network error | `llm.invoke` raises; wrap `answer()` in try/except in production paths |
| Total context > model context window | Unlikely with K=3 parents at ≤1200 tok each (~3600 tok of context) plus the system prompt — well within `gpt-4o`'s 128k window. For larger K, see *Advanced Configuration* |
| User asks for something not in the corpus | Per the system prompt, model returns *"the context does not contain enough information"* (or similar) instead of hallucinating |
| Source path contains backslashes (Windows) | `_format_parent_for_context` strips both `\` and `/` so only the filename is shown to the LLM, keeping citations clean |
| Programmatic caller passes `k=0` | `retrieve(query, k=0)` returns `[]`; same path as the empty-retrieval branch |

# 6. Advanced Configuration

**Swap the answer model.** Edit `ANSWER_MODEL`:

```python
ANSWER_MODEL = "gpt-4o-mini"        # cheaper, faster
ANSWER_MODEL = "gpt-4.1"             # newer family
ANSWER_MODEL = "gpt-4-turbo"         # legacy
```

**Use Claude (Anthropic) for the answer.** Replace `ChatOpenAI`:

```python
# pip install langchain-anthropic
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-opus-4-7", temperature=0)
```

The message dict format (`{"role": "system" | "user" | "assistant", "content": ...}`) is the same. Anthropic's prompt caching can be wired by putting the system prompt in a cache-control block — useful if the same SYSTEM_PROMPT is reused across many queries.

**Increase K (more parents → richer context).**

```python
result = answer(query, k=5)
```

With K=5 and parents averaging 1000 tok, the context is ~5000 tok — still cheap on `gpt-4o`. For K above ~10 consider summarising or re-ranking parents first.

**Re-rank parents before generation.** Plug a cross-encoder between retrieval and generation:

```python
from sentence_transformers import CrossEncoder
ce = CrossEncoder("BAAI/bge-reranker-v2-m3")

def answer(query, k=TOP_K, fetch_k=10):
    parents, child_hits = retrieve(query, k=fetch_k)
    if parents:
        scores = ce.predict([(query, p.page_content) for p in parents])
        parents = [p for _, p in sorted(zip(scores, parents), key=lambda t: -t[0])][:k]
    # ... rest unchanged
```

This produces sharper top-K when MMR pulled in semantically-related-but-off-topic parents.

**Stream the answer instead of waiting for the full response.** `ChatOpenAI` supports `.stream()`:

```python
for chunk in llm.stream([
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": user_message},
]):
    print(chunk.content, end="", flush=True)
```

Wrap the streaming output for the CLI and gate it behind a `--stream` flag.

**Switch the citation style.** Edit `SYSTEM_PROMPT`:

```python
SYSTEM_PROMPT = """... Cite sources as [^source.pdf]. Number each
unique source and list them at the end as footnotes."""
```

Or require structured output (JSON with `answer` + `citations` fields):

```python
SYSTEM_PROMPT = """... Return ONLY valid JSON of the form:
{"answer": "...", "citations": [{"source": "file.pdf", "section": "h2"}]}"""
```

Then parse the response with `json.loads(response.content)`.

**Tune image / figure handling.** The image-block instructions live in `SYSTEM_PROMPT`. To make the model surface figures more explicitly, add a rule such as:

```python
SYSTEM_PROMPT = """... When an image block answers the question, begin with
'According to the figure ...' and quote the relevant Data-table values
verbatim before interpreting them. ..."""
```

To **down-weight** images (text-first answering), instruct the model to use image blocks only when no text chunk covers the fact — or filter them out at retrieval time via `{"is_image": {"$ne": True}}` (see the parent-retriever skill).

**Add a follow-up / multi-turn mode.** Keep a running message list:

```python
history = [{"role": "system", "content": SYSTEM_PROMPT}]
while True:
    q = input("> ").strip()
    if not q: break
    parents, _ = retrieve(q, k=TOP_K)
    ctx = "\n\n---\n\n".join(_format_parent_for_context(p) for p in parents)
    history.append({"role": "user", "content": USER_PROMPT.format(context=ctx, query=q)})
    resp = llm.invoke(history)
    history.append({"role": "assistant", "content": resp.content})
    print(resp.content)
```

Note: re-running retrieval per turn keeps the context fresh per question. For deep follow-ups on a single topic, you can cache the parents across turns instead.

**Log the full prompt + response to disk for evaluation.** Helpful for prompt-engineering iterations:

```python
import json, datetime
log = {
    "ts": datetime.datetime.now().isoformat(),
    "query": query,
    "k": k,
    "model": model,
    "parents": [{"parent_id": p.metadata.get("parent_id"),
                  "source": p.metadata.get("source"),
                  "section": _format_section(p.metadata)} for p in parents],
    "answer": result["answer"],
}
with open(ROOT / "rag_runs.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(log, ensure_ascii=False) + "\n")
```

**Use a different retriever (BM25, hybrid, multi-collection).** As long as the imported retriever returns parent `Document` objects with `page_content` and the relevant metadata fields, `answer()` is agnostic. Just swap the `from retriever import retrieve` import.

**Required dependencies** (install in your venv):

```powershell
pip install langchain langchain-core langchain-openai langchain-chroma chromadb
pip install python-dotenv
```

**`.env` setup** — file at project root:

```
OPENAI_API_KEY=sk-...your-key-here...
```

Ensure `.env` is in `.gitignore` before committing.
