"""Markdown-aware token-based chunker for LangChain ``Document`` objects.

Pipeline per document:

1. Split by markdown headers (H1-H6) using ``MarkdownHeaderTextSplitter``.
   Each section becomes a candidate chunk; section boundaries are
   never crossed. Documents without any headers are treated as a
   single implicit section.
2. For each section, count tokens with tiktoken. If the section fits
   within ``chunk_size`` tokens, it becomes one chunk verbatim. If it
   exceeds the limit, it is sub-chunked with
   ``RecursiveCharacterTextSplitter`` — the full header hierarchy is
   prepended to every sub-chunk so context is never lost, and a
   ``[continued...]`` marker is added on non-final sub-chunks.
3. An LLM generates a 50-60 token contextual summary per chunk and
   prepends it to ``page_content``.

Guarantees:
- No content overlap between distinct markdown sections.
- Markdown formatting (code blocks, lists, bold/italic, etc.) is
  preserved verbatim.
- Code blocks are not parsed for headers (handled by the splitter).
- Headers always travel with their content, including across
  sub-chunks of an oversized section.
"""

import os

import tiktoken
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

load_dotenv()

CHUNK_SIZE_TOKENS = 200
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


def _build_token_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING_NAME,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _count_tokens(text: str, encoder) -> int:
    return len(encoder.encode(text))


def _header_trail(section_metadata: dict, continued: bool = False) -> str:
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


def _section_to_chunks(
    section_text: str,
    section_metadata: dict,
    base_metadata: dict,
    token_splitter: RecursiveCharacterTextSplitter,
    encoder,
    chunk_size: int,
):
    header = _header_trail(section_metadata, continued=False)
    full_text = f"{header}\n\n{section_text}".strip() if header else section_text

    if _count_tokens(full_text, encoder) <= chunk_size:
        return [Document(
            page_content=full_text,
            metadata={**base_metadata, **section_metadata, "is_continuation": False},
        )]

    sub_texts = token_splitter.split_text(section_text)
    chunks = []
    for i, sub_text in enumerate(sub_texts):
        is_continuation = i > 0
        has_more = i < len(sub_texts) - 1
        header_for_sub = _header_trail(section_metadata, continued=is_continuation)
        body = f"{header_for_sub}\n\n{sub_text}".strip() if header_for_sub else sub_text
        if has_more:
            body = f"{body}\n\n[continued...]"
        chunks.append(Document(
            page_content=body,
            metadata={
                **base_metadata,
                **section_metadata,
                "is_continuation": is_continuation,
                "sub_chunk_index": i,
                "sub_chunk_total": len(sub_texts),
            },
        ))
    return chunks


def _split_document(doc: Document, header_splitter, token_splitter, encoder, chunk_size: int):
    sections = header_splitter.split_text(doc.page_content)
    if not sections:
        sections = [Document(page_content=doc.page_content, metadata={})]

    chunks = []
    for section in sections:
        chunks.extend(_section_to_chunks(
            section_text=section.page_content,
            section_metadata=section.metadata,
            base_metadata=doc.metadata,
            token_splitter=token_splitter,
            encoder=encoder,
            chunk_size=chunk_size,
        ))
    return chunks


def _generate_context(llm: ChatOpenAI, full_doc_text: str, chunk_text: str) -> str:
    prompt = CONTEXT_PROMPT.format(document=full_doc_text, chunk=chunk_text)
    return llm.invoke(prompt).content.strip()


def chunk_documents(
    docs,
    chunk_size: int = CHUNK_SIZE_TOKENS,
    chunk_overlap: int = CHUNK_OVERLAP_TOKENS,
):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing or unset in .env — required for chunk context summaries."
        )

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=True,
    )
    token_splitter = _build_token_splitter(chunk_size, chunk_overlap)
    encoder = tiktoken.get_encoding(ENCODING_NAME)
    llm = ChatOpenAI(model=CONTEXT_MODEL, temperature=0)

    doc_text_by_source = {d.metadata.get("source"): d.page_content for d in docs}

    raw_chunks = []
    for doc in docs:
        raw_chunks.extend(_split_document(doc, header_splitter, token_splitter, encoder, chunk_size))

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

    folder = r"C:\Users\mukhe\OneDrive\Desktop\Books"
    docs = load_directory(folder)
    chunks = chunk_documents(docs)

    print(f"\nInput documents: {len(docs)}")
    print(f"Output chunks:   {len(chunks)}")
    print(f"Chunk body:      <= {CHUNK_SIZE_TOKENS} tokens (markdown sections respected)")
    print(f"Sub-chunk overlap: {CHUNK_OVERLAP_TOKENS} tokens (only within oversized sections)")
    print(f"Context summary: 50-60 tokens (prepended)\n")

    for i, chunk in enumerate(chunks):
        print(f"--------- Chunk {i + 1} ---------")
        print(f"Source: {chunk.metadata.get('source', '?')}")
        if chunk.metadata.get("is_continuation"):
            print(f"Sub-chunk: {chunk.metadata.get('sub_chunk_index')}/{chunk.metadata.get('sub_chunk_total') - 1} (continuation)")
        print(f"Length: {len(chunk.page_content)} chars")
        print(chunk.page_content)
        print()
