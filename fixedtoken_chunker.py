"""Token-based chunker for LangChain ``Document`` objects with
contextual summaries.

Each input document is first split into ~200-token chunks with a
10-token overlap using ``RecursiveCharacterTextSplitter`` (tiktoken
length function). Then, for every chunk, an LLM generates a 50-60
token contextual summary that describes:
  1. what the source document is about, and
  2. what this specific chunk represents within that document.

The summary is prepended to the chunk's ``page_content`` so the final
chunk size is ~250-260 tokens (the 50-60 tokens of context sit on top
of the 200-token chunk body).
"""

import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CHUNK_SIZE_TOKENS = 200
CHUNK_OVERLAP_TOKENS = 10
ENCODING_NAME = "cl100k_base"
CONTEXT_MODEL = "gpt-4o-mini"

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


def build_splitter(
    chunk_size: int = CHUNK_SIZE_TOKENS,
    chunk_overlap: int = CHUNK_OVERLAP_TOKENS,
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING_NAME,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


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

    splitter = build_splitter(chunk_size, chunk_overlap)
    llm = ChatOpenAI(model=CONTEXT_MODEL, temperature=0)

    doc_text_by_source = {d.metadata.get("source"): d.page_content for d in docs}

    raw_chunks = splitter.split_documents(docs)
    enriched_chunks = []
    for chunk in raw_chunks:
        source = chunk.metadata.get("source")
        full_text = doc_text_by_source.get(source, "")
        context = _generate_context(llm, full_text, chunk.page_content)

        new_content = f"[Context] {context}\n\n{chunk.page_content}"
        enriched_chunks.append(
            Document(
                page_content=new_content,
                metadata={**chunk.metadata, "context_summary": context},
            )
        )

    return enriched_chunks


if __name__ == "__main__":
    from directory_loader import load_directory

    folder = r"C:\Users\mukhe\OneDrive\Desktop\Books"
    docs = load_directory(folder)
    chunks = chunk_documents(docs)

    print(f"\nInput documents: {len(docs)}")
    print(f"Output chunks:   {len(chunks)}")
    print(f"Chunk body:      ~{CHUNK_SIZE_TOKENS} tokens")
    print(f"Chunk overlap:   {CHUNK_OVERLAP_TOKENS} tokens")
    print(f"Context summary: 50-60 tokens (prepended)\n")

    for i, chunk in enumerate(chunks):
        print(f"--------- Chunk {i + 1} ---------")
        print(f"Source: {chunk.metadata.get('source', '?')}")
        print(f"Length: {len(chunk.page_content)} chars")
        print(chunk.page_content)
        print()
