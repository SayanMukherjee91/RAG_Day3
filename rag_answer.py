"""End-to-end RAG answer generator.

Pipeline::

    query
      |
      v
    retriever.retrieve(query, k=3)
      |          (MMR over children -> dedup by parent_id -> top-3 parents)
      v
    top-3 parent chunks
      |
      v
    ChatOpenAI(model="gpt-4o", temperature=0).invoke(system + user)
      |
      v
    final natural-language answer

Run with::

    python rag_answer.py "your question here"
    python rag_answer.py                       # prompts for input

Programmatic::

    from rag_answer import answer
    result = answer("what did Tesla study", k=3)
    print(result["answer"])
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

Rules:
- Ground every factual claim in the provided chunks.
- If the chunks do not contain enough information to answer, say so
  clearly rather than guessing.
- Cite the source filename and section for the facts you use. Cite
  inline as (source.pdf, section).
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
