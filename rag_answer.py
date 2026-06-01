"""End-to-end RAG answer generator.

Pipeline::

    query
      |
      v
    retriever.retrieve(query, k=CANDIDATE_K)
      |          (MMR over children -> dedup by parent_id -> candidate parents)
      v
    candidate parent chunks
      |
      v
    reranker.rerank(query, candidates, top_n=RERANK_TOP_N)
      |          (cross-encoder re-scores -> keep the 2 most relevant)
      v
    top-2 parent chunks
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
    result = answer("what did Tesla study")
    print(result["answer"])
"""

import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from reranker import rerank
from retriever import retrieve

load_dotenv()

ANSWER_MODEL = "gpt-4o"
CANDIDATE_K = 6        # parents retrieved (MMR) before re-ranking
RERANK_TOP_N = 2       # chunks the cross-encoder keeps for the answer LLM

# Backwards-compatible alias: callers importing TOP_K get the candidate
# pool size (what the retriever fetches before re-ranking).
TOP_K = CANDIDATE_K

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


def answer(query, k=CANDIDATE_K, rerank_top_n=RERANK_TOP_N,
           model=ANSWER_MODEL, use_rerank=True):
    """Answer ``query`` over the retrieved + re-ranked context.

    ``k`` candidate parents are retrieved via MMR, a cross-encoder
    re-ranks them, and the top ``rerank_top_n`` (default 2) are sent to
    the answer LLM. Set ``use_rerank=False`` to fall back to the raw MMR
    order (useful for A/B comparison).

    The returned dict includes the chosen ``parents`` (what the LLM saw),
    the full ``candidates`` pool, and the ``child_hits`` for visibility.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing or unset in .env -- required for the answer LLM."
        )

    candidates, child_hits = retrieve(query, k=k)
    if not candidates:
        return {
            "answer": "No relevant context found in the knowledge base.",
            "parents": [],
            "candidates": [],
            "child_hits": child_hits,
            "reranked": False,
        }

    if use_rerank:
        parents = rerank(query, candidates, top_n=rerank_top_n)
    else:
        parents = candidates[:rerank_top_n]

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
        "candidates": candidates,
        "child_hits": child_hits,
        "reranked": use_rerank,
    }


def _print_result(query, result):
    print(f"\nQuery: {query}\n")
    n_cand = len(result.get("candidates", result["parents"]))
    stage = "re-ranked top" if result.get("reranked") else "top"
    print(f"Retrieved {n_cand} candidates; {stage} {len(result['parents'])} "
          f"sent to {ANSWER_MODEL}:")
    for i, p in enumerate(result["parents"], 1):
        src = p.metadata.get("source", "?")
        if isinstance(src, str):
            src = src.split("\\")[-1].split("/")[-1]
        section = _format_section(p.metadata)
        score = p.metadata.get("rerank_score")
        line = f"  {i}. "
        if score is not None:
            line += f"[score {score:6.3f}] "
        line += src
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
