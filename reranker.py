"""Cross-encoder re-ranker.

Sits between retrieval and answer generation. The retriever returns a
candidate pool of parent chunks ranked by MMR over child embeddings;
that ranking reflects *embedding* similarity, which is a fast but coarse
relevance signal. A cross-encoder re-scores each ``(query, chunk)`` pair
jointly -- the query and chunk attend to each other inside one
transformer pass -- which is a far stronger relevance signal than the
bi-encoder embeddings used at retrieval time.

Pipeline::

    retriever.retrieve(query, k=N)        # N candidate parents (MMR)
      |
      v
    rerank(query, candidates, top_n=2)    # cross-encoder re-scores
      |                                   # -> keep the 2 most relevant
      v
    rag_answer  -> ChatOpenAI

The model (``cross-encoder/ms-marco-MiniLM-L-6-v2``) runs locally on CPU.
It is downloaded from the HuggingFace hub on first use (~80 MB) and then
cached on disk. The loaded model is memoised for the process lifetime so
repeated queries (e.g. in the Streamlit app) do not reload it.

Run standalone to sanity-check the model::

    python reranker.py "your query here"
"""

from functools import lru_cache

# Cross-encoder trained on MS MARCO passage ranking. Outputs a single
# relevance logit per (query, passage) pair -- higher means more relevant.
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DEFAULT_TOP_N = 2     # chunks forwarded to the answer LLM
MAX_LENGTH = 512      # tokenizer truncation; parents can exceed this


@lru_cache(maxsize=1)
def _get_model():
    """Load (and memoise) the cross-encoder.

    Imported lazily so that merely importing this module does not pull in
    torch / sentence-transformers until a rerank is actually requested.
    """
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, max_length=MAX_LENGTH)


def score(query, parents):
    """Return ``[(parent, score), ...]`` sorted by descending relevance.

    Scores are the raw cross-encoder logits (unbounded; higher = more
    relevant). The input list is not mutated.
    """
    if not parents:
        return []

    model = _get_model()
    pairs = [(query, p.page_content) for p in parents]
    scores = model.predict(pairs)  # numpy array of floats

    ranked = sorted(
        zip(parents, (float(s) for s in scores)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return ranked


def rerank(query, parents, top_n=DEFAULT_TOP_N):
    """Re-rank ``parents`` against ``query`` and return the top ``top_n``.

    Each returned Document gets a ``rerank_score`` added to its metadata
    for downstream visibility (display, debugging). Returns the documents
    in descending relevance order.
    """
    ranked = score(query, parents)
    top = ranked[:top_n]

    result = []
    for doc, s in top:
        # Annotate for visibility; harmless if the doc is reused elsewhere.
        doc.metadata["rerank_score"] = s
        result.append(doc)
    return result


def _src(metadata):
    src = metadata.get("source", "?")
    if isinstance(src, str):
        return src.split("\\")[-1].split("/")[-1]
    return src


if __name__ == "__main__":
    import sys

    from retriever import retrieve

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:]).strip()
    else:
        query = input("Query: ").strip()
    if not query:
        print("No query provided.")
        sys.exit(1)

    candidates, _ = retrieve(query, k=6)
    print(f"\nQuery: {query}")
    print(f"Retrieved {len(candidates)} candidate parents; re-ranking...\n")

    ranked = score(query, candidates)
    for rank, (doc, s) in enumerate(ranked, 1):
        marker = "  <-- kept" if rank <= DEFAULT_TOP_N else ""
        print(f"  {rank}. score={s:7.3f}  {_src(doc.metadata)}{marker}")
