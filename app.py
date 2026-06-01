"""Streamlit frontend for the parent-child RAG pipeline.

Run with::

    streamlit run app.py

The UI is single-shot query/answer with the following stages visible:
  1. A text input + Search button.
  2. The GPT-4 answer (markdown-rendered, with inline citations).
  3. The K retrieved parent chunks, each in a collapsible panel showing
     source, section header trail, parent_id, child count, length, and
     the full parent body (including the chunker's [Context] preamble).
  4. (Optional) the child hits that drove retrieval.

Sidebar controls let the user adjust K and toggle the child-hits view.
"""

import os

import streamlit as st

from rag_answer import ANSWER_MODEL, TOP_K, answer

st.set_page_config(
    page_title="Parent-Child RAG",
    page_icon=":books:",
    layout="wide",
)

st.title("Parent-Child RAG")
st.caption(
    f"MMR search over ~500-token children, return parents (<=1200 tok), "
    f"answer with `{ANSWER_MODEL}`"
)


def _src(meta):
    src = meta.get("source", "?")
    if isinstance(src, str):
        return src.split("\\")[-1].split("/")[-1]
    return "?"


def _section(meta):
    return " > ".join(
        str(meta[h]) for h in ("h1", "h2", "h3", "h4", "h5", "h6") if meta.get(h)
    )


tab_ask, tab_build = st.tabs(["Ask", "Build pipeline"])

# ------------------------------------------------------------------
# Tab 1 -- Query / Answer
# ------------------------------------------------------------------
with tab_ask:
    with st.sidebar:
        st.header("Ask settings")
        k = st.slider(
            "Candidate parents (MMR)", min_value=2, max_value=12, value=TOP_K,
            help="Retrieved via MMR, then re-ranked by a cross-encoder.",
        )
        rerank_top_n = st.slider(
            "Chunks kept after re-rank", min_value=1, max_value=4, value=2,
            help="The most relevant chunks sent to the answer LLM.",
        )
        use_rerank = st.checkbox("Cross-encoder re-rank", value=True)
        show_children = st.checkbox("Show child hits", value=False)
        st.caption(
            "Sources are loaded from `parent_chunks.jsonl` and "
            "`chroma_db/testingsamples` at query time. Candidates are "
            "re-ranked with `cross-encoder/ms-marco-MiniLM-L-6-v2`."
        )

    query = st.text_input(
        "Your question",
        placeholder="e.g. what did Tesla study?",
    )

    run = st.button("Search", type="primary", disabled=not query.strip())

    if run and query.strip():
        with st.spinner("Retrieving + re-ranking + generating answer..."):
            try:
                result = answer(
                    query.strip(),
                    k=k,
                    rerank_top_n=rerank_top_n,
                    use_rerank=use_rerank,
                )
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

        st.subheader("Answer")
        st.markdown(result["answer"])

        parents = result["parents"]
        n_cand = len(result.get("candidates", parents))
        stage = "re-ranked" if result.get("reranked") else "top (no re-rank)"
        st.subheader(f"Chunks sent to the LLM -- {stage} {len(parents)} of {n_cand}")
        if not parents:
            st.info("No relevant context was found in the knowledge base.")
        for i, p in enumerate(parents, 1):
            src = _src(p.metadata)
            section = _section(p.metadata)
            score = p.metadata.get("rerank_score")
            title = f"#{i}  -  {src}"
            if score is not None:
                title = f"#{i}  -  [score {score:.2f}]  {src}"
            if p.metadata.get("contains_image"):
                title = "[image] " + title
            if section:
                title += f"  ::  {section}"
            with st.expander(title, expanded=(i == 1)):
                cols = st.columns(4)
                pid = p.metadata.get("parent_id", "?")
                cols[0].metric(
                    "parent_id",
                    pid[:8] + "..." if isinstance(pid, str) else "?",
                )
                cols[1].metric("children", str(p.metadata.get("child_count", "?")))
                cols[2].metric("length", f"{len(p.page_content)} chars")
                cols[3].metric(
                    "rerank score",
                    f"{score:.3f}" if score is not None else "n/a",
                )
                st.markdown("**Content:**")
                st.text(p.page_content)

        if show_children:
            child_hits = result.get("child_hits", [])
            st.subheader(f"Child hits driving retrieval ({len(child_hits)})")
            for i, c in enumerate(child_hits, 1):
                src = _src(c.metadata)
                section = _section(c.metadata)
                title = f"#{i}  -  {src}"
                if section:
                    title += f"  ::  {section}"
                with st.expander(title):
                    cid = c.metadata.get("chunk_id", "?")
                    pid = c.metadata.get("parent_id", "?")
                    st.caption(
                        f"chunk_id: {cid[:8] + '...' if isinstance(cid, str) else '?'}"
                        f"  |  parent_id: {pid[:8] + '...' if isinstance(pid, str) else '?'}"
                    )
                    st.text(c.page_content)

# ------------------------------------------------------------------
# Tab 2 -- Ingestion -> Chunking -> Embedding -> Vector DB
# ------------------------------------------------------------------
with tab_build:
    st.subheader("Pipeline: Ingestion -> Chunking -> Embedding -> Vector DB")
    st.caption(
        "Runs the four-stage ingestion pipeline end-to-end. "
        "Incremental by default (only new/modified files are loaded). "
        "Toggle 'Force reload' to re-process every file in the folder."
    )

    DEFAULT_FOLDER = r"C:\Users\mukhe\OneDrive\Desktop\Books"
    folder = st.text_input(
        "Source folder",
        value=DEFAULT_FOLDER,
        help=(
            "Absolute path to a folder containing .txt / .csv / .pdf / .docx "
            "or image files. Embedded images in PDF/DOCX (and standalone "
            "image files) are detected, described by a Vision LLM, and indexed "
            "as their own atomic chunks."
        ),
    )

    bcols = st.columns(2)
    with bcols[0]:
        force_reload = st.checkbox(
            "Force reload (ignore directory_loader cache)", value=False,
        )
    with bcols[1]:
        reset_collection = st.checkbox(
            "Reset matching Chroma entries before re-embedding", value=False,
        )

    run_pipeline = st.button(
        "Run pipeline",
        type="primary",
        disabled=not folder.strip(),
        key="run_pipeline_btn",
    )

    if run_pipeline:
        from directory_loader import load_directory
        from parentalchunking import (
            build_parent_and_child_chunks,
            save_chunks_to_jsonl,
        )
        from embed_children import embed_children

        # ---- Stage 1: Ingestion ----------------------------------------
        with st.status("1. Ingestion: scanning folder...", expanded=True) as status:
            try:
                docs = load_directory(folder.strip(), force_reload=force_reload)
                st.write(f"Loaded **{len(docs)}** new/updated documents.")
                if not docs:
                    status.update(
                        label="1. Ingestion: nothing new to process",
                        state="complete",
                    )
                    st.info(
                        "No new or modified files found. "
                        "Toggle 'Force reload' to re-process the whole corpus."
                    )
                    st.stop()
                status.update(
                    label=f"1. Ingestion: {len(docs)} document(s) loaded",
                    state="complete",
                )
            except Exception as e:
                status.update(label="1. Ingestion: FAILED", state="error")
                st.error(f"Ingestion error: {e}")
                st.stop()

        # ---- Stage 2: Chunking (parental method) -----------------------
        with st.status(
            "2. Chunking: parental method (table-aware, contextual)...",
            expanded=True,
        ) as status:
            try:
                parent_store, parents, children = build_parent_and_child_chunks(docs)
                st.write(
                    f"Built **{len(parents)}** parents and **{len(children)}** children."
                )
                parent_path, child_path = save_chunks_to_jsonl(parents, children)
                st.write(
                    f"Persisted to `{os.path.basename(parent_path)}` and "
                    f"`{os.path.basename(child_path)}`."
                )
                status.update(
                    label=(
                        f"2. Chunking: {len(parents)} parents / "
                        f"{len(children)} children"
                    ),
                    state="complete",
                )
            except Exception as e:
                status.update(label="2. Chunking: FAILED", state="error")
                st.error(f"Chunking error: {e}")
                st.stop()

        # ---- Stage 3 + 4: Embedding + Vector DB storage ----------------
        with st.status(
            "3-4. Embedding + Vector DB storage (Chroma)...",
            expanded=True,
        ) as status:
            try:
                vs = embed_children(reset=reset_collection)
                total_ids = vs.get()["ids"]
                st.write(
                    f"Chroma collection `testingsamples` now contains "
                    f"**{len(total_ids)}** vectors."
                )
                status.update(
                    label=f"3-4. Embedding + Storage: {len(total_ids)} vectors stored",
                    state="complete",
                )
            except Exception as e:
                status.update(
                    label="3-4. Embedding + Storage: FAILED",
                    state="error",
                )
                st.error(f"Embedding error: {e}")
                st.stop()

        st.success(
            "Pipeline completed. Switch to the **Ask** tab to query the new index."
        )
