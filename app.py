"""Streamlit UI comparing text, vector, and hybrid retrieval side by side.

Each column runs one first-stage retriever. A single toggle enables Voyage
rerank-2.5 (with an optional instruction) for all three at once.

Run:
    streamlit run app.py
"""
import json
import os

import streamlit as st

import config
import rag

MODES = [
    ("text", "Text only (BM25)"),
    ("vector", "Vector only"),
    ("hybrid", "Hybrid (RRF)"),
]

# Metadata fields exposed as sidebar filters (Atlas index must allow filtering).
FILTER_FIELDS = ["doc_type", "region", "supplier", "version"]
DATA_FILE = os.path.join(os.path.dirname(__file__), "data", "documents.json")


@st.cache_data
def filter_options():
    """Distinct values per filter field, read from the curated corpus."""
    with open(DATA_FILE, "r", encoding="utf-8") as fh:
        docs = json.load(fh)
    options = {field: set() for field in FILTER_FIELDS}
    for doc in docs:
        meta = doc.get("metadata") or {}
        for field in FILTER_FIELDS:
            if meta.get(field) is not None:
                options[field].add(meta[field])
    return {field: sorted(values) for field, values in options.items()}


def score_str(doc):
    """Render whichever score the retrieval/rerank stage attached to a doc."""
    if doc.get("rerank_score") is not None:
        return f"rerank {doc['rerank_score']:.3f}"
    if doc.get("rrf_score") is not None:
        return f"rrf {doc['rrf_score']:.4f}"
    if doc.get("vector_score") is not None:
        return f"vector {doc['vector_score']:.3f}"
    if doc.get("text_score") is not None:
        return f"text {doc['text_score']:.3f}"
    return "n/a"


def source_ref(doc):
    """Citation reference: parent doc id, with a #chunk suffix when chunked."""
    doc_id = doc.get("doc_id", doc["id"])
    if doc.get("id") == doc_id:
        return doc_id
    return f"{doc_id}#{doc.get('chunk_index', 0)}"


def run_mode(mode, query, instruction, use_reranker, first_stage_k, top_k, generate,
             filters=None):
    candidates = rag.first_stage_retrieve(
        query, retrieval=mode, limit=first_stage_k, filters=filters
    )
    if use_reranker:
        contexts = rag.rerank_documents(
            query, candidates, top_k=top_k, instruction=instruction
        )
    else:
        contexts = candidates[:top_k]
    answer = rag.generate_answer(query, contexts) if (generate and contexts) else None
    return contexts, answer


def render_column(label, mode, params):
    st.subheader(label)
    flags = "reranked" if params["use_reranker"] else "first-stage order"
    if params["use_reranker"] and params["instruction"]:
        flags += " · instruction"
    st.caption(flags)
    try:
        contexts, answer = run_mode(mode, **params)
    except Exception as exc:  # surface config/Atlas/API errors per column
        st.error(f"{type(exc).__name__}: {exc}")
        return
    if answer is not None:
        st.markdown("**Answer**")
        st.write(answer)
    st.markdown("**Sources** (the answer cites these as `[n]`)")
    if not contexts:
        st.write("_No results._")
    for i, doc in enumerate(contexts, 1):
        with st.expander(f"[{i}] {doc['title']}  ·  {score_str(doc)}"):
            meta = doc.get("metadata") or {}
            caption = f"source: {source_ref(doc)}"
            if meta:
                caption += (
                    f" · {meta.get('doc_type', '—')} · {meta.get('supplier', '—')} · "
                    f"{meta.get('region', '—')} · v{meta.get('version', '—')}"
                )
            st.caption(caption)
            st.write(doc["text"])


def main():
    st.set_page_config(page_title="Reranker RAG Demo", layout="wide")
    st.title("Voyage rerank-2.5 — Retrieval Comparison")
    st.caption(
        f"Embeddings: {config.VOYAGE_EMBED_MODEL} · "
        f"Reranker: {config.VOYAGE_RERANK_MODEL} · LLM: {config.GROVE_MODEL}"
    )

    with st.sidebar:
        st.header("Settings")
        use_reranker = st.checkbox("Enable reranking (rerank-2.5)", value=True)
        instruction = st.text_area(
            "Reranker instruction (optional)",
            value="",
            help="Natural-language steer applied when reranking is enabled.",
        )
        first_stage_k = st.slider("First-stage candidates (k)", 5, 50, 20)
        top_k = st.slider("Contexts kept (top_k)", 1, 10, 3)
        generate = st.checkbox(
            "Generate LLM answers", value=True, help="Calls the LLM once per column."
        )

        st.subheader("Metadata filters")
        st.caption("Restrict first-stage retrieval to matching documents.")
        options = filter_options()
        selected = {
            field: st.multiselect(field, options[field]) for field in FILTER_FIELDS
        }
        # Map selections to metadata.<field> paths; empty selections = no filter.
        filters = {
            f"metadata.{field}": values
            for field, values in selected.items()
            if values
        } or None

    query = st.text_input("Query", value="How do I recharge it?")
    run = st.button("Run comparison", type="primary")

    if not run:
        st.info("Enter a query and click **Run comparison**.")
        return
    if not query.strip():
        st.warning("Please enter a query.")
        return

    params = {
        "query": query.strip(),
        "instruction": instruction.strip() or None,
        "use_reranker": use_reranker,
        "first_stage_k": first_stage_k,
        "top_k": top_k,
        "generate": generate,
        "filters": filters,
    }
    for col, (mode, label) in zip(st.columns(len(MODES)), MODES):
        with col:
            render_column(label, mode, params)


if __name__ == "__main__":
    main()
