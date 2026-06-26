"""Side-by-side demo of the value of the Voyage rerank-2.5 model.

Usage:
    python demo.py                     # run the two scripted scenarios
    python demo.py --query "..."       # compare baseline vs reranked for a query
    python demo.py --query "..." --instruction "..."  # show instruction following
    python demo.py --query "..." --filter region=US --filter doc_type=policy
"""
import argparse
import textwrap

import rag

RULE = "=" * 78
SUB = "-" * 78

# Metadata fields that --filter may target (must be filterable in the indexes).
FILTER_FIELDS = ("supplier", "region", "version", "doc_type")


def parse_filters(pairs):
    """Turn ['region=US', 'doc_type=policy'] into {'metadata.region': 'US', ...}.

    A field repeated across pairs collects into a list (match any of the values),
    mirroring the metadata filter shape the Streamlit sidebar produces.
    """
    if not pairs:
        return None
    collected = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--filter expects FIELD=VALUE, got '{pair}'")
        field, value = (part.strip() for part in pair.split("=", 1))
        if field not in FILTER_FIELDS:
            raise SystemExit(
                f"unknown filter field '{field}'; choose from {', '.join(FILTER_FIELDS)}"
            )
        collected.setdefault(field, []).append(value)
    return {f"metadata.{field}": (vals[0] if len(vals) == 1 else vals)
            for field, vals in collected.items()}


def _score_str(doc):
    if doc.get("rerank_score") is not None:
        return f"rerank={doc['rerank_score']:.3f}"
    if doc.get("rrf_score") is not None:
        return f"rrf={doc['rrf_score']:.4f}"
    if doc.get("vector_score") is not None:
        return f"vector={doc['vector_score']:.3f}"
    if doc.get("text_score") is not None:
        return f"text={doc['text_score']:.3f}"
    return "n/a"


def _source_ref(doc):
    """Citation reference: parent doc id, with a #chunk suffix when chunked."""
    doc_id = doc.get("doc_id", doc["id"])
    if doc.get("id") == doc_id:
        return doc_id
    return f"{doc_id}#{doc.get('chunk_index', 0)}"


def _print_contexts(label, contexts):
    print(f"\n{label}")
    for i, doc in enumerate(contexts, 1):
        meta = doc.get("metadata") or {}
        tag = f" [{meta['doc_type']}]" if meta.get("doc_type") else ""
        print(f"  [{i}] {doc['title']:<34} ({_score_str(doc)}){tag} · {_source_ref(doc)}")


def _print_answer(answer):
    print("\n  Answer:")
    for line in textwrap.wrap(answer, width=72):
        print(f"    {line}")


def compare(query, instruction=None, first_stage_k=10, top_k=3, retrieval="vector",
            filters=None):
    print(RULE)
    print(f"QUERY: {query}")
    if instruction:
        print(f"INSTRUCTION: {instruction}")
    print(f"RETRIEVAL: {retrieval}")
    if filters:
        print(f"FILTERS: {filters}")
    print(RULE)

    baseline = rag.answer_query(
        query,
        use_reranker=False,
        first_stage_k=first_stage_k,
        top_k=top_k,
        retrieval=retrieval,
        filters=filters,
    )
    print(f"\n### WITHOUT RERANKER ({retrieval} search order)")
    _print_contexts("Sources (cited as [n]):", baseline["contexts"])
    _print_answer(baseline["answer"])

    print(f"\n{SUB}")
    reranked = rag.answer_query(
        query,
        use_reranker=True,
        instruction=instruction,
        first_stage_k=first_stage_k,
        top_k=top_k,
        retrieval=retrieval,
        filters=filters,
    )
    label = "### WITH rerank-2.5"
    if instruction:
        label += " + INSTRUCTION"
    print(f"\n{label}")
    _print_contexts("Sources (cited as [n]):", reranked["contexts"])
    _print_answer(reranked["answer"])
    print(f"\n{RULE}\n")


def scenario_reranking():
    """Distractor docs about lead times, freight claims, and RMA windows outrank
    the true receiving-discrepancy doc."""
    print("\nSCENARIO 1 - Reranking rescues the right document\n")
    compare("How long do I have to report a damaged or incorrect delivery?")


def scenario_instruction():
    """An ambiguous query that an instruction disambiguates between two S2 tools."""
    print("\nSCENARIO 2 - Instruction-following steers an ambiguous query\n")
    query = "How do I recharge it?"
    print(">>> First, WITHOUT an instruction (ambiguous between two products):")
    compare(query)
    print(">>> Now WITH an instruction that names the product:")
    compare(
        query,
        instruction="The customer is asking about the Summit S2 impact wrench, not the angle grinder.",
    )


def main():
    parser = argparse.ArgumentParser(description="Voyage rerank-2.5 RAG demo")
    parser.add_argument("--query", help="Run a custom query comparison")
    parser.add_argument("--instruction", help="Optional rerank-2.5 instruction")
    parser.add_argument("--top-k", type=int, default=3, help="Contexts sent to the LLM")
    parser.add_argument(
        "--first-stage-k", type=int, default=10, help="Candidates from first-stage retrieval"
    )
    parser.add_argument(
        "--retrieval",
        choices=["text", "vector", "hybrid"],
        default="vector",
        help="First-stage retrieval mode",
    )
    parser.add_argument(
        "--filter",
        action="append",
        metavar="FIELD=VALUE",
        help="Metadata pre-filter (repeatable); FIELD in "
             "supplier/region/version/doc_type, e.g. --filter region=US",
    )
    args = parser.parse_args()
    filters = parse_filters(args.filter)

    if args.query:
        compare(
            args.query,
            instruction=args.instruction,
            first_stage_k=args.first_stage_k,
            top_k=args.top_k,
            retrieval=args.retrieval,
            filters=filters,
        )
    else:
        scenario_reranking()
        scenario_instruction()


if __name__ == "__main__":
    main()
