"""Side-by-side demo of the value of the Voyage rerank-2.5 model.

Usage:
    python demo.py                     # run the two scripted scenarios
    python demo.py --query "..."       # compare baseline vs reranked for a query
    python demo.py --query "..." --instruction "..."  # show instruction following
"""
import argparse
import textwrap

import rag

RULE = "=" * 78
SUB = "-" * 78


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


def _print_contexts(label, contexts):
    print(f"\n{label}")
    for i, doc in enumerate(contexts, 1):
        print(f"  {i}. {doc['title']:<32} ({_score_str(doc)})")


def _print_answer(answer):
    print("\n  Answer:")
    for line in textwrap.wrap(answer, width=72):
        print(f"    {line}")


def compare(query, instruction=None, first_stage_k=10, top_k=3, retrieval="vector"):
    print(RULE)
    print(f"QUERY: {query}")
    if instruction:
        print(f"INSTRUCTION: {instruction}")
    print(f"RETRIEVAL: {retrieval}")
    print(RULE)

    baseline = rag.answer_query(
        query,
        use_reranker=False,
        first_stage_k=first_stage_k,
        top_k=top_k,
        retrieval=retrieval,
    )
    print(f"\n### WITHOUT RERANKER ({retrieval} search order)")
    _print_contexts("Top contexts:", baseline["contexts"])
    _print_answer(baseline["answer"])

    print(f"\n{SUB}")
    reranked = rag.answer_query(
        query,
        use_reranker=True,
        instruction=instruction,
        first_stage_k=first_stage_k,
        top_k=top_k,
        retrieval=retrieval,
    )
    label = "### WITH rerank-2.5"
    if instruction:
        label += " + INSTRUCTION"
    print(f"\n{label}")
    _print_contexts("Top contexts:", reranked["contexts"])
    _print_answer(reranked["answer"])
    print(f"\n{RULE}\n")


def scenario_reranking():
    """Distractor docs about shipping/warranty times outrank the true returns doc."""
    print("\nSCENARIO 1 - Reranking rescues the right document\n")
    compare("How long do I have to send something back if I change my mind?")


def scenario_instruction():
    """An ambiguous query that an instruction disambiguates between two products."""
    print("\nSCENARIO 2 - Instruction-following steers an ambiguous query\n")
    query = "How do I recharge it?"
    print(">>> First, WITHOUT an instruction (ambiguous between two products):")
    compare(query)
    print(">>> Now WITH an instruction that names the product:")
    compare(
        query,
        instruction="The customer is asking about the Basecamp solar lantern, not the headlamp.",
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
    args = parser.parse_args()

    if args.query:
        compare(
            args.query,
            instruction=args.instruction,
            first_stage_k=args.first_stage_k,
            top_k=args.top_k,
            retrieval=args.retrieval,
        )
    else:
        scenario_reranking()
        scenario_instruction()


if __name__ == "__main__":
    main()
