"""Retrieval evaluation harness for the reranker demo.

Quantifies the lift from hybrid retrieval and from rerank-2.5 (with and without
instructions) over a labeled query set with gold document ids.

Metrics: Recall@5, NDCG@10, MRR. Retrieval is exercised end-to-end against
Atlas, but the LLM is NOT called (this measures retrieval quality only).

Run after ingest.py:
    python eval.py
    python eval.py --first-stage-k 20
"""
import argparse
import json
import math
import os

import rag

DEFAULT_DATA = os.path.join(os.path.dirname(__file__), "data", "eval_queries.json")


def recall_at_k(ranked_ids, relevant, k=5):
    rel = set(relevant)
    if not rel:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in rel)
    return hits / len(rel)


def ndcg_at_k(ranked_ids, relevant, k=10):
    rel = set(relevant)
    dcg = sum(
        1.0 / math.log2(i + 2)
        for i, doc_id in enumerate(ranked_ids[:k])
        if doc_id in rel
    )
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0


def mrr(ranked_ids, relevant):
    rel = set(relevant)
    for i, doc_id in enumerate(ranked_ids):
        if doc_id in rel:
            return 1.0 / (i + 1)
    return 0.0


def _ids(docs):
    """Ranked parent-document ids, deduped in order.

    Retrieval returns chunks, but gold labels are document-level, so collapse
    chunks of the same document to their parent ``doc_id`` (keeping first rank).
    """
    seen = set()
    ranked = []
    for d in docs:
        doc_id = d.get("doc_id", d["id"])
        if doc_id not in seen:
            seen.add(doc_id)
            ranked.append(doc_id)
    return ranked


def _score(ranked_ids, relevant):
    return (
        recall_at_k(ranked_ids, relevant, 5),
        ndcg_at_k(ranked_ids, relevant, 10),
        mrr(ranked_ids, relevant),
    )


def _mean(rows):
    n = len(rows)
    if not n:
        return (0.0, 0.0, 0.0)
    return tuple(sum(r[i] for r in rows) / n for i in range(3))


def _print_table(title, results):
    print(f"\n{title}")
    print(f"  {'method':<22}{'Recall@5':>10}{'NDCG@10':>10}{'MRR':>8}")
    print(f"  {'-' * 48}")
    for method, (recall, ndcg, mrr_v) in results.items():
        print(f"  {method:<22}{recall:>10.3f}{ndcg:>10.3f}{mrr_v:>8.3f}")


def evaluate(queries, first_stage_k):
    methods = ["vector", "hybrid", "vector+rerank", "hybrid+rerank"]
    rows = {m: [] for m in methods}
    for q in queries:
        query, relevant = q["query"], q["relevant"]
        vec = rag.vector_search(query, limit=first_stage_k)
        hyb = rag.hybrid_search(query, limit=first_stage_k)
        vec_rr = rag.rerank_documents(query, vec, top_k=len(vec)) if vec else []
        hyb_rr = rag.rerank_documents(query, hyb, top_k=len(hyb)) if hyb else []
        rows["vector"].append(_score(_ids(vec), relevant))
        rows["hybrid"].append(_score(_ids(hyb), relevant))
        rows["vector+rerank"].append(_score(_ids(vec_rr), relevant))
        rows["hybrid+rerank"].append(_score(_ids(hyb_rr), relevant))
        print(f"  evaluated: {q['id']}")
    return {m: _mean(rows[m]) for m in methods}


def evaluate_instructions(queries, first_stage_k):
    rows = {"hybrid+rerank (no instruction)": [], "hybrid+rerank + instruction": []}
    for q in queries:
        query, relevant = q["query"], q["relevant"]
        hyb = rag.hybrid_search(query, limit=first_stage_k)
        if not hyb:
            continue
        plain = rag.rerank_documents(query, hyb, top_k=len(hyb))
        guided = rag.rerank_documents(
            query, hyb, top_k=len(hyb), instruction=q["instruction"]
        )
        rows["hybrid+rerank (no instruction)"].append(_score(_ids(plain), relevant))
        rows["hybrid+rerank + instruction"].append(_score(_ids(guided), relevant))
        print(f"  evaluated: {q['id']}")
    return {m: _mean(r) for m, r in rows.items()}


def main():
    parser = argparse.ArgumentParser(description="Reranker retrieval evaluation")
    parser.add_argument("--data", default=DEFAULT_DATA, help="Eval query set JSON")
    parser.add_argument(
        "--first-stage-k", type=int, default=20, help="Candidates from first-stage retrieval"
    )
    args = parser.parse_args()

    with open(args.data, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    print(f"Evaluating {len(data['queries'])} standard queries "
          f"(first_stage_k={args.first_stage_k})...")
    standard = evaluate(data["queries"], args.first_stage_k)
    _print_table("STANDARD QUERIES (retrieval quality)", standard)

    print(f"\nEvaluating {len(data['instruction_queries'])} instruction queries...")
    instr = evaluate_instructions(data["instruction_queries"], args.first_stage_k)
    _print_table("INSTRUCTION-FOLLOWING (ambiguous queries)", instr)


if __name__ == "__main__":
    main()
