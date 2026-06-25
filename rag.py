"""Core RAG pipeline: vector search -> (optional) rerank -> LLM generation.

This module isolates the three retrieval/generation stages so the demo can
toggle the reranker on and off and show the difference.
"""
from typing import List, Optional

import config


def embed_query(query: str) -> List[float]:
    vo = config.get_voyage_client()
    result = vo.embed([query], model=config.VOYAGE_EMBED_MODEL, input_type="query")
    return result.embeddings[0]


def vector_search(
    query: str, limit: int = 10, num_candidates: Optional[int] = None
) -> List[dict]:
    """First-stage dense retrieval using Atlas Vector Search.

    ``numCandidates`` defaults to ~15x ``limit`` (best practice is 10-20x) so the
    first stage surfaces a deep enough pool for the reranker to work with.
    """
    if num_candidates is None:
        num_candidates = max(limit * 15, 100)
    collection = config.get_collection()
    pipeline = [
        {
            "$vectorSearch": {
                "index": config.ATLAS_VECTOR_INDEX,
                "path": "embedding",
                "queryVector": embed_query(query),
                "numCandidates": num_candidates,
                "limit": limit,
            }
        },
        {
            "$project": {
                "_id": 0,
                "id": 1,
                "title": 1,
                "text": 1,
                "vector_score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return list(collection.aggregate(pipeline))


def text_search(query: str, limit: int = 10) -> List[dict]:
    """First-stage lexical (BM25) retrieval using Atlas Search."""
    collection = config.get_collection()
    pipeline = [
        {
            "$search": {
                "index": config.ATLAS_TEXT_INDEX,
                "text": {"query": query, "path": ["title", "text"]},
            }
        },
        {"$limit": limit},
        {
            "$project": {
                "_id": 0,
                "id": 1,
                "title": 1,
                "text": 1,
                "text_score": {"$meta": "searchScore"},
            }
        },
    ]
    return list(collection.aggregate(pipeline))


def fuse_rrf(result_lists: List[List[dict]], k: int = 60, limit: int = 10) -> List[dict]:
    """Combine ranked result lists with Reciprocal Rank Fusion.

    RRF score for a document is ``sum(1 / (k + rank))`` across every list it
    appears in (rank is 0-based). It needs no score normalization, which makes it
    a robust default for fusing lexical and dense rankings.
    """
    scores: dict = {}
    docs: dict = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            doc_id = doc["id"]
            docs[doc_id] = doc
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    fused = []
    for doc_id, score in ranked[:limit]:
        doc = dict(docs[doc_id])
        doc["rrf_score"] = score
        fused.append(doc)
    return fused


def hybrid_search(query: str, limit: int = 10) -> List[dict]:
    """First-stage hybrid retrieval: vector + BM25 fused with RRF."""
    vec = vector_search(query, limit=limit)
    txt = text_search(query, limit=limit)
    return fuse_rrf([vec, txt], limit=limit)


def first_stage_retrieve(query: str, retrieval: str = "vector", limit: int = 10) -> List[dict]:
    """Dispatch to the configured first-stage retriever (text, vector, or hybrid)."""
    if retrieval == "hybrid":
        return hybrid_search(query, limit=limit)
    if retrieval == "text":
        return text_search(query, limit=limit)
    return vector_search(query, limit=limit)


def _query_with_instruction(query: str, instruction: Optional[str]) -> str:
    """rerank-2.5 follows natural-language instructions appended to the query."""
    if not instruction:
        return query
    return f"{query}\n\nInstruction: {instruction}"


def rerank_documents(
    query: str,
    docs: List[dict],
    top_k: int = 3,
    instruction: Optional[str] = None,
) -> List[dict]:
    """Second-stage reranking with Voyage rerank-2.5 (optionally instruction-guided)."""
    if not docs:
        return []
    vo = config.get_voyage_client()
    passages = [f"{d['title']}\n{d['text']}" for d in docs]
    reranking = vo.rerank(
        _query_with_instruction(query, instruction),
        passages,
        model=config.VOYAGE_RERANK_MODEL,
        top_k=top_k,
    )
    reranked = []
    for r in reranking.results:
        doc = dict(docs[r.index])
        doc["rerank_score"] = r.relevance_score
        reranked.append(doc)
    return reranked


def generate_answer(query: str, context_docs: List[dict]) -> str:
    """Generate a grounded answer from the retrieved context via the Grove gateway."""
    client = config.get_llm_client()
    context = "\n\n".join(f"[{d['title']}] {d['text']}" for d in context_docs)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a customer-support assistant for Atlas Outfitters. "
                "Answer the question using ONLY the provided context. "
                "If the context does not contain the answer, say you don't know."
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]
    response = client.chat.completions.create(
        model=config.GROVE_MODEL, messages=messages
    )
    return response.choices[0].message.content.strip()


def answer_query(
    query: str,
    use_reranker: bool = True,
    instruction: Optional[str] = None,
    first_stage_k: int = 10,
    top_k: int = 3,
    retrieval: str = "vector",
) -> dict:
    """Run the full pipeline and return the contexts used plus the final answer."""
    candidates = first_stage_retrieve(query, retrieval=retrieval, limit=first_stage_k)
    if use_reranker:
        contexts = rerank_documents(query, candidates, top_k=top_k, instruction=instruction)
    else:
        contexts = candidates[:top_k]
    answer = generate_answer(query, contexts)
    return {"query": query, "contexts": contexts, "answer": answer}
