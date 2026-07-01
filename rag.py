"""Core RAG pipeline: vector search -> (optional) rerank -> LLM generation.

This module isolates the three retrieval/generation stages so the demo can
toggle the reranker on and off and show the difference.
"""
from typing import List, Optional

import config


def embed_query(query: str) -> List[float]:
    # Queries use VOYAGE_QUERY_MODEL, which may differ from the document model
    # (asymmetric retrieval within the shared Voyage 4 embedding space).
    vo = config.get_voyage_client()
    if config.VOYAGE_QUERY_CONTEXTUAL:
        result = vo.contextualized_embed(
            [[query]], model=config.VOYAGE_QUERY_MODEL, input_type="query",
            output_dimension=config.EMBED_DIMENSIONS)
        return result.results[0].embeddings[0]
    result = vo.embed([query], model=config.VOYAGE_QUERY_MODEL, input_type="query",
                      output_dimension=config.EMBED_DIMENSIONS)
    return result.embeddings[0]


def _vector_filter(filters: Optional[dict]) -> Optional[dict]:
    """Build an Atlas $vectorSearch filter from {path: value | [values]}."""
    if not filters:
        return None
    clauses = []
    for path, value in filters.items():
        if isinstance(value, (list, tuple, set)):
            clauses.append({path: {"$in": list(value)}})
        else:
            clauses.append({path: {"$eq": value}})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _text_filter_clauses(filters: Optional[dict]) -> list:
    """Build Atlas Search filter clauses from {path: value | [values]}."""
    if not filters:
        return []
    clauses = []
    for path, value in filters.items():
        if isinstance(value, (list, tuple, set)):
            clauses.append({"in": {"path": path, "value": list(value)}})
        else:
            clauses.append({"equals": {"path": path, "value": value}})
    return clauses


def vector_search(
    query: str,
    limit: int = 10,
    num_candidates: Optional[int] = None,
    filters: Optional[dict] = None,
) -> List[dict]:
    """First-stage dense retrieval using Atlas Vector Search.

    ``numCandidates`` defaults to ~15x ``limit`` (best practice is 10-20x) so the
    first stage surfaces a deep enough pool for the reranker to work with.
    ``filters`` applies a metadata pre-filter (requires filter fields in the index).
    """
    if num_candidates is None:
        num_candidates = max(limit * 15, 100)
    collection = config.get_collection()
    vsearch = {
        "index": config.ATLAS_VECTOR_INDEX,
        "path": "embedding",
        "queryVector": embed_query(query),
        "numCandidates": num_candidates,
        "limit": limit,
    }
    vfilter = _vector_filter(filters)
    if vfilter:
        vsearch["filter"] = vfilter
    pipeline = [
        {"$vectorSearch": vsearch},
        {
            "$project": {
                "_id": 0,
                "id": 1,
                "doc_id": 1,
                "chunk_index": 1,
                "title": 1,
                "text": 1,
                "metadata": 1,
                "vector_score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return list(collection.aggregate(pipeline))


def text_search(query: str, limit: int = 10, filters: Optional[dict] = None) -> List[dict]:
    """First-stage lexical (BM25) retrieval using Atlas Search."""
    collection = config.get_collection()
    text_op = {"text": {"query": query, "path": ["title", "text"]}}
    filter_clauses = _text_filter_clauses(filters)
    if filter_clauses:
        search = {
            "index": config.ATLAS_TEXT_INDEX,
            "compound": {"must": [text_op], "filter": filter_clauses},
        }
    else:
        search = {"index": config.ATLAS_TEXT_INDEX, **text_op}
    pipeline = [
        {"$search": search},
        {"$limit": limit},
        {
            "$project": {
                "_id": 0,
                "id": 1,
                "doc_id": 1,
                "chunk_index": 1,
                "title": 1,
                "text": 1,
                "metadata": 1,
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


RANK_FUSION_OVERFETCH = 3  # per-arm candidate depth (x limit) before fusion


def _rank_fusion_pipeline(
    query: str,
    query_vector: List[float],
    limit: int,
    filters: Optional[dict] = None,
    overfetch: int = RANK_FUSION_OVERFETCH,
) -> list:
    """Build a single Atlas ``$rankFusion`` aggregation fusing vector + BM25 arms.

    Each arm overfetches ``limit * overfetch`` candidates so the server-side RRF
    draws from a deeper pool than the final ``limit``. The fused relevance is
    projected as ``rrf_score`` (Atlas exposes it via ``{$meta: "score"}``).
    """
    arm_limit = max(limit * overfetch, limit)
    vsearch = {
        "index": config.ATLAS_VECTOR_INDEX,
        "path": "embedding",
        "queryVector": query_vector,
        "numCandidates": max(arm_limit * 15, 100),
        "limit": arm_limit,
    }
    vfilter = _vector_filter(filters)
    if vfilter:
        vsearch["filter"] = vfilter

    text_op = {"text": {"query": query, "path": ["title", "text"]}}
    filter_clauses = _text_filter_clauses(filters)
    if filter_clauses:
        search = {
            "index": config.ATLAS_TEXT_INDEX,
            "compound": {"must": [text_op], "filter": filter_clauses},
        }
    else:
        search = {"index": config.ATLAS_TEXT_INDEX, **text_op}

    return [
        {
            "$rankFusion": {
                "input": {
                    "pipelines": {
                        "vector": [{"$vectorSearch": vsearch}],
                        "text": [{"$search": search}, {"$limit": arm_limit}],
                    }
                },
                "combination": {"weights": {"vector": 1.0, "text": 1.0}},
            }
        },
        {"$limit": limit},
        {
            "$project": {
                "_id": 0,
                "id": 1,
                "doc_id": 1,
                "chunk_index": 1,
                "title": 1,
                "text": 1,
                "metadata": 1,
                "rrf_score": {"$meta": "score"},
            }
        },
    ]


def hybrid_search(query: str, limit: int = 10, filters: Optional[dict] = None) -> List[dict]:
    """First-stage hybrid retrieval using Atlas native ``$rankFusion``.

    Vector and BM25 arms each overfetch a deeper candidate pool, then Atlas fuses
    them server-side with reciprocal rank fusion in one aggregation (no client-side
    round-trips). ``fuse_rrf`` is retained for the unit tests and as a reference
    implementation of the same scoring.
    """
    collection = config.get_collection()
    pipeline = _rank_fusion_pipeline(query, embed_query(query), limit, filters)
    return list(collection.aggregate(pipeline))


def first_stage_retrieve(
    query: str, retrieval: str = "vector", limit: int = 10, filters: Optional[dict] = None
) -> List[dict]:
    """Dispatch to the configured first-stage retriever (text, vector, or hybrid)."""
    if retrieval == "hybrid":
        return hybrid_search(query, limit=limit, filters=filters)
    if retrieval == "text":
        return text_search(query, limit=limit, filters=filters)
    return vector_search(query, limit=limit, filters=filters)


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
    """Generate a grounded, source-cited answer via the Grove gateway.

    Each context is numbered ``[1..N]`` (matching the order of ``context_docs``)
    and the model is asked to cite the source numbers it used, so the caller can
    map citations back to the retrieved chunks.
    """
    client = config.get_llm_client()
    context = "\n\n".join(
        f"[{i}] {d['title']}: {d['text']}" for i, d in enumerate(context_docs, 1)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a B2B customer-support assistant for Atlas Industrial "
                "Supply, a distributor of industrial components and MRO supplies. "
                "Answer the question using ONLY the numbered sources provided. "
                "Cite the source number(s) you used in square brackets (e.g. [1], "
                "[2]) immediately after the claim they support. "
                "If the sources do not contain the answer, say you don't know."
            ),
        },
        {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {query}"},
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
    filters: Optional[dict] = None,
) -> dict:
    """Run the full pipeline and return the contexts used plus the final answer."""
    candidates = first_stage_retrieve(
        query, retrieval=retrieval, limit=first_stage_k, filters=filters
    )
    if use_reranker:
        contexts = rerank_documents(query, candidates, top_k=top_k, instruction=instruction)
    else:
        contexts = candidates[:top_k]
    answer = generate_answer(query, contexts)
    return {"query": query, "contexts": contexts, "answer": answer}
