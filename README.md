# RAG Demo: MongoDB Atlas Vector Search + Voyage AI Reranker

A small RAG demo that pairs **MongoDB Atlas Vector Search** as the first-stage
retriever with Voyage AI's **`rerank-2.5`** model
([announcement](https://blog.voyageai.com/2025/08/11/rerank-2-5)) as a
second-stage reranker, to show the lift the reranker adds on top of Atlas
retrieval in a two-stage pipeline:

```
query → first-stage retrieval (text, vector, or hybrid) → Voyage rerank-2.5 → LLM answer (Grove)
```

It demonstrates the two headline benefits from the blog post:

1. **Better retrieval accuracy** — a cross-encoder reranker rescues the truly
   relevant document when first-stage retrieval ranks distractors higher.
2. **Instruction-following** — `rerank-2.5` lets you steer relevance with a
   natural-language instruction appended to the query.

It also ships **hybrid retrieval** (vector + BM25 fused with Reciprocal Rank
Fusion) and an **evaluation harness** that quantifies the lift with Recall@5,
NDCG@10, and MRR over a labeled query set.

## Architecture

| Stage            | Technology                                  |
| ---------------- | ------------------------------------------- |
| Embeddings       | Voyage `voyage-3.5`                         |
| First-stage search | Atlas Vector Search (`$vectorSearch`) and/or BM25 (`$search`), fused with RRF |
| Reranking        | Voyage `rerank-2.5`                         |
| Generation (LLM) | OpenAI via the **Grove** gateway (Azure APIM, authenticated with an `api-key` header; configurable `base_url`) |

## Prerequisites

- Python 3.9+
- A **MongoDB Atlas** cluster (Vector Search is not available on local MongoDB)
- A **Voyage AI** API key
- Access to a **Grove** OpenAI-compatible endpoint (base URL + API key)

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then edit .env with your credentials
```

Environment variables (see `.env.example`):

- `MONGODB_URI`, `MONGODB_DB`, `MONGODB_COLLECTION`, `ATLAS_VECTOR_INDEX`, `ATLAS_TEXT_INDEX`
- `VOYAGE_API_KEY`, `VOYAGE_EMBED_MODEL`, `VOYAGE_RERANK_MODEL`
- `GROVE_API_KEY`, `GROVE_BASE_URL`, `GROVE_MODEL`, `GROVE_API_KEY_HEADER`

Grove sits behind an Azure API Management gateway, so the LLM client sends the
key via the `api-key` header (`GROVE_API_KEY_HEADER`, default `api-key`) in
addition to the standard bearer token. Override `GROVE_API_KEY_HEADER` only if
your gateway expects a different header (e.g. `Authorization` or
`Ocp-Apim-Subscription-Key`).

## Run

1. (Optional) Generate a larger knowledge base so retrieval/reranking runs at
   scale. This keeps the curated demo docs and appends synthetic ones:

   ```bash
   python generate_data.py                          # +5000 docs -> data/documents_5k.json
   python generate_data.py --count 10000 --out data/documents_10k.json
   ```

2. Ingest the knowledge base (embeds docs in batches, loads Atlas, builds the
   vector **and** BM25 text indexes used for hybrid retrieval):

   ```bash
   python ingest.py                          # uses the curated data/documents.json
   python ingest.py --data data/documents_5k.json   # use the large dataset
   DATA_FILE=data/documents_5k.json python ingest.py   # same, via env var
   ```

   Embeddings are requested in batches of 128 and documents are inserted in
   chunks of 500, so ingestion scales to thousands of documents.

3. Run the scripted demo (both scenarios):

   ```bash
   python demo.py
   ```

   Or try your own query:

   ```bash
   python demo.py --query "What is the return window?"
   python demo.py --query "How do I recharge it?" \
                  --instruction "The customer means the solar lantern."
   ```

   CLI options for `demo.py`:

   | Flag              | Default | Purpose                                         |
   | ----------------- | ------- | ----------------------------------------------- |
   | `--query`         | —       | Run a custom query instead of the scenarios     |
   | `--instruction`   | —       | Natural-language instruction for `rerank-2.5`   |
   | `--first-stage-k` | `10`    | Candidates retrieved by the first stage         |
   | `--top-k`         | `3`     | Contexts kept (after reranking) for the LLM     |
   | `--retrieval`     | `vector`| First-stage mode: `text`, `vector`, or `hybrid` (vector + BM25 via RRF) |

   On the large dataset, raise `--first-stage-k` (e.g. `50`) so the reranker has
   more near-duplicate candidates to sort through, and try hybrid retrieval:

   ```bash
   python demo.py --query "What is the return window?" --first-stage-k 50
   python demo.py --query "What is the return window?" --retrieval hybrid
   ```

## Evaluation

`eval.py` quantifies retrieval quality (no LLM calls) over a labeled query set
(`data/eval_queries.json`, gold document ids). It reports **Recall@5**,
**NDCG@10**, and **MRR** for `vector`, `hybrid`, `vector+rerank`, and
`hybrid+rerank`, plus a separate instruction-following comparison.

```bash
python eval.py                     # first_stage_k=20 by default
python eval.py --first-stage-k 50
```

On the small curated corpus, unambiguous queries are already saturated
(vector ≈ 1.0), so reranking shows its lift most clearly on the
**instruction-following** queries, where the natural-language instruction lifts
NDCG@10 / MRR substantially over the same query without it.

## Web UI

`app.py` is a Streamlit app that runs all three first-stage retrievers
side by side — **text only (BM25)**, **vector only**, and **hybrid (RRF)** — in
three columns. A single sidebar toggle enables Voyage `rerank-2.5` for all three
at once, with an optional instruction box and `k` / `top_k` controls. LLM answer
generation can be turned off to compare retrieval only.

```bash
streamlit run app.py
```

Each column shows the (optionally reranked) contexts with their scores and, when
enabled, the grounded LLM answer.

## What to look for

- **Scenario 1** prints the top contexts *without* the reranker (raw vector
  order, where shipping-time / warranty distractors creep in) and *with*
  `rerank-2.5` (the 30-day returns policy rises to the top), then shows how the
  final LLM answer improves.
- **Scenario 2** runs the same ambiguous query twice — once without and once
  with an instruction — to show `rerank-2.5` reorder results based on intent.

## Files

| File                  | Purpose                                            |
| --------------------- | -------------------------------------------------- |
| `config.py`           | Env loading + Mongo / Voyage / Grove client factories |
| `data/documents.json` | Sample knowledge base (with intentional distractors) |
| `generate_data.py`    | Generate a large synthetic dataset for scale testing |
| `ingest.py`           | Embed + load documents and create the vector + text indexes |
| `rag.py`              | Vector / hybrid (BM25+RRF) search, reranking, generation |
| `demo.py`             | Side-by-side comparison CLI                         |
| `app.py`              | Streamlit UI: text / vector / hybrid columns + rerank toggle |
| `eval.py`             | Retrieval evaluation harness (Recall@5 / NDCG@10 / MRR) |
| `data/eval_queries.json` | Labeled query set with gold document ids        |
