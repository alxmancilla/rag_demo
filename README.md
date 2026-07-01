# RAG Demo: MongoDB Atlas Vector Search + Voyage AI Reranker

An end-to-end **two-stage RAG** prototype that pairs **MongoDB Atlas** retrieval
(vector, BM25, or hybrid) with Voyage AI's **`rerank-2.5`**
([announcement](https://blog.voyageai.com/2025/08/11/rerank-2-5)) and a
source-cited LLM answer:

```
raw docs → chunk → embed → Atlas retrieve (text / vector / hybrid)
         → metadata filter → Voyage rerank-2.5 → cited LLM answer (Grove)
```

It is built to make one thing obvious — **where a cross-encoder reranker improves
on first-stage retrieval** — along the two axes from the Voyage blog post:

1. **Retrieval accuracy** — the reranker rescues the truly relevant document when
   first-stage search ranks near-duplicate distractors higher.
2. **Instruction-following** — `rerank-2.5` steers relevance from a
   natural-language instruction appended to the query, resolving ambiguity.

## Features

- **Three first-stage retrievers** — vector (`$vectorSearch`), lexical BM25
  (`$search`), and **hybrid** via Atlas's native **`$rankFusion`** stage
  (server-side Reciprocal Rank Fusion in a single aggregation, each arm
  overfetching a deeper candidate pool before fusion).
- **Second-stage reranking** with Voyage `rerank-2.5`, including optional
  instruction-following.
- **Metadata pre-filtering** (`supplier` / `region` / `version` / `doc_type`),
  applied inside Atlas via the `$vectorSearch` `filter` and `$search`
  `compound.filter`.
- **Ingestion from a JSON corpus or raw files** — `.md` / `.txt` / `.pdf`
  (PDF text via `pypdf`) — with a configurable word-window **chunker** that keeps
  a `doc_id` back-reference on every chunk.
- **Voyage 4 embeddings** (default `voyage-4-large`, the flagship MoE model) with
  **flexible output dimensions** (`256` / `512` / `1024` / `2048` via
  `EMBED_DIMENSIONS`) and optional **Atlas vector quantization**
  (`scalar`/`binary` via `VECTOR_QUANTIZATION`) for a storage/latency vs. recall
  trade-off. The Voyage 4 family shares one embedding space, so you can embed the
  corpus with `voyage-4-large` and query with a cheaper member (e.g. `voyage-4-lite`
  via `VOYAGE_QUERY_MODEL`) — **asymmetric retrieval**. Plus an optional
  **contextualized-chunk mode** (`voyage-context-3`): set
  `VOYAGE_EMBED_MODEL=voyage-context-3` to embed each chunk with awareness of its
  parent document — most useful on long, multi-chunk files from `--source-dir`.
- **Resilient ingestion** — token-budgeted embed batches and exponential-backoff
  retries on transient API failures, with a non-destructive, resumable write path
  (only the run's `doc_id`s are replaced; the collection is never emptied mid-run).
- **Source-cited answers** — the LLM emits `[n]` markers that map to the numbered
  contexts shown in both the CLI and the UI.
- **Evaluation harness** (Recall@5 / NDCG@10 / MRR over a labeled query set) and a
  Streamlit **web UI** that runs all three retrievers side by side.

## Sample corpus

The bundled corpus is a **B2B industrial-distribution / supply-chain** knowledge
base (Atlas Industrial Supply): procurement and logistics policies, warranty and
quality docs, and product spec sheets, each tagged with `supplier`, `region`,
`version`, and `doc_type` metadata. It is seeded with deliberate near-duplicate
distractors and one genuinely ambiguous product pair — a Summit S2 impact wrench
and angle grinder that share a battery platform — so the reranker's two benefits
are easy to see. A synthetic generator can expand it to thousands of documents
for scale testing. Curated docs are short, so they stay single-chunk; chunking
activates for longer or synthetic documents.

## Scope

This is a compact **demonstration prototype**, not a production system. It favors
clarity over hardening: a single Atlas collection, a simple word-window chunker,
largely synthetic data, and no authentication, access control, caching, or
scoring of generation quality. Use it to understand the two-stage RAG pattern
(Atlas retrieval + Voyage reranking) and the reranker's lift, then adapt the
pieces for your own stack.

## Architecture

| Stage            | Technology                                  |
| ---------------- | ------------------------------------------- |
| Source loading   | JSON corpus or raw `.md` / `.txt` / `.pdf` files (PDF via `pypdf`) |
| Chunking         | Word-window splitter at ingest (configurable size/overlap; keeps `doc_id`) |
| Embeddings       | Voyage 4 family (default `voyage-4-large`; flexible `256`/`512`/`1024`/`2048` dims; shared-space **asymmetric retrieval** via `VOYAGE_QUERY_MODEL`; optional `voyage-context-3` contextualized-chunk mode), optional Atlas `scalar`/`binary` quantization |
| First-stage search | Atlas Vector Search (`$vectorSearch`) and/or BM25 (`$search`); hybrid fuses both via native **`$rankFusion`** (server-side RRF) |
| Filtering        | Optional metadata pre-filter (`supplier` / `region` / `version` / `doc_type`) |
| Reranking        | Voyage `rerank-2.5`                         |
| Generation (LLM) | OpenAI via the **Grove** gateway (Azure APIM, authenticated with an `api-key` header; configurable `base_url`); answers cite sources as `[n]` |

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
- `VOYAGE_API_KEY`, `VOYAGE_EMBED_MODEL`, `VOYAGE_QUERY_MODEL`, `VOYAGE_RERANK_MODEL`, `EMBED_DIMENSIONS`, `VECTOR_QUANTIZATION`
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

2. Ingest the knowledge base (chunks docs, embeds them in batches, loads Atlas,
   builds the vector **and** BM25 text indexes used for hybrid retrieval):

   ```bash
   python ingest.py                          # uses the curated data/documents.json
   python ingest.py --data data/documents_5k.json   # use the large dataset
   DATA_FILE=data/documents_5k.json python ingest.py   # same, via env var
   python ingest.py --source-dir docs/       # ingest raw .md/.txt/.pdf files
   python ingest.py --reindex                # drop + recreate the search indexes
   python ingest.py --replace                # clear the collection (switch corpora)
   python ingest.py --chunk-size 200 --chunk-overlap 40   # tune chunking
   ```

   You can ingest either the JSON corpus (`--data`, the default) **or** a folder
   of raw source files with `--source-dir`, which walks the directory for
   `.md` / `.txt` / `.pdf` files (PDF text is extracted via `pypdf`). Each file
   becomes one document: the `id` is its path relative to the folder, the title
   is the first Markdown `# H1` (or a humanized filename), and `doc_type` is the
   containing sub-folder name. Because raw files carry no structured metadata,
   `supplier` / `region` / `version` come from `--supplier` / `--region` /
   `--version` (defaults: `Atlas Industrial Supply` / `global` / `unversioned`).

   Either way, each document is split into overlapping word-window chunks
   (`--chunk-size` words, `--chunk-overlap` shared words; `--chunk-size 0`
   disables splitting). Embeddings are requested in **token-budgeted batches**
   (bounded by both a count and an estimated-token budget so long documents don't
   overflow a request) and transient API failures are retried with exponential
   backoff. Writes are **non-destructive and resumable**: only the run's `doc_id`s
   are replaced, so re-running after an interruption is safe and the collection is
   never emptied mid-run. Use `--replace` to clear the whole collection when
   switching to a different corpus.

   Existing indexes are skipped by name, so after changing an index definition
   (e.g. adding the metadata filter fields, or changing `EMBED_DIMENSIONS` /
   `VECTOR_QUANTIZATION`) re-run with `--reindex` to drop and rebuild the
   vector + text indexes.

   **Flexible dimensions & quantization (optional).** Voyage 4 models can emit
   vectors at `256` / `512` / `1024` (default) / `2048` dimensions — set
   `EMBED_DIMENSIONS` to trade recall for storage/latency. Independently, set
   `VECTOR_QUANTIZATION` to `scalar` (int8) or `binary` to have Atlas store a
   compressed index and rescore with the full-fidelity vectors. Both touch the
   index definition, so re-ingest with `--reindex` after changing either.

   **Asymmetric retrieval (optional).** The Voyage 4 family (`voyage-4-large`,
   `voyage-4`, `voyage-4-lite`, `voyage-4-nano`) shares a single embedding space,
   so query and document vectors are interchangeable across members. Embed the
   corpus once with the flagship `voyage-4-large` (a one-time accuracy cost) and
   embed queries with a cheaper model at serving time via `VOYAGE_QUERY_MODEL`:

   ```bash
   # in .env:  VOYAGE_EMBED_MODEL="voyage-4-large"   # documents (re-ingest once)
   #           VOYAGE_QUERY_MODEL="voyage-4-lite"     # queries (no re-ingest)
   ```

   Leave `VOYAGE_QUERY_MODEL` unset for symmetric retrieval (query model = document
   model). Only mix models within the **same** space (all Voyage 4); pairing
   `voyage-context-3` with a `voyage-4*` corpus does not share a space and breaks
   retrieval.

   **Contextualized chunk embeddings (optional).** By default chunks are embedded
   independently with the configured Voyage 4 model. To instead embed each chunk
   with awareness of its parent document — which helps most on long, multi-chunk
   files — set the embedding model to `voyage-context-3`:

   ```bash
   # in .env:  VOYAGE_EMBED_MODEL="voyage-context-3"
   python ingest.py --source-dir docs/        # re-embed with contextual model
   ```

   Ingestion automatically groups each document's chunks and sends them together
   so every chunk vector also encodes document-level context; the query side
   switches to the same model. Each chunk is embedded from its `title` + `text`
   (the same input the standard Voyage 4 path uses, so switching models never
   silently changes what gets embedded). Output honors `EMBED_DIMENSIONS` just like
   the Voyage 4 models, so the Atlas index is unchanged when the dimensions match.
   The model is what differs, so query and document vectors must come from the
   **same** embedding space — re-ingest the corpus whenever you flip
   `VOYAGE_EMBED_MODEL` between a `voyage-4*` model and `voyage-context-3`.
   (`voyage-context-3` is not part of the Voyage 4 shared space, so it cannot be
   mixed via `VOYAGE_QUERY_MODEL`.)

3. Run the scripted demo (both scenarios):

   ```bash
   python demo.py
   ```

   Or try your own query:

   ```bash
   python demo.py --query "What are your payment terms?"
   python demo.py --query "How do I recharge it?" \
                  --instruction "The customer means the Summit S2 impact wrench, not the grinder."
   python demo.py --query "What are your payment terms?" \
                  --filter region=US --filter doc_type=policy
   ```

   CLI options for `demo.py`:

   | Flag              | Default | Purpose                                         |
   | ----------------- | ------- | ----------------------------------------------- |
   | `--query`         | —       | Run a custom query instead of the scenarios     |
   | `--instruction`   | —       | Natural-language instruction for `rerank-2.5`   |
   | `--first-stage-k` | `10`    | Candidates retrieved by the first stage         |
   | `--top-k`         | `3`     | Contexts kept (after reranking) for the LLM     |
   | `--retrieval`     | `vector`| First-stage mode: `text`, `vector`, or `hybrid` (vector + BM25 via native `$rankFusion`) |
   | `--filter`        | —       | Metadata pre-filter `FIELD=VALUE` (repeatable; `supplier`/`region`/`version`/`doc_type`) |

   On the large dataset, raise `--first-stage-k` (e.g. `50`) so the reranker has
   more near-duplicate candidates to sort through, and try hybrid retrieval:

   ```bash
   python demo.py --query "What are your payment terms?" --first-stage-k 50
   python demo.py --query "What are your payment terms?" --retrieval hybrid
   ```

## Evaluation

`eval.py` quantifies retrieval quality (no LLM calls) over a labeled query set
(`data/eval_queries.json`, gold document ids). It reports **Recall@5**,
**NDCG@10**, and **MRR** for `vector`, `hybrid`, `vector+rerank`, and
`hybrid+rerank`, plus a separate instruction-following comparison. Retrieval
returns chunks, so ranked chunks are collapsed to their parent `doc_id` (first
occurrence wins) before scoring against the document-level gold ids.

```bash
python eval.py                     # first_stage_k=20 by default
python eval.py --first-stage-k 50
```

On the small curated corpus, unambiguous queries are already saturated
(vector ≈ 1.0), so reranking shows its lift most clearly on the
**instruction-following** queries, where the natural-language instruction lifts
NDCG@10 / MRR substantially over the same query without it.

## Tests

`test_rag.py` is a unit-test suite (51 tests) that exercises the pure logic
without needing Atlas credentials or network access: RRF fusion, the native
`$rankFusion` pipeline builder (arm overfetch, filter push-down, fused-score
projection), the metadata-filter builders (`$vectorSearch` `filter` and `$search`
`compound.filter`), the instruction helper, the word-window chunker, the raw-file
loader (id / title / `doc_type` derivation), the contextual-embedding grouping /
scatter (with the title-inclusive input shared by both embed paths), the
vector-index definition (flexible dims + quantization), token-budget
batching and retry/backoff, the `demo.py` `--filter` parser, rerank guards, and
the evaluation metrics (Recall@5 / NDCG@10 / MRR, including chunk→`doc_id` collapsing).

```bash
python -m unittest test_rag -v
```

## Web UI

`app.py` is a Streamlit app that runs all three first-stage retrievers
side by side — **text only (BM25)**, **vector only**, and **hybrid
(`$rankFusion`)** — in three columns. A single sidebar toggle enables Voyage `rerank-2.5` for all three
at once, with an optional instruction box and `k` / `top_k` controls. The sidebar
also exposes **metadata filters** (`doc_type`, `region`, `supplier`, `version`)
that pre-filter retrieval inside Atlas — the dropdown values are read from the
active collection, so they always match the corpus that is actually indexed —
and LLM answer generation can be turned off to compare retrieval only.

```bash
streamlit run app.py
```

Each column shows the (optionally reranked) contexts with their scores and source
metadata, the cited `[n]` markers, and, when enabled, the grounded LLM answer.

## What to look for

- **Scenario 1** prints the top contexts *without* the reranker (raw vector
  order, where lead-time / freight-claim / RMA-window distractors creep in) and
  *with* `rerank-2.5` (the receiving-and-inspection window rises to the top),
  then shows how the final LLM answer improves.
- **Scenario 2** runs the same ambiguous query ("How do I recharge it?") twice —
  once without and once with an instruction naming the Summit S2 impact wrench —
  to show `rerank-2.5` reorder results based on intent.

## Files

| File                  | Purpose                                            |
| --------------------- | -------------------------------------------------- |
| `config.py`           | Env loading + Mongo / Voyage / Grove client factories |
| `data/documents.json` | Supply-chain knowledge base + metadata (with intentional distractors) |
| `generate_data.py`    | Generate a large synthetic industrial-component dataset for scale testing |
| `ingest.py`           | Load (JSON or raw `.md`/`.txt`/`.pdf` via `--source-dir`) + chunk + embed + index (`--reindex` to rebuild) |
| `rag.py`              | Vector / hybrid (BM25+RRF) search, metadata filtering, reranking, cited generation |
| `demo.py`             | Side-by-side comparison CLI                         |
| `app.py`              | Streamlit UI: text / vector / hybrid columns + rerank toggle + metadata filters |
| `eval.py`             | Retrieval evaluation harness (Recall@5 / NDCG@10 / MRR) |
| `test_rag.py`         | Unit tests for RRF, filters, chunking, and eval metrics (no network) |
| `data/eval_queries.json` | Labeled query set with gold document ids        |
