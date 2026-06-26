"""Ingest the demo knowledge base into MongoDB Atlas.

Steps:
1. Read documents from a JSON corpus or a folder of raw .md/.txt/.pdf files.
2. Split each document into overlapping chunks (carrying a doc_id back-reference).
3. Embed each chunk with Voyage AI (voyage-4, or voyage-context-3 in
   contextual mode, where chunks are embedded with parent-document context).
4. Replace the collection contents with the embedded chunks.
5. Create the Atlas Vector Search index if it does not already exist.

Run once before demo.py:
    python ingest.py                          # uses data/documents.json
    python ingest.py --data data/documents_5k.json   # large dataset
    python ingest.py --source-dir docs/       # ingest raw .md/.txt/.pdf files
    python ingest.py --reindex                # drop + recreate the search indexes
    python ingest.py --chunk-size 200 --chunk-overlap 40   # tune chunking
"""
import argparse
import json
import os
import re
import time

import config

DEFAULT_DATA = os.path.join(os.path.dirname(__file__), "data", "documents.json")
EMBED_BATCH = 128   # Voyage batch limit per embed request
CONTEXT_DOC_BATCH = 64  # parent documents per contextualized_embed request
INSERT_BATCH = 500  # documents per write batch
CHUNK_SIZE = 200    # words per chunk (0 disables chunking)
CHUNK_OVERLAP = 40  # words shared between consecutive chunks

# Resilience: cap the estimated tokens per embed request (long contextual docs
# can blow the request limit) and retry transient API failures with backoff.
TOKEN_BUDGET = 100_000   # approx tokens per embed request (~4 chars/token)
MAX_RETRIES = 5
INITIAL_BACKOFF = 1.0    # seconds, doubled on each retry

# Raw-file ingestion (--source-dir). Files don't carry structured metadata, so
# supplier/region/version come from these defaults (overridable on the CLI) and
# doc_type is derived from the containing folder name.
SOURCE_EXTENSIONS = (".md", ".txt", ".pdf")
DEFAULT_SUPPLIER = "Atlas Industrial Supply"
DEFAULT_REGION = "global"
DEFAULT_VERSION = "unversioned"


def load_documents(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _doc_id_from_path(rel_path):
    """Stable, readable id from a file path relative to the source root."""
    stem, _ext = os.path.splitext(rel_path)
    parts = re.split(r"[\\/]+", stem)
    cleaned = [re.sub(r"[^A-Za-z0-9._-]+", "_", p).strip("_") for p in parts if p]
    return "/".join(p for p in cleaned if p).lower()


def _humanize(stem):
    return re.sub(r"[_-]+", " ", stem).strip().title()


def _extract_title(text, fallback):
    """First Markdown ``# H1`` heading if present, else a humanized filename."""
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            return line[2:].strip()
        break
    return fallback


def _read_pdf(path):
    """Extract text from a PDF using pypdf (imported lazily so .md/.txt work without it)."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise SystemExit(
            "Reading PDF sources requires 'pypdf'. Install it with "
            "`pip install pypdf` (or `pip install -r requirements.txt`)."
        ) from exc
    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def load_source_dir(root, supplier=DEFAULT_SUPPLIER, region=DEFAULT_REGION,
                    version=DEFAULT_VERSION):
    """Walk a folder of .md/.txt/.pdf files into the document model.

    ``id`` is the path relative to ``root`` (sans extension); ``title`` is the
    first Markdown H1 or a humanized filename; ``doc_type`` is the immediate
    parent folder name (``document`` when a file sits directly in ``root``);
    supplier/region/version come from the given defaults. Empty files are skipped.
    """
    root = os.path.abspath(root)
    docs = []
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            ext = os.path.splitext(name)[1].lower()
            if ext not in SOURCE_EXTENSIONS:
                continue
            full = os.path.join(dirpath, name)
            if ext == ".pdf":
                text = _read_pdf(full)
            else:
                with open(full, "r", encoding="utf-8") as fh:
                    text = fh.read()
            if not (text or "").strip():
                continue
            rel = os.path.relpath(full, root)
            doc_type = "document" if os.path.abspath(dirpath) == root \
                else os.path.basename(dirpath)
            docs.append({
                "id": _doc_id_from_path(rel),
                "title": _extract_title(text, _humanize(os.path.splitext(name)[0])),
                "text": text,
                "metadata": {
                    "supplier": supplier,
                    "region": region,
                    "version": version,
                    "doc_type": doc_type,
                },
            })
    return docs


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping word windows.

    Documents at or under ``size`` words become a single chunk, so the short
    curated docs are left whole while genuinely long docs are split.
    """
    words = (text or "").split()
    if size <= 0 or len(words) <= size:
        stripped = (text or "").strip()
        return [stripped] if stripped else []
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + size >= len(words):
            break
    return chunks


def chunk_documents(docs, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Expand each document into chunk records that keep a doc_id back-reference.

    A single-chunk document keeps its original id (so curated demo ids and gold
    eval ids are stable); multi-chunk documents get ``<id>#<n>`` chunk ids.
    """
    chunked = []
    for doc in docs:
        pieces = chunk_text(doc.get("text", ""), size, overlap)
        multi = len(pieces) > 1
        for i, piece in enumerate(pieces):
            chunked.append({
                "id": f"{doc['id']}#{i}" if multi else doc["id"],
                "doc_id": doc["id"],
                "chunk_index": i,
                "title": doc.get("title", ""),
                "text": piece,
                "metadata": doc.get("metadata", {}),
            })
    return chunked


def _group_by_doc(docs):
    """Group chunk dicts by parent doc_id, preserving document and chunk order."""
    groups = []
    index = {}
    for d in docs:
        key = d.get("doc_id", d["id"])
        if key not in index:
            index[key] = len(groups)
            groups.append([])
        groups[index[key]].append(d)
    return groups


def _estimate_tokens(text):
    """Rough token estimate (~4 chars/token) used only for batch budgeting."""
    return len(text or "") // 4 + 1


def _embed_text(chunk):
    """Embedding input for a chunk: title prepended to text when present.

    Shared by the standard and contextual paths so a chunk is embedded from the
    same text regardless of model (title carries signal and must not be dropped).
    """
    title = (chunk.get("title") or "").strip()
    text = chunk.get("text", "")
    return f"{title}\n{text}" if title else text


def _batch_by_budget(items, sizer, max_count, max_tokens):
    """Yield batches bounded by both an item count and an estimated-token budget.

    An item whose own estimate exceeds ``max_tokens`` is emitted alone (it can't
    be split here), keeping each request under the API limit on long documents.
    """
    batch, tokens = [], 0
    for item in items:
        size = sizer(item)
        if batch and (len(batch) >= max_count or tokens + size > max_tokens):
            yield batch
            batch, tokens = [], 0
        batch.append(item)
        tokens += size
    if batch:
        yield batch


def _with_retries(label, fn, *args, **kwargs):
    """Call ``fn`` with exponential backoff so a transient API blip doesn't abort
    a long ingest. Re-raises after ``MAX_RETRIES`` attempts."""
    backoff = INITIAL_BACKOFF
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # broad: Voyage/network errors vary by transport
            if attempt == MAX_RETRIES:
                raise
            print(f"  {label} failed (attempt {attempt}/{MAX_RETRIES}): "
                  f"{type(exc).__name__}; retrying in {backoff:.1f}s")
            time.sleep(backoff)
            backoff *= 2


def _embed_contextual(vo, docs):
    """Embed chunks with a voyage-context model, grouped by parent document.

    Each document's chunks are sent together so every chunk vector also encodes
    global document context; vectors are scattered back in chunk order. Batches
    are token-budgeted (whole documents are never split) and retried on failure.
    """
    groups = _group_by_doc(docs)
    done = 0
    for batch in _batch_by_budget(
        groups, lambda g: sum(_estimate_tokens(_embed_text(c)) for c in g),
        CONTEXT_DOC_BATCH, TOKEN_BUDGET,
    ):
        inputs = [[_embed_text(c) for c in group] for group in batch]
        result = _with_retries(
            "contextual embed", vo.contextualized_embed, inputs,
            model=config.VOYAGE_EMBED_MODEL, input_type="document",
            output_dimension=config.EMBED_DIMENSIONS)
        for group, res in zip(batch, result.results):
            for chunk, vector in zip(group, res.embeddings):
                chunk["embedding"] = vector
        done += sum(len(g) for g in batch)
        print(f"  embedded {done}/{len(docs)} (contextual)")
    return docs


def embed_documents(docs):
    """Attach a Voyage embedding to each document, batching to respect API limits."""
    vo = config.get_voyage_client()
    if config.VOYAGE_CONTEXTUAL:
        return _embed_contextual(vo, docs)
    pairs = [(d, _embed_text(d)) for d in docs]
    done = 0
    for batch in _batch_by_budget(
        pairs, lambda p: _estimate_tokens(p[1]), EMBED_BATCH, TOKEN_BUDGET
    ):
        texts = [text for _doc, text in batch]
        result = _with_retries(
            "embed", vo.embed, texts,
            model=config.VOYAGE_EMBED_MODEL, input_type="document",
            output_dimension=config.EMBED_DIMENSIONS)
        for (doc, _text), vector in zip(batch, result.embeddings):
            doc["embedding"] = vector
        done += len(batch)
        print(f"  embedded {done}/{len(docs)}")
    return docs


def store_documents(docs, replace=False):
    """Write embedded chunks to Atlas.

    Default is non-destructive and resumable: only the parent ``doc_id``s in this
    run are deleted and re-inserted, so re-running after a failure (or ingesting
    additional sources) leaves unrelated documents intact and never empties the
    collection mid-run. Pass ``replace=True`` to clear the whole collection first
    (use when switching to a different corpus).
    """
    from pymongo import InsertOne

    collection = config.get_collection()
    if replace:
        collection.delete_many({})
    else:
        doc_ids = sorted({d.get("doc_id", d["id"]) for d in docs})
        if doc_ids:
            collection.delete_many({"doc_id": {"$in": doc_ids}})
    for start in range(0, len(docs), INSERT_BATCH):
        ops = [InsertOne(d) for d in docs[start:start + INSERT_BATCH]]
        collection.bulk_write(ops, ordered=False)
    verb = "Replaced collection with" if replace else "Stored"
    print(f"{verb} {len(docs)} chunks in "
          f"{config.MONGODB_DB}.{config.MONGODB_COLLECTION}.")


def vector_index_definition():
    """Atlas Vector Search index definition for the embedding field.

    Reflects the configured dimensions and, when ``VECTOR_QUANTIZATION`` is
    ``scalar`` or ``binary``, opts the index into Atlas automatic quantization
    (compressed storage + full-fidelity rescoring). Metadata fields stay
    filterable so the dense arm can pre-filter.
    """
    vector_field = {
        "type": "vector",
        "path": "embedding",
        "numDimensions": config.EMBED_DIMENSIONS,
        "similarity": "cosine",
    }
    if config.VECTOR_QUANTIZATION in ("scalar", "binary"):
        vector_field["quantization"] = config.VECTOR_QUANTIZATION
    return {
        "fields": [
            vector_field,
            # Metadata pre-filter fields (supplier/region/version/doc_type).
            {"type": "filter", "path": "metadata.supplier"},
            {"type": "filter", "path": "metadata.region"},
            {"type": "filter", "path": "metadata.version"},
            {"type": "filter", "path": "metadata.doc_type"},
        ]
    }


def ensure_indexes(reindex: bool = False):
    """Create the vector and text search indexes if missing, then wait for them.

    With ``reindex=True`` any existing demo index is dropped first and recreated,
    so definition changes (e.g. new metadata filter fields) take effect.
    """
    from pymongo.operations import SearchIndexModel

    collection = config.get_collection()
    existing = {ix["name"] for ix in collection.list_search_indexes()}

    if reindex:
        for name in (config.ATLAS_VECTOR_INDEX, config.ATLAS_TEXT_INDEX):
            if name in existing:
                collection.drop_search_index(name)
                print(f"Dropping index '{name}' for rebuild...")
                _wait_until_gone(name)
        existing = {ix["name"] for ix in collection.list_search_indexes()}

    vector_model = SearchIndexModel(
        definition=vector_index_definition(),
        name=config.ATLAS_VECTOR_INDEX,
        type="vectorSearch",
    )
    # Lexical (BM25) index over the searchable text fields for hybrid retrieval.
    # Metadata is mapped as token fields so equals/in filters work.
    text_model = SearchIndexModel(
        definition={
            "mappings": {
                "dynamic": False,
                "fields": {
                    "title": {"type": "string"},
                    "text": {"type": "string"},
                    "metadata": {
                        "type": "document",
                        "fields": {
                            "supplier": {"type": "token"},
                            "region": {"type": "token"},
                            "version": {"type": "token"},
                            "doc_type": {"type": "token"},
                        },
                    },
                },
            }
        },
        name=config.ATLAS_TEXT_INDEX,
        type="search",
    )

    pending = []
    for model, name, label in (
        (vector_model, config.ATLAS_VECTOR_INDEX, "vector"),
        (text_model, config.ATLAS_TEXT_INDEX, "text"),
    ):
        if name in existing:
            print(f"{label} index '{name}' already exists.")
        else:
            collection.create_search_index(model=model)
            print(f"Creating {label} index '{name}' (this can take a minute)...")
            pending.append(name)
    for name in pending:
        _wait_until_queryable(name)


def _wait_until_queryable(name: str, timeout: int = 300):
    collection = config.get_collection()
    deadline = time.time() + timeout
    while time.time() < deadline:
        for ix in collection.list_search_indexes():
            if ix["name"] == name and ix.get("queryable"):
                print(f"Index '{name}' is ready.")
                return
        time.sleep(5)
    print(f"Timed out waiting for index '{name}'; it may still be building.")


def _wait_until_gone(name: str, timeout: int = 300):
    collection = config.get_collection()
    deadline = time.time() + timeout
    while time.time() < deadline:
        names = {ix["name"] for ix in collection.list_search_indexes()}
        if name not in names:
            print(f"Index '{name}' dropped.")
            return
        time.sleep(5)
    print(f"Timed out waiting for index '{name}' to drop; recreate may fail.")


def main():
    parser = argparse.ArgumentParser(description="Ingest the demo knowledge base")
    parser.add_argument("--data", default=os.getenv("DATA_FILE", DEFAULT_DATA),
                        help="Path to the documents JSON file")
    parser.add_argument("--source-dir",
                        help="Ingest raw .md/.txt/.pdf files from this folder "
                             "instead of a JSON corpus")
    parser.add_argument("--supplier", default=DEFAULT_SUPPLIER,
                        help="supplier metadata applied to --source-dir files")
    parser.add_argument("--region", default=DEFAULT_REGION,
                        help="region metadata applied to --source-dir files")
    parser.add_argument("--version", default=DEFAULT_VERSION,
                        help="version metadata applied to --source-dir files")
    parser.add_argument("--reindex", action="store_true",
                        help="Drop and recreate the search indexes (apply definition changes)")
    parser.add_argument("--replace", action="store_true",
                        help="Clear the whole collection first (use when switching "
                             "corpora; default upserts only this run's doc_ids)")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help="Words per chunk (0 disables chunking)")
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP,
                        help="Words shared between consecutive chunks")
    args = parser.parse_args()

    if args.source_dir:
        docs = load_source_dir(args.source_dir, args.supplier, args.region,
                               args.version)
        print(f"Loaded {len(docs)} documents from {args.source_dir} (.md/.txt/.pdf).")
    else:
        docs = load_documents(args.data)
        print(f"Loaded {len(docs)} documents from {args.data}.")
    chunks = chunk_documents(docs, args.chunk_size, args.chunk_overlap)
    print(f"Split into {len(chunks)} chunks "
          f"(size={args.chunk_size}, overlap={args.chunk_overlap}).")
    embed_documents(chunks)
    store_documents(chunks, replace=args.replace)
    ensure_indexes(reindex=args.reindex)
    print("Ingestion complete.")


if __name__ == "__main__":
    main()
