"""Ingest the demo knowledge base into MongoDB Atlas.

Steps:
1. Read data/documents.json.
2. Embed each document with Voyage AI (voyage-3.5).
3. Replace the collection contents with the embedded documents.
4. Create the Atlas Vector Search index if it does not already exist.

Run once before demo.py:
    python ingest.py                          # uses data/documents.json
    python ingest.py --data data/documents_5k.json   # large dataset
"""
import argparse
import json
import os
import time

import config

DEFAULT_DATA = os.path.join(os.path.dirname(__file__), "data", "documents.json")
EMBED_BATCH = 128   # Voyage batch limit per embed request
INSERT_BATCH = 500  # documents per insert_many chunk


def load_documents(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def embed_documents(docs):
    """Attach a Voyage embedding to each document, batching to respect API limits."""
    vo = config.get_voyage_client()
    texts = [f"{d['title']}\n{d['text']}" for d in docs]
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        result = vo.embed(batch, model=config.VOYAGE_EMBED_MODEL, input_type="document")
        for doc, vector in zip(docs[start:start + EMBED_BATCH], result.embeddings):
            doc["embedding"] = vector
        print(f"  embedded {min(start + EMBED_BATCH, len(texts))}/{len(texts)}")
    return docs


def store_documents(docs):
    collection = config.get_collection()
    collection.delete_many({})
    for start in range(0, len(docs), INSERT_BATCH):
        collection.insert_many(docs[start:start + INSERT_BATCH])
    print(f"Inserted {len(docs)} documents into "
          f"{config.MONGODB_DB}.{config.MONGODB_COLLECTION}.")


def ensure_indexes():
    """Create the vector and text search indexes if missing, then wait for them."""
    from pymongo.operations import SearchIndexModel

    collection = config.get_collection()
    existing = {ix["name"] for ix in collection.list_search_indexes()}

    vector_model = SearchIndexModel(
        definition={
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": config.EMBED_DIMENSIONS,
                    "similarity": "cosine",
                }
            ]
        },
        name=config.ATLAS_VECTOR_INDEX,
        type="vectorSearch",
    )
    # Lexical (BM25) index over the searchable text fields for hybrid retrieval.
    text_model = SearchIndexModel(
        definition={
            "mappings": {
                "dynamic": False,
                "fields": {
                    "title": {"type": "string"},
                    "text": {"type": "string"},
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


def main():
    parser = argparse.ArgumentParser(description="Ingest the demo knowledge base")
    parser.add_argument("--data", default=os.getenv("DATA_FILE", DEFAULT_DATA),
                        help="Path to the documents JSON file")
    args = parser.parse_args()

    docs = load_documents(args.data)
    print(f"Loaded {len(docs)} documents from {args.data}.")
    embed_documents(docs)
    store_documents(docs)
    ensure_indexes()
    print("Ingestion complete.")


if __name__ == "__main__":
    main()
