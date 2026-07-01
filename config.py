"""Central configuration and client factories for the reranker RAG demo.

Loads settings from environment variables (see .env.example) and exposes
lazily-constructed clients for MongoDB Atlas, Voyage AI, and the Grove
(OpenAI-compatible) LLM gateway.
"""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value or value.startswith("<"):
        raise RuntimeError(
            f"Environment variable {name} is not set. Copy .env.example to .env "
            f"and fill in your credentials."
        )
    return value


# --- MongoDB Atlas ---
MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_DB = os.getenv("MONGODB_DB", "reranker_demo")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "knowledge_base")
ATLAS_VECTOR_INDEX = os.getenv("ATLAS_VECTOR_INDEX", "vector_index")
ATLAS_TEXT_INDEX = os.getenv("ATLAS_TEXT_INDEX", "text_index")

# --- Voyage AI ---
# VOYAGE_EMBED_MODEL embeds the *document* corpus. Default is the Voyage 4 flagship
# voyage-4-large (MoE, top retrieval accuracy); voyage-4 / voyage-4-lite /
# voyage-4-nano are lighter members of the same family. Changing it requires a
# re-ingest (documents must be re-embedded).
VOYAGE_EMBED_MODEL = os.getenv("VOYAGE_EMBED_MODEL", "voyage-4-large")
# VOYAGE_QUERY_MODEL embeds queries at serving time. The Voyage 4 family shares one
# embedding space, so a smaller/cheaper family member (e.g. voyage-4 or voyage-4-lite)
# can query a voyage-4-large corpus -- "asymmetric retrieval": accurate document
# vectors (a one-time cost) with a cheap/fast query model. Defaults to
# VOYAGE_EMBED_MODEL (symmetric). Only mix models within the SAME shared space (all
# Voyage 4); pairing voyage-context-3 with a voyage-4* corpus does NOT share a space
# and breaks retrieval.
VOYAGE_QUERY_MODEL = os.getenv("VOYAGE_QUERY_MODEL", VOYAGE_EMBED_MODEL)
VOYAGE_RERANK_MODEL = os.getenv("VOYAGE_RERANK_MODEL", "rerank-2.5")
# Voyage 4 (and voyage-context-3) support flexible output dimensions; set
# EMBED_DIMENSIONS to 256, 512, 1024 (default), or 2048 to trade recall for
# storage/latency. Must match the numDimensions in the Atlas vector index, so a
# change here requires a re-ingest with --reindex.
EMBED_DIMENSIONS = int(os.getenv("EMBED_DIMENSIONS", "1024"))
# Atlas automatic vector quantization: "none" (default), "scalar" (int8), or
# "binary". Atlas stores compressed vectors and rescores with the full-fidelity
# copy, cutting memory/latency at scale. Opt in via VECTOR_QUANTIZATION; the
# stored embeddings stay float, so only the index definition changes (--reindex).
VECTOR_QUANTIZATION = os.getenv("VECTOR_QUANTIZATION", "none").lower()
# Contextual mode: set VOYAGE_EMBED_MODEL=voyage-context-3 to embed each chunk
# with awareness of its whole parent document. Same dimensions, so the Atlas index
# is unchanged; best for long, multi-chunk docs (e.g. the --source-dir path).
VOYAGE_CONTEXTUAL = VOYAGE_EMBED_MODEL.startswith("voyage-context")
# The query side may use a different model (asymmetric retrieval), so track its
# contextual flag independently for embed_query.
VOYAGE_QUERY_CONTEXTUAL = VOYAGE_QUERY_MODEL.startswith("voyage-context")

# --- Grove (OpenAI-compatible) ---
GROVE_BASE_URL = os.getenv("GROVE_BASE_URL", "")
GROVE_MODEL = os.getenv("GROVE_MODEL", "gpt-4o")
# Grove sits behind an Azure API Management gateway that authenticates via the
# Azure OpenAI 'api-key' header rather than the OpenAI SDK's Authorization header.
GROVE_API_KEY_HEADER = os.getenv("GROVE_API_KEY_HEADER", "api-key")


@lru_cache(maxsize=1)
def get_collection():
    """Return the MongoDB collection used as the knowledge base."""
    from pymongo import MongoClient

    client = MongoClient(_require("MONGODB_URI"))
    return client[MONGODB_DB][MONGODB_COLLECTION]


@lru_cache(maxsize=1)
def get_voyage_client():
    """Return an authenticated Voyage AI client."""
    import voyageai

    return voyageai.Client(api_key=_require("VOYAGE_API_KEY"))


@lru_cache(maxsize=1)
def get_llm_client():
    """Return an OpenAI client pointed at the Grove gateway.

    The API key is sent both as the standard bearer token and via the gateway's
    api-key header (GROVE_API_KEY_HEADER) for Azure APIM/OpenAI compatibility.
    """
    from openai import OpenAI

    key = _require("GROVE_API_KEY")
    return OpenAI(
        api_key=key,
        base_url=_require("GROVE_BASE_URL"),
        default_headers={GROVE_API_KEY_HEADER: key},
    )
