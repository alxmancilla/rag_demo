# Shared matrix of embedding/index variants to compare.
#
# Format per line: "name dims quant model [query_model]"
#   name        -> suffix for the collection + indexes (kb_<name>, vidx_<name>, tidx_<name>)
#   dims        -> EMBED_DIMENSIONS (256 / 512 / 1024 / 2048; Voyage 4 supports all)
#   quant       -> VECTOR_QUANTIZATION (none / scalar / binary)
#   model       -> VOYAGE_EMBED_MODEL, embeds the documents (e.g. voyage-4-large / voyage-4)
#   query_model -> VOYAGE_QUERY_MODEL, embeds the queries (optional). Omit for
#                  symmetric retrieval (query model = document model); set a cheaper
#                  same-family model (e.g. voyage-4-lite) to test asymmetric retrieval
#                  against a voyage-4-large corpus.
#
# Edit this list to add/remove configurations. On shared Atlas tiers the total
# number of Search indexes is capped (e.g. M0 allows only a few), and each
# variant creates two (vector + text) -- trim the list or lower MAX_PARALLEL there.
VARIANTS=(
  "f1024_none   1024 none   voyage-4-large"
  "f512_none    512  none   voyage-4-large"
  "f256_none    256  none   voyage-4-large"
  "f1024_scalar 1024 scalar voyage-4-large"
  "f1024_binary 1024 binary voyage-4-large"
  # Asymmetric retrieval: voyage-4-large corpus queried with a cheaper family model.
  # "asym_large_lite 1024 none voyage-4-large voyage-4-lite"
  # "asym_large_v4   1024 none voyage-4-large voyage-4"
  # "ctx1024_none 1024 none   voyage-context-3"   # contextual mode (re-embeds)
)
