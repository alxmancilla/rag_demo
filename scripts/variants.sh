# Shared matrix of embedding/index variants to compare.
#
# Format per line: "name dims quant model"
#   name  -> suffix for the collection + indexes (kb_<name>, vidx_<name>, tidx_<name>)
#   dims  -> EMBED_DIMENSIONS (256 / 512 / 1024 / 2048; voyage-4 supports all)
#   quant -> VECTOR_QUANTIZATION (none / scalar / binary)
#   model -> VOYAGE_EMBED_MODEL (voyage-4 or voyage-context-3)
#
# Edit this list to add/remove configurations. On shared Atlas tiers the total
# number of Search indexes is capped (e.g. M0 allows only a few), and each
# variant creates two (vector + text) -- trim the list or lower MAX_PARALLEL there.
VARIANTS=(
  "f1024_none   1024 none   voyage-4"
  "f512_none    512  none   voyage-4"
  "f256_none    256  none   voyage-4"
  "f1024_scalar 1024 scalar voyage-4"
  "f1024_binary 1024 binary voyage-4"
  # "ctx1024_none 1024 none   voyage-context-3"   # contextual mode (re-embeds)
)
