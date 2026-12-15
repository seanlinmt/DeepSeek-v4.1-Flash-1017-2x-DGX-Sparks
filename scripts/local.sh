# Local cluster configuration for DeepSeek-V4.1-Flash-1017 on 2x DGX Sparks
# Storage: the mini TrueNAS NVMe-oF zvol, exported NFS read-only from ai2 over
# CX7 ring 0 and mounted here at /mnt/nvmeof (real mount; rank 0 reads HF_CACHE
# through it). GFS2 is retired.
# Ngrams are on local disk on each host (~203 GB)

WORKER=ai2
HF_CACHE=/mnt/nvmeof/huggingface
NFS_VOLUME=/mnt/nvmeof/huggingface

MODEL_ID=74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA
MODEL_REVISION=bc59b4900e43f23876b7988c690e4c925525adfc
ENGRAM_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214
ENGRAM_REVISION=1589ebaad349c28fa53ee02584ff0b48c1728522

HEAD_ENGRAM_DIR=/home/sean/.cache/dsv41-tensorfold/engram-1589ebaa
WORKER_ENGRAM_DIR=/home/sean/.cache/dsv41-tensorfold/engram-1589ebaa
WORKER_CACHE_DIR=/mnt/nvmeof/huggingface/tensorfold-dsv41/rank-cache-bc59b490

# 1. Serving
CONTEXT=1048576             # Max positions for a single request (1M)
export PARALLEL=8                  # 8 streams over the 2.1M pool
ROUND_ROWS=32               # Wider decode rounds (patch 0017 splits _rowmm_parts >16)
GRAPH_CAP=256               # Larger CUDA graph LRU cache to match 32-row working set
export MAX_TOKENS=12288            # Default output reservation
HOST=127.0.0.1
PORT=18888
export TF_FILL_CHUNKS=1                  # Run long prefills in 2048-token pieces
export TF_FILL_FIRST=1                   # Yield after the first 2048-token chunk
export TF_FILL_CUT_IN=8192               # Requests computing <=8k uncached tokens cut in immediately

# Give all 8 lanes to OpenCode (small apps tolerate ~1 min delay)
export TF_DS_SHORT_RESERVE_LANES=0

# Raise active KV cap from 786k -> 1M (or 1,150,000 for max 8-way 140k burst throughput)
export TF_ACTIVE_KV_CAP=1048576

# Only health probes (<=325 tok) qualify as short bypass; NibblerTriage/Digest & EternitySentinel (1.4k-5k) do NOT
export TF_SHORT_TOTAL_CTX_MAX=512
export TF_DS_SHORT_MAX_TOKENS=512
export TF_BYPASS_MAX_SKIPS=2
export TF_SHORT_DEMOTE_TOKENS=512
export TF_KV_ALLOC_STEP=512

# 2. KV Sharding (Required for concurrent large contexts)
KV_SHARD=1                  # Shard KV cache across both nodes (cuts RAM usage ~50% per node)
POOL=2101248                # 2x whole-window owner parts (auto-derived if left unset)

# 3. NVMe Spill Tier (Spill v2)
export SPILL_GIB=64                # Spill idle conversation KV blocks to local NVMe
export SPILL_MIN_TOKENS=16384       # Spill states >= 16k tokens to disk
SPILL_DIR=/home/sean/.cache/dsv41-tensorfold/spill
WORKER_SPILL_DIR=/home/sean/.cache/dsv41-tensorfold/spill

# 4. Memory Guard Thresholds
MIN_AVAIL_GIB=107
export TENSORFOLD_MEMORY_RESERVE_GIB=12.2
export TENSORFOLD_PREPARE_FLOOR_GIB=3
MEMGUARD_GIB=0.4
MEMGUARD_HARD_GIB=0.2
export PROMPT_CACHE_GIB=1.0

# commented out as this slows reasoning tokens and no loopy loops have been encountered even with this off
#export LOOP_GUARD=0

# 1017 abliterated overlay is incompatible with 1214
export ABLIT=0
SERVED_NAME=deepseek-v4.1-flash
SERVED_ALIAS="DeepSeek-V4.1-Flash-1214 DeepSeek-V4.1-Flash-1017 deepseek-flash"
