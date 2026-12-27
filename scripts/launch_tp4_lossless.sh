#!/usr/bin/env bash
# ============================================================================
# scripts/launch_tp4_lossless.sh — Generic 4-Node Lossless TP=4 Launcher
#
# Launches cohorra-ds41-fast (DeepSeek-V4.1-Flash-1214, as-shipped native
# FP8+MXFP4 weights, exact KV, 0-ULP, BINV=1, Vision ON, 1M context) across
# four NVIDIA GB10 / DGX Spark nodes via scripts/cluster_start.sh.
#
# Matches Cohorra's validated lossless TP=4 flag set 1:1 with generic
# cluster placeholders (no site-specific IPs, hostnames, paths, or steering).
#
# Build prerequisites (run once and distribute identically to all 4 nodes):
#   - libds41_fast.so built with CUDA 13.5.79 (sm_121a), RING_SLOTS=5, and
#     optional SPARKNET_DIR=/path/to/dgx-spark-networking (switchless ring4).
#   - ds41-serve built with:
#       cargo build --locked --release --manifest-path front/Cargo.toml
#
# Usage:
#   DS41_HOSTS="node0 node1 node2 node3" \
#   DS41_NODE0_IP="<NODE0_IP>" \
#   DS41_NODE1_IP="<NODE1_IP>" \
#   DS41_NODE2_IP="<NODE2_IP>" \
#   DS41_NODE3_IP="<NODE3_IP>" \
#   MODEL_PACK_DIR="$HOME/models/ds41-pack-tp4" \
#   CUDA135_LIB_DIR="/opt/cuda-13.5/targets/sbsa-linux/lib" \
#   scripts/launch_tp4_lossless.sh [--dry-run] [--stop] [--cluster-conf FILE]
#
# Stop cluster cleanly (does not require node IPs when using DS41_HOSTS or --cluster-conf):
#   DS41_HOSTS="node0 node1 node2 node3" scripts/launch_tp4_lossless.sh --stop [--dry-run]
#   scripts/launch_tp4_lossless.sh --stop --cluster-conf /path/to/cluster.conf [--dry-run]
#
# Switchless 4-Spark ring mode:
#   SPARKNET_MAP="/abs/path/to/nodes-ring4.json" \
#   scripts/launch_tp4_lossless.sh [--dry-run]
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DRY_RUN=0
ACTION="start"
CLUSTER_CONF=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --stop)    ACTION="stop"; shift ;;
    --cluster-conf)
      [[ $# -ge 2 ]] || { echo "[launch_tp4_lossless] --cluster-conf requires a file path" >&2; exit 2; }
      CLUSTER_CONF="$2"
      shift 2
      ;;
    --cluster-conf=*)
      CLUSTER_CONF="${1#*=}"
      shift
      ;;
    -h|--help)
      sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[launch_tp4_lossless] unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

# Generic 4-node placeholders (override via environment variables before launch)
DS41_HOSTS_STR="${DS41_HOSTS:-node0 node1 node2 node3}"
DS41_NODE0_IP="${DS41_NODE0_IP:-<NODE0_IP>}"
DS41_NODE1_IP="${DS41_NODE1_IP:-<NODE1_IP>}"
DS41_NODE2_IP="${DS41_NODE2_IP:-<NODE2_IP>}"
DS41_NODE3_IP="${DS41_NODE3_IP:-<NODE3_IP>}"
DS41_PEER_PORT="${DS41_PEER_PORT:-29610}"
DS41_VERBS="${DS41_VERBS:-rocep1s0f0:3,roceP2p1s0f0:3}"

# Generic model, binary, and CUDA 13.5 runtime paths
MODEL_PACK_DIR="${MODEL_PACK_DIR:-${DS41_PACK_DIR:-$HOME/models/ds41-pack-tp4}}"
DS41_BIN_DIR="${DS41_BIN_DIR:-$HOME/ds41-run}"
DS41_LIB="${DS41_LIB:-$DS41_BIN_DIR/libds41_fast.so}"
DS41_SERVE_BIN="${DS41_SERVE_BIN:-$DS41_BIN_DIR/ds41-serve}"
CUDA135_LIB_DIR="${CUDA135_LIB_DIR:-${DS41_CUDA_LIB_DIR:-/opt/cuda-13.5/targets/sbsa-linux/lib}}"

# Server binding & capacity (Full Features: 1M context, 64 slots, Vision ON)
DS41_HTTP_BIND_HOST="${DS41_HTTP_BIND_HOST:-127.0.0.1}"
DS41_PORT="${DS41_PORT:-8199}"
DS41_MODEL_NAME="${DS41_MODEL_NAME:-DeepSeek-V4.1-Flash-1214}"
DS41_MAX_SLOTS="${DS41_MAX_SLOTS:-64}"
DS41_KV_TOKENS="${DS41_KV_TOKENS:-20971520}"
DS41_MAX_MODEL_LEN="${DS41_MAX_MODEL_LEN:-1048576}"
DS41_VISION="${DS41_VISION:-1}"
DS41_VISION_CACHE_MIB="${DS41_VISION_CACHE_MIB:-256}"
DS41_VISION_ASYNC="${DS41_VISION_ASYNC:-1}"
DS41_VISION_ASYNC_QUANTUM_MS="${DS41_VISION_ASYNC_QUANTUM_MS:-40}"

# Unified-memory floors & Engram hot cache (GB10 128 GB unified LPDDR5X)
DS41_ENGRAM_CACHE_MIB="${DS41_ENGRAM_CACHE_MIB:-8192}"
DS41_ENGRAM_CACHE_MIB_BY_RANK="${DS41_ENGRAM_CACHE_MIB_BY_RANK:-}"
DS41_ENGRAM_SAFETY_FLOOR_MIB="${DS41_ENGRAM_SAFETY_FLOOR_MIB:-4096}"
DS41_MIN_FREE_MIB="${DS41_MIN_FREE_MIB:-4096}"
DS41_WATCHDOG_FLOOR_MIB="${DS41_WATCHDOG_FLOOR_MIB:-2304}"
DS41_PREBOOT_COMPACT="${DS41_PREBOOT_COMPACT:-0}"
DS41_GB10_DISPLAY_CARVEOUT="${DS41_GB10_DISPLAY_CARVEOUT:-1}"
DS41_ENGRAM_TINYLFU="${DS41_ENGRAM_TINYLFU:-1}"
DS41_ENGRAM_DRAFT_PF_DEPTH="${DS41_ENGRAM_DRAFT_PF_DEPTH:-0}"
DS41_ENGRAM_DRAFT_PF_INFLIGHT="${DS41_ENGRAM_DRAFT_PF_INFLIGHT:-0}"
DS41_UCLAMP_MIN="${DS41_UCLAMP_MIN:-0}"

# Prefix caching, L20 checkpoints & optional NVMe KV tier
DS41_L20_CKPT="${DS41_L20_CKPT:-1}"
DS41_L20_CKPT_STEP="${DS41_L20_CKPT_STEP:-512}"
DS41_L20_CKPT_MIB="${DS41_L20_CKPT_MIB:-512}"
DS41_L20_CKPT_EARLY_POS="${DS41_L20_CKPT_EARLY_POS:-1024}"
DS41_PREFIX_CHAIN_MAX="${DS41_PREFIX_CHAIN_MAX:-16}"
DS41_PREFIX_CKPT_HOST_MIB="${DS41_PREFIX_CKPT_HOST_MIB:-384}"
DS41_KV_VMM_SHRINK_COOLDOWN_MS="${DS41_KV_VMM_SHRINK_COOLDOWN_MS:-300000}"
DS41_NVME_KV="${DS41_NVME_KV:-1}"
DS41_NVME_KV_GIB="${DS41_NVME_KV_GIB:-32}"
DS41_NVME_KV_BUSY_WRITE_MBPS="${DS41_NVME_KV_BUSY_WRITE_MBPS:-0}"

# API & frontend policy
DS41_JSON_SCHEMA="${DS41_JSON_SCHEMA:-1}"
DS41_TOOL_CHOICE_NONE_KEEP_PREFIX="${DS41_TOOL_CHOICE_NONE_KEEP_PREFIX:-1}"
DS41_DRIVER_BURST_CAP_US="${DS41_DRIVER_BURST_CAP_US:-12000}"

# Opt-in rank-0 output-budget guard for long thinking requests (set DS41_THINKING_RESERVE_TOKENS=0 to disable).
# Strictly inactive for max_tokens < DS41_THINKING_RESERVE_MIN_MAX_TOKENS (e.g. <= 4096 probes/C4/decode),
# non-thinking requests, and ignore_eos=true. Zero target weight modification (Unchanged=True).
DS41_THINKING_RESERVE_TOKENS="${DS41_THINKING_RESERVE_TOKENS:-4096}"
DS41_THINKING_RESERVE_MIN_MAX_TOKENS="${DS41_THINKING_RESERVE_MIN_MAX_TOKENS:-8192}"
DS41_THINKING_RESERVE_MAX_PCT="${DS41_THINKING_RESERVE_MAX_PCT:-25}"

# RoCEv2 / switchless ring4 transport (strict PCIe ordering RO=0 by default)
SPARKNET_MAP="${SPARKNET_MAP:-${DS41_SPARKNET_MAP:-}}"
SPARKNET_ROCE_PROXY_RT_PRIO="${SPARKNET_ROCE_PROXY_RT_PRIO:-10}"
SPARKNET_ROCE_QP_TIMEOUT="${SPARKNET_ROCE_QP_TIMEOUT:-14}"
DS41_ROCE_QP_TIMEOUT="${DS41_ROCE_QP_TIMEOUT:-14}"
DS41_RING_RT_PRIO="${DS41_RING_RT_PRIO:-10}"
DS41_RING_RO="${DS41_RING_RO:-0}"
DS41_RING4_WORMHOLE_PAIRED_RS="${DS41_RING4_WORMHOLE_PAIRED_RS:-0}"

# Prefill slicing & stability guards
DS41_PREFILL_SLICE_MAX_GAP_MS="${DS41_PREFILL_SLICE_MAX_GAP_MS:-500}"
DS41_PREFILL_PAIRED_32K_W1W3="${DS41_PREFILL_PAIRED_32K_W1W3:-0}"
DS41_A4_8K_OPT="${DS41_A4_8K_OPT:-1}"
DS41_FORCE_PREFILL_FAST="${DS41_FORCE_PREFILL_FAST:-31}"
DS41_PREFILL_CSA2_PRUNE="${DS41_PREFILL_CSA2_PRUNE:-0}"
DS41_PREFILL_HYBRID_16K_MIN_M="${DS41_PREFILL_HYBRID_16K_MIN_M:-7168}"

# Cohorra strictly lossless (0-ULP, BINV=1, Unchanged=True) decode & draft profile
DS41_SPEC_K="${DS41_SPEC_K:-5}"
DS41_SPEC_MEM="${DS41_SPEC_MEM:-0}"
DS41_YTREE_FORK_CONT="${DS41_YTREE_FORK_CONT:-0}"
DS41_ATTN_L2PF_MB="${DS41_ATTN_L2PF_MB:-12}"
DS41_ATTN_L2PF_CTAS="${DS41_ATTN_L2PF_CTAS:-4}"
DS41_ATTN_L2PF_MAX_M="${DS41_ATTN_L2PF_MAX_M:-}"
DS41_DSPARK_WAIT_L2PF="${DS41_DSPARK_WAIT_L2PF:-1}"
DS41_C1_WIDE_DRAFT_15="${DS41_C1_WIDE_DRAFT_15:-1}"
DS41_C1_WIDE_STEP_MS="${DS41_C1_WIDE_STEP_MS:-9:38.16,10:40.77,11:43.37,12:44.00,13:46.50,14:48.00,15:50.44,16:52.72}"
DS41_C1_TEMPLATE_DRAFT="${DS41_C1_TEMPLATE_DRAFT:-1}"
DS41_DSPARK_VOCAB_PRUNE="${DS41_DSPARK_VOCAB_PRUNE:-1}"
DS41_DSPARK_TC_ATTN="${DS41_DSPARK_TC_ATTN:-1}"
DS41_AR_FENCE1="${DS41_AR_FENCE1:-1}"
DS41_EXTRA_ENV="${DS41_EXTRA_ENV:-}"
DS41_EXTRA_ARGS_STR="${DS41_EXTRA_ARGS:-}"

read -r -a HOSTS_ARR <<< "$DS41_HOSTS_STR"
if [[ "${#HOSTS_ARR[@]}" -ne 4 ]]; then
  echo "[launch_tp4_lossless] ERROR: DS41_HOSTS must list exactly 4 nodes, got ${#HOSTS_ARR[@]}." >&2
  exit 2
fi

if [[ "$ACTION" == "stop" ]]; then
  STOP_ARGS=()
  if [[ "$DRY_RUN" -eq 1 ]]; then
    STOP_ARGS+=(--dry-run)
  fi
  if [[ -n "$CLUSTER_CONF" ]]; then
    bash "$REPO_ROOT/scripts/cluster_stop.sh" --config "$CLUSTER_CONF" "${STOP_ARGS[@]}"
    exit $?
  fi
  CONF_FILE="$(mktemp "${TMPDIR:-/tmp}/cohorra-ds41-tp4.XXXXXX.conf")"
  cleanup() {
    rm -f "$CONF_FILE"
  }
  trap cleanup EXIT
  {
    echo "# Auto-generated by scripts/launch_tp4_lossless.sh (--stop)"
    printf 'DS41_HOSTS=(%s %s %s %s)\n' "${HOSTS_ARR[0]}" "${HOSTS_ARR[1]}" "${HOSTS_ARR[2]}" "${HOSTS_ARR[3]}"
    if [[ -n "${DS41_RUN_DIR:-}" ]]; then
      printf 'DS41_RUN_DIR="%s"\n' "$DS41_RUN_DIR"
    fi
    if [[ -n "${DS41_STOP_TIMEOUT:-}" ]]; then
      printf 'DS41_STOP_TIMEOUT=%s\n' "$DS41_STOP_TIMEOUT"
    fi
  } > "$CONF_FILE"
  bash "$REPO_ROOT/scripts/cluster_stop.sh" --config "$CONF_FILE" "${STOP_ARGS[@]}"
  exit $?
fi

if [[ -n "$CLUSTER_CONF" ]]; then
  START_ARGS=()
  if [[ "$DRY_RUN" -eq 1 ]]; then
    START_ARGS+=(--dry-run)
  fi
  DS41_HTTP_BIND_HOST="$DS41_HTTP_BIND_HOST" bash "$REPO_ROOT/scripts/cluster_start.sh" --config "$CLUSTER_CONF" "${START_ARGS[@]}"
  exit $?
fi

HAS_PLACEHOLDER=0
for ip in "$DS41_NODE0_IP" "$DS41_NODE1_IP" "$DS41_NODE2_IP" "$DS41_NODE3_IP"; do
  if [[ "$ip" == *"<"* || "$ip" == *">"* ]]; then
    HAS_PLACEHOLDER=1
    if [[ "$DRY_RUN" -eq 0 ]]; then
      echo "[launch_tp4_lossless] ERROR: replace placeholder IP '$ip' via DS41_NODE{0..3}_IP before live launch (or pass --dry-run)." >&2
      exit 2
    fi
  fi
done

PEERS="${DS41_NODE0_IP}:${DS41_PEER_PORT},${DS41_NODE1_IP}:${DS41_PEER_PORT},${DS41_NODE2_IP}:${DS41_PEER_PORT},${DS41_NODE3_IP}:${DS41_PEER_PORT}"

# Build DS41_ENV array cleanly (1:1 active lossless TP4 profile; zero steering/lossy quant)
ENV_ITEMS=(
  "DS41_BATCH_INVARIANT_EXACT=1"
  "DS41_ENGRAM_CACHE_MIB=${DS41_ENGRAM_CACHE_MIB}"
  "DS41_ENGRAM_TINYLFU=${DS41_ENGRAM_TINYLFU}"
  "DS41_UCLAMP_MIN=${DS41_UCLAMP_MIN}"
  "DS41_ATTN_L2PF_MB=${DS41_ATTN_L2PF_MB}"
  "DS41_ATTN_L2PF_CTAS=${DS41_ATTN_L2PF_CTAS}"
  "DS41_GB10_DISPLAY_CARVEOUT=${DS41_GB10_DISPLAY_CARVEOUT}"
  "DS41_VISION_CACHE_MIB=${DS41_VISION_CACHE_MIB}"
  "DS41_DRIVER_BURST_CAP_US=${DS41_DRIVER_BURST_CAP_US}"
  "DS41_A4_8K_OPT=${DS41_A4_8K_OPT}"
  "DS41_FORCE_PREFILL_FAST=${DS41_FORCE_PREFILL_FAST}"
  "DS41_RING_RO=${DS41_RING_RO}"
  "DS41_RING_RT_PRIO=${DS41_RING_RT_PRIO}"
  "DS41_ROCE_QP_TIMEOUT=${DS41_ROCE_QP_TIMEOUT}"
  "DS41_PREFILL_SLICE_MAX_GAP_MS=${DS41_PREFILL_SLICE_MAX_GAP_MS}"
  "DS41_PREFILL_PAIRED_32K_W1W3=${DS41_PREFILL_PAIRED_32K_W1W3}"
  "DS41_PREFILL_CSA2_PRUNE=${DS41_PREFILL_CSA2_PRUNE}"
  "DS41_DSPARK_WAIT_L2PF=${DS41_DSPARK_WAIT_L2PF}"
  "DS41_PREFILL_HYBRID_16K_MIN_M=${DS41_PREFILL_HYBRID_16K_MIN_M}"
  "DS41_DSPARK_VOCAB_PRUNE=${DS41_DSPARK_VOCAB_PRUNE}"
  "DS41_DSPARK_TC_ATTN=${DS41_DSPARK_TC_ATTN}"
  "DS41_AR_FENCE1=${DS41_AR_FENCE1}"
  "DS41_YTREE_FORK_CONT=${DS41_YTREE_FORK_CONT}"
  "DS41_JSON_SCHEMA=${DS41_JSON_SCHEMA}"
  "DS41_TOOL_CHOICE_NONE_KEEP_PREFIX=${DS41_TOOL_CHOICE_NONE_KEEP_PREFIX}"
  "DS41_PREFIX_CHAIN_MAX=${DS41_PREFIX_CHAIN_MAX}"
  "DS41_PREFIX_CKPT_HOST_MIB=${DS41_PREFIX_CKPT_HOST_MIB}"
  "DS41_KV_VMM_SHRINK_COOLDOWN_MS=${DS41_KV_VMM_SHRINK_COOLDOWN_MS}"
)

if [[ -n "$DS41_SPEC_K" ]]; then
  ENV_ITEMS=("DS41_SPEC_K=${DS41_SPEC_K}" "${ENV_ITEMS[@]}")
fi
if [[ -n "$SPARKNET_MAP" ]]; then
  ENV_ITEMS+=(
    "DS41_SPARKNET_MAP=${SPARKNET_MAP}"
    "SPARKNET_ROCE_PROXY_CPU=fast"
    "SPARKNET_ROCE_PROXY_RT_PRIO=${SPARKNET_ROCE_PROXY_RT_PRIO}"
    "SPARKNET_ROCE_QP_TIMEOUT=${SPARKNET_ROCE_QP_TIMEOUT}"
  )
fi
if [[ "$DS41_C1_WIDE_DRAFT_15" == "1" ]]; then
  ENV_ITEMS+=(
    "DS41_C1_WIDE_DRAFT_15=1"
    "DS41_C1_WIDE_STEP_MS=${DS41_C1_WIDE_STEP_MS}"
  )
fi
if [[ "$DS41_C1_TEMPLATE_DRAFT" == "1" ]]; then
  ENV_ITEMS+=("DS41_C1_TEMPLATE_DRAFT=1")
fi
if [[ -n "$DS41_ATTN_L2PF_MAX_M" ]]; then
  ENV_ITEMS+=("DS41_ATTN_L2PF_MAX_M=${DS41_ATTN_L2PF_MAX_M}")
fi
if [[ "$DS41_L20_CKPT" == "1" ]]; then
  ENV_ITEMS+=(
    "DS41_L20_CKPT=1"
    "DS41_L20_CKPT_STEP=${DS41_L20_CKPT_STEP}"
    "DS41_L20_CKPT_MIB=${DS41_L20_CKPT_MIB}"
    "DS41_L20_CKPT_EARLY_POS=${DS41_L20_CKPT_EARLY_POS}"
  )
fi
if [[ "$DS41_ENGRAM_DRAFT_PF_DEPTH" != "0" ]]; then
  ENV_ITEMS+=("DS41_ENGRAM_DRAFT_PF_DEPTH=${DS41_ENGRAM_DRAFT_PF_DEPTH}")
fi
if [[ "$DS41_ENGRAM_DRAFT_PF_INFLIGHT" != "0" ]]; then
  ENV_ITEMS+=("DS41_ENGRAM_DRAFT_PF_INFLIGHT=${DS41_ENGRAM_DRAFT_PF_INFLIGHT}")
fi
if [[ "$DS41_SPEC_MEM" == "1" ]]; then
  ENV_ITEMS+=("DS41_SPEC_MEM=1")
fi
if [[ "$DS41_VISION_ASYNC" == "1" ]]; then
  ENV_ITEMS+=(
    "DS41_VISION_ASYNC=1"
    "DS41_VISION_ASYNC_QUANTUM_MS=${DS41_VISION_ASYNC_QUANTUM_MS}"
  )
fi
if [[ "$DS41_RING4_WORMHOLE_PAIRED_RS" == "1" ]]; then
  ENV_ITEMS+=("DS41_RING4_WORMHOLE_PAIRED_RS=1")
fi
if [[ "$DS41_NVME_KV" == "1" ]]; then
  ENV_ITEMS+=(
    "DS41_NVME_KV=1"
    "DS41_NVME_KV_GIB=${DS41_NVME_KV_GIB}"
    "DS41_NVME_KV_BUSY_WRITE_MBPS=${DS41_NVME_KV_BUSY_WRITE_MBPS}"
  )
fi
if [[ "$DS41_THINKING_RESERVE_TOKENS" != "0" ]]; then
  ENV_ITEMS+=(
    "DS41_THINKING_RESERVE_TOKENS=${DS41_THINKING_RESERVE_TOKENS}"
    "DS41_THINKING_RESERVE_MIN_MAX_TOKENS=${DS41_THINKING_RESERVE_MIN_MAX_TOKENS}"
    "DS41_THINKING_RESERVE_MAX_PCT=${DS41_THINKING_RESERVE_MAX_PCT}"
  )
fi
if [[ -n "$DS41_EXTRA_ENV" ]]; then
  read -r -a EXTRA_ENV_ARR <<< "$DS41_EXTRA_ENV"
  ENV_ITEMS+=("${EXTRA_ENV_ARR[@]}")
fi

EXTRA_ARGS_ARR=(--model-name "$DS41_MODEL_NAME")
if [[ -n "$DS41_EXTRA_ARGS_STR" ]]; then
  read -r -a USER_EXTRA_ARGS <<< "$DS41_EXTRA_ARGS_STR"
  EXTRA_ARGS_ARR+=("${USER_EXTRA_ARGS[@]}")
fi

CONF_FILE="$(mktemp "${TMPDIR:-/tmp}/cohorra-ds41-tp4.XXXXXX.conf")"
cleanup() {
  rm -f "$CONF_FILE"
}
trap cleanup EXIT

{
  echo "# Auto-generated by scripts/launch_tp4_lossless.sh"
  printf 'DS41_HOSTS=(%s %s %s %s)\n' "${HOSTS_ARR[0]}" "${HOSTS_ARR[1]}" "${HOSTS_ARR[2]}" "${HOSTS_ARR[3]}"
  printf 'DS41_PEERS="%s"\n' "$PEERS"
  printf 'DS41_VERBS="%s"\n' "$DS41_VERBS"
  printf 'DS41_PORT=%s\n' "$DS41_PORT"
  printf 'DS41_MAX_SLOTS=%s\n' "$DS41_MAX_SLOTS"
  printf 'DS41_KV_TOKENS=%s\n' "$DS41_KV_TOKENS"
  printf 'DS41_MAX_MODEL_LEN=%s\n' "$DS41_MAX_MODEL_LEN"
  printf 'DS41_KV_PACKED_ONLY=1\n'
  printf 'DS41_ENGRAM_SAFETY_FLOOR_MIB=%s\n' "$DS41_ENGRAM_SAFETY_FLOOR_MIB"
  if [[ -n "$DS41_ENGRAM_CACHE_MIB_BY_RANK" ]]; then
    printf 'DS41_ENGRAM_CACHE_MIB_BY_RANK="%s"\n' "$DS41_ENGRAM_CACHE_MIB_BY_RANK"
  fi
  printf 'DS41_MIN_FREE_MIB=%s\n' "$DS41_MIN_FREE_MIB"
  printf 'DS41_WATCHDOG_FLOOR_MIB=%s\n' "$DS41_WATCHDOG_FLOOR_MIB"
  printf 'DS41_PREBOOT_COMPACT=%s\n' "$DS41_PREBOOT_COMPACT"
  printf 'DS41_VISION=%s\n' "$DS41_VISION"
  printf 'DS41_PACK_DIR="%s"\n' "$MODEL_PACK_DIR"
  printf 'DS41_SERVE_BIN="%s"\n' "$DS41_SERVE_BIN"
  printf 'DS41_LIB="%s"\n' "$DS41_LIB"
  printf 'DS41_CUDA_LIB_DIR="%s"\n' "$CUDA135_LIB_DIR"
  printf 'DS41_EXTRA_ARGS=('
  for arg in "${EXTRA_ARGS_ARR[@]}"; do
    printf '"%s" ' "$arg"
  done
  printf ')\n'
  printf 'DS41_ENV=('
  for item in "${ENV_ITEMS[@]}"; do
    printf '"%s" ' "$item"
  done
  printf ')\n'
} > "$CONF_FILE"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "=== Generated cluster.conf (dry-run) ==="
  cat "$CONF_FILE"
  if [[ "$HAS_PLACEHOLDER" -eq 1 ]]; then
    echo "=== Dry-run note: supply real DS41_NODE{0..3}_IP values to also validate via scripts/cluster_start.sh --dry-run ==="
    exit 0
  fi
  echo "=== Delegating to scripts/cluster_start.sh --dry-run ==="
  DS41_HTTP_BIND_HOST="$DS41_HTTP_BIND_HOST" bash "$REPO_ROOT/scripts/cluster_start.sh" --config "$CONF_FILE" --dry-run
  exit $?
fi

DS41_HTTP_BIND_HOST="$DS41_HTTP_BIND_HOST" bash "$REPO_ROOT/scripts/cluster_start.sh" --config "$CONF_FILE"
exit $?
