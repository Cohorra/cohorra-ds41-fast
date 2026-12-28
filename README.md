# cohorra-ds41-fast

Strictly lossless (`0-ULP`, `TVD = 0.0`, `BINV = 1`) TP=4 inference engine for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on 4× NVIDIA DGX Spark.

**MIT / Apache-2.0** · [cohorra.com](https://cohorra.com) · [Cohorra Core](https://cohorra.com/core) · [Architecture Note](https://zainalzh.github.io/writing/gb10-roce-arm64-barriers.html) · [X @Cohorra](https://x.com/Cohorra) · [Founder @zain_alzh](https://x.com/zain_alzh)

> **Built by Cohorra** — Built by **[Cohorra](https://cohorra.com)** to run our 24/7 local agent fleet with zero quantization drift alongside **[Cohorra Core](https://cohorra.com/core)** (our 222-market neural market model) and **[Cohorra Desk](https://app.cohorra.com)**. Building trading or quant agents? Try **[`@cohorra/mcp`](https://github.com/Cohorra/cohorra-mcp)** (free live sandbox).

Maintained by **[Cohorra](https://github.com/Cohorra)** as a public, **MIT-licensed fork of [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast)** (`v0.18.0` `45a2f1b4c082b6e1d262fb5b69d78c45d9068dd8` plus selective post-`v0.18.0` TP4 safety, display carve-out, and ops cherry-picks from PR #64 / `v0.19.0` `471610fe`, omitting TP1/TP2 NVMe expert-streaming) **incorporating Apache-2.0 adapted components** (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`CREDITS.md`](CREDITS.md)).

---

## Upstream Lineage & Credits

This repository builds directly on the open-source DGX Spark inference ecosystem. Full component-level attribution, Apache-2.0 §4(d) notices, and upstream license texts are preserved in [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`CREDITS.md`](CREDITS.md), [`THIRD_PARTY_LICENSES/Apache-2.0-Flare.txt`](THIRD_PARTY_LICENSES/Apache-2.0-Flare.txt), and [`THIRD_PARTY_LICENSES/Apache-2.0-Aldrise.txt`](THIRD_PARTY_LICENSES/Apache-2.0-Aldrise.txt):

- **[`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (`v0.18.0` + selective post-`v0.18.0` TP4 safety/ops cherry-picks, MIT)** — Immediate upstream base engine (`base_engine`): framework-free C++17/CUDA (`sm_121a`) engine, `libibverbs` 200 Gb/s RoCEv2 transport, CUDA VMM elastic KV pool (`DS41_KV_VMM=1`), native packed FP4 KV (`DS41_KV_PACKED_ONLY=1`), 4-bit certified target LM head (`DS41_LMHEAD_G16=1`), fast prefill scheduling (`DS41_FORCE_PREFILL_FAST`), zero-dependency Rust frontend (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`), native Vision, `0-ULP` batch-invariant (`BINV=1`) verification, and post-`v0.18.0` TP4 ring fault-latch, startup socket hardening, GB10 display carve-out (`ds41_gb10_display_carveout.{hpp,cpp}`), and cluster ops utilities (`scripts/fleet-doctor.py`, `scripts/memguard.sh`).
- **Christopher Owen (`@christopherowen`) — [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking) (Apache-2.0), [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) & [`christopherowen/spark-ds41f-rattle`](https://github.com/christopherowen/spark-ds41f-rattle)** — Originated the switchless dual-rail 200 Gb/s ConnectX-7 RoCEv2 ring transport (`sparknet`), the GB10 `DISPLAY_FRM` carve-out reclamation technique (`display_carveout.py`, Apache-2.0), `fleet-doctor` pack-header verification concepts, and formal-verification audit fixes. Our public Apache-2.0 fork **[`Cohorra/dgx-spark-networking`](https://github.com/Cohorra/dgx-spark-networking)** (pinned at `51733ba9937a8204cb9d40b5c7a2dd6489f6795f`, Mesh ABI v3) adds lockless ConnectX-7 Thread Domains / `CQ_EX` in `roce_mesh_t`, hop-1 SQ drain, Peterson `mesh_wake` (`IDLE_SLEEP_US=0`), opt-in `DS41_RING_RO` Dual-MR (default `0` / strict PCIe ordering), and ARM64 `dmb osh` / `dmb oshld` outer-shareable load barriers.
- **MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks` [MIT], `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` [Apache-2.0], `MiaAI-Lab/sparkDash`) & `@krunkosaurus` (Apache-2.0)** — Originated the two-tier unified-memory watchdog (`scripts/memguard.sh`, with `@krunkosaurus`'s locale-safe `LC_ALL=C` timing/arithmetic) and pre-flight `scripts/fleet-doctor.py` design carried from upstream `knapcio/ds41-fast`, plus the register E2M1-to-BF16 widening (`widen16_fp4`) and split-K BF16 Tensor-Core GEMV tile layout (`gemv_fp4.cu`, MIT notice in `CREDITS.md`), paced L2 prefetch window plan, and rank-sharded mHC concept.
- **ALDRISE — [`Aldrise/aldrise-dsv41-spark-quant`](https://github.com/Aldrise/aldrise-dsv41-spark-quant) (Apache-2.0, [`THIRD_PARTY_LICENSES/Apache-2.0-Aldrise.txt`](THIRD_PARTY_LICENSES/Apache-2.0-Aldrise.txt))** — Originated the per-block-32 BF16-scaled MXFP4 draft head (`2^122` BF16 bias + `16.0f` post-scale widening) and Tensor-Core FlashMLA DSpark bidirectional attention (`k_dspark_sparse_attn_tc`), plus graph memory-pressure eviction; adapted here for cyclic-sharded TP4 lossless draft-only execution (`include/ds41_dspark_vocab_prune.{hpp,cuh}`, `src/runtime/18_dspark_kernels.cuh`).
- **NVIDIA Flare (Apache-2.0, [`THIRD_PARTY_LICENSES/Apache-2.0-Flare.txt`](THIRD_PARTY_LICENSES/Apache-2.0-Flare.txt)) & NVIDIA GB10 / CUDA 13.5** — Count-Min TinyLFU Engram hot-cache admission sketch (`TinyLfuSketch` in `include/ds41_engram_hot_cache.hpp`), DGX Spark platform, and `sm_121a` toolchain.
- **Enntity / SparkModelBench ([`Enntity/sparkmodelbench`](https://github.com/Enntity/sparkmodelbench), Jason McCartney)** — Protocol 5 evaluation suite, capability certification probes, and SparkIndex 2.3 scoring.
- **RigMark (Alex Ellis)** — Multi-node quality, tool-calling, and decode benchmark suite.
- **SmallTide ([`raspy135/SmallTide`](https://github.com/raspy135/SmallTide))** — Inspiration for the independent, clean-room, zero-VRAM per-request structural record template & linear numeric-delta suffix drafter (`include/ds41_c1_template_draft.hpp`); no code was copied.
- **Additional community foundations** — DeepSeek AI (model weights, tokenizer, DSML encoding, DeepGEMM/DeepSelect), Andy Shu (`blaesus/dsgb10`), Patrick Moorhead (`Picom-code/pico-dgx-ds4`), Jason Chen (`jasonchen18616/dsgb10`), and `@nickharris808` (`certhead`).

---

## Upstream `knapcio/ds41-fast` vs Cohorra Deltas

Every optimization in `cohorra-ds41-fast` preserves **exact `as_shipped` weights** (`FP8` dense + `MXFP4` routed experts), **exact native KV cache** (`FP8` window + `288 B` packed `FP4` compressed KV, `DS41_KV_PACKED_ONLY=1`), **exact `0-ULP` target math**, and **batch invariance (`BINV=1`, `TVD = 0.0`)**.

### Inherited from Upstream `knapcio/ds41-fast` (`v0.18.0` + post-`v0.18.0` TP4 cherry-picks)

- **Elastic CUDA VMM KV pool (`DS41_KV_VMM=1`)**, native packed FP4 KV (`DS41_KV_PACKED_ONLY=1`), L20 checkpoints (`DS41_L20_CKPT`), optional NVMe KV tier (`DS41_NVME_KV`), and prefix caching/resume.
- **Fast prefill scheduling (`DS41_FORCE_PREFILL_FAST`)**: upstream default is `15`; Cohorra's TP4 launch profile enables `DS41_FORCE_PREFILL_FAST=31` (upstream `knapcio` bit-16 `sp256`, lowering the sequence-parallel prefill threshold from 640 to 256 rows — **`0-ULP` bit-exact on text**; `256..639`-row image chunks route via sequence-parallel prefill, while standard 224×224 SparkModelBench vision probes are `230` total prompt rows [`184` image tokens + `46` text tokens, `< 256`] and stay unsharded).
- **GB10 Display Carve-Out & Cluster Ops Utilities (cherry-picked from upstream `v0.19.0`)**:
  - `DS41_GB10_DISPLAY_CARVEOUT` (`include/ds41_gb10_display_carveout.hpp`, `src/gb10_display_carveout.cpp`, technique originated by Christopher Owen, Apache-2.0): reclaims up to `+1,968 MiB` of GB10 `DISPLAY_FRM` physical LPDDR5X outside Linux `MemTotal`. Cohorra adds a discrete-GPU safety guard gating default-ON to Linux `aarch64` and verifying `cudaDevAttrIntegrated == 1` (`CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`) before RM ioctl so discrete PCIe GPUs fail closed.
  - `scripts/fleet-doctor.py` & `scripts/test_fleet_doctor.py` (MiaAI-Lab / Christopher Owen, Apache-2.0) and `scripts/memguard.sh` (MiaAI-Lab / `@krunkosaurus`, Apache-2.0).
  - Post-`v0.18.0` RoCE ring fault-latch, startup socket/agreement validation, NVMe KV reservation guard, and KV VMM GrowPace fixes.
- **Target `0-ULP` compute & serving stack**: 4-bit certified target LM head (`DS41_LMHEAD_G16=1`), unified concurrent decode (`DS41_CONC_UNIFY=1`), switchless ring transport integration, native Vision (`DS41_VISION=1`), and zero-dependency Rust OpenAI/Anthropic/Responses frontend.

### Cohorra Lossless TP=4 Deltas

All Cohorra compute, drafting, and output-budget switches (`DS41_AR_FENCE1`, `DS41_A4_8K_OPT`, `DS41_DSPARK_VOCAB_PRUNE`, `DS41_DSPARK_TC_ATTN`, `DS41_C1_WIDE_DRAFT_15`, `DS41_C1_TEMPLATE_DRAFT`, `DS41_THINKING_RESERVE_TOKENS`, `DS41_ENGRAM_TINYLFU`, `DS41_TOOL_CHOICE_NONE_KEEP_PREFIX`) **default to `0`** (preserving baseline invariance when unset) and are explicitly configured in [`scripts/launch_tp4_lossless.sh`](scripts/launch_tp4_lossless.sh). Memory-safety and numeric tuning defaults remain active when unset: `DS41_GB10_DISPLAY_CARVEOUT=1` (Linux `aarch64` integrated GB10 only), `DS41_GRAPH_FREE_FLOOR_MIB=5120`, `DS41_GRAPH_MIN_KEEP=32`, `DS41_RING_RT_PRIO` (`50`; `0` = inherit process policy, ignores `EPERM`), `DS41_ROCE_QP_TIMEOUT` (`10`, `4.19 ms`), and `DS41_PREFILL_HYBRID_16K_MIN_M` (`8193`).

| Layer / Knob | Launcher Value | Origin | Scope | Mechanism & Lossless Guarantee |
| :--- | :--- | :--- | :--- | :--- |
| `DS41_AR_FENCE1` | `1` (default `0`) | Cohorra | Decode AllReduce | Single last-CTA `__threadfence_system()` + `st.release.sys.global.u64` on decode Wormhole AllReduce and rank-sharded mHC TX, backed by GPU-scope `__threadfence()` + `atom.acq_rel.gpu` arrival per PTX ISA Ch. 8 Base Causality (`docs/tuning.md`). `0-ULP` bit-exact. |
| `DS41_RING_RT_PRIO` & 2 MiB THP | `10` / Built-in | Cohorra | Transport (Host) | Configurable `SCHED_FIFO` priority override for Direct-MR comm proxy (`src/gpu_direct_ring.cpp`) plus `2 MiB` alignment and `madvise(..., MADV_HUGEPAGE)` on large RDMA host buffers (`src/gpu_direct_ring.cpp`, `include/ds41_sparknet_transport.cuh`). Zero numerical effect. |
| `RING_SLOTS` | `5` | Cohorra | Build-time (`-DDS41_GPU_DIRECT_RING_SLOTS=5`) | 5-slot Direct-MR RoCE ring with widened 4-bit WR-ID slot encoding (`0xF`) to cut credit stalls across ping-pong prefill bands (`include/ds41_gpu_direct_ring.hpp`). |
| `DS41_A4_8K_OPT` | `1` (default `0`) | Cohorra | Prefill | Early microbatch-A Engram release and `BINV=1` cuBLASLt padding (`> 1024` unique rows) in prefill ping-pong (`include/ds41_prefill_pingpong.hpp`, `include/ds41_engram_dedup.hpp`). `0-ULP` bit-exact. |
| KV Fork-Slot Guard | Built-in | Cohorra | KV Pool (`21_kv_pool.cuh`) | Guards `next_even_row_` reset on active `num_active_forks_ > 0` across snapshot/truncate/fork transitions, preventing even-carry slot aliasing. |
| `DS41_DSPARK_VOCAB_PRUNE` | `1` (default `0`) | Cohorra + ALDRISE (Apache-2.0) | Draft-Only | Cyclic-sharded lossless draft-only vocab pruning (`49,152` static tokenizer LUT + zero-RDMA dynamic OOV FIFO ring, BF16-scale MXFP4 draft head; `include/ds41_dspark_vocab_prune.{hpp,cuh}`). Target LM head untouched; `TVD = 0.0`, `BINV = 1`. |
| `DS41_DSPARK_TC_ATTN` | `1` (default `0`) | Cohorra + ALDRISE (Apache-2.0) | Draft-Only (`M_cur <= 16`) | Tensor-Core FlashMLA bidirectional attention for DSpark draft forward (`src/runtime/18_dspark_kernels.cuh`), gated to `M_cur <= 16` for zero concurrent-decode loss. Strictly draft-only; `TVD = 0.0`, `BINV = 1`. |
| `DS41_C1_WIDE_DRAFT_15` | `1` (default `0`) | Cohorra | Draft-Only (`B == 1`) | Single-stream wide lossless speculative drafting up to `K_total <= 15` (`M <= 16`) via calibrated wide PLD (`DS41_C1_WIDE_STEP_MS`) and rate-gated post-DSpark tail extension (`include/ds41_c1_wide_draft15.hpp`). Verified by exact target model (`TVD = 0.0`, `BINV = 1`). |
| `DS41_C1_TEMPLATE_DRAFT` | `1` (default `0`) | Cohorra (inspired by SmallTide) | Draft-Only (`B == 1`) | Zero-VRAM (`0 B` GPU) per-request structural record template & linear numeric-delta suffix drafter (`include/ds41_c1_template_draft.hpp`). Strictly per-request, zero cross-request leakage, verified by exact target model. |
| `DS41_THINKING_RESERVE_TOKENS` | `4096` (default `0`) | Cohorra (MIT) | Rank-0 Output Budget Guard | Clean-room opt-in rank-0 thinking budget guard (`DS41_THINKING_RESERVE_MIN_MAX_TOKENS=8192`, `DS41_THINKING_RESERVE_MAX_PCT=25`; set `0` to disable). Activates **only** when `thinking` is open, `ignore_eos=false`, and `max_tokens >= 8192` — leaving `max_tokens <= 4096` probes, C4, and short decode untouched. Forces one `</think>` closure at `max_tokens - eff_reserve` if still thinking so long reasoning runs preserve room for a final answer. Zero weight modification (`Unchanged = True`). |
| `DS41_ENGRAM_TINYLFU` | `1` (default `0`) | Cohorra + NVIDIA Flare (Apache-2.0) | Engram Cache | 4-hash Count-Min TinyLFU admission filter (`TinyLfuSketch` in `include/ds41_engram_hot_cache.hpp`) for Tier-2 Engram hot cache. |
| Ops, Clock Governor & Frontend | Built-in / `scripts/` | Cohorra (MIT) | Host / Frontend | Zero-spawn NVML thermal/clock governor ([`scripts/spark-clock-control.py`](scripts/spark-clock-control.py) `v11.2`: `2,520 MHz` active-band cap, `2,400 MHz` stock ceiling, fail-closed DMI detection, graceful `SIGTERM`/`SIGINT` clock restore), discrete-GPU carve-out guard, `DS41_RING_RO=0`, exact full-vocab BF16 `top_logprobs` (`1..20`, greedy `max_tokens <= 64`), and 262K `max_tokens`. |

---

## Build Instructions (CUDA 13.5.79 / `sm_121a`)

Run on an NVIDIA GB10 / DGX Spark node (Ubuntu 24.04 ARM64, NVIDIA R595 driver, side-by-side CUDA 13.5.79 toolkit — see [`docs/running.md`](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192)):

```bash
# 1. Clone cohorra-ds41-fast and our pinned Apache-2.0 SparkNet fork (Mesh ABI v3)
git clone https://github.com/Cohorra/cohorra-ds41-fast.git
git clone https://github.com/Cohorra/dgx-spark-networking.git
git -C dgx-spark-networking checkout 51733ba9937a8204cb9d40b5c7a2dd6489f6795f
cd cohorra-ds41-fast

# 2. Verify toolchain & run offline unit tests
#    Default matches docs/running.md; override if installed at /opt/cuda-13.5:
CUDA135="${CUDA135:-$HOME/toolchains/ds41-cuda135/root/usr/local/cuda-13.5}"
SPARKNET_DIR="${SPARKNET_DIR:-$PWD/../dgx-spark-networking}"
make test-all
python3 -B scripts/test_cluster_4x.py
python3 -B scripts/test_fleet_doctor.py
python3 -B scripts/spark-clock-control.py --self-test
make cuda-toolchain-check CUDA_HOME="$CUDA135" EXPECTED_NVCC="V13.5.79"

# 3. Build the CUDA SM121a engine library with RING_SLOTS=5
#    (Omit SPARKNET_DIR for switched 200 GbE RoCEv2 clusters.)
make -B -j1 lib-cuda \
  BUILD=build-135 \
  CUDA_HOME="$CUDA135" \
  RING_SLOTS=5 \
  SPARKNET_DIR="$SPARKNET_DIR" \
  NVCC_FLAGS='-std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude --ftz=false --prec-div=true --prec-sqrt=true --fmad=true -Xptxas=-v,--warn-on-spills'

# 4. Build the zero-dependency Rust API frontend
cargo build --locked --release --manifest-path front/Cargo.toml

# 5. Stage binaries (and distribute identically to all 4 ranks)
mkdir -p "$HOME/ds41-run"
install -m 755 front/target/release/ds41-serve "$HOME/ds41-run/"
install -m 644 build-135/libds41_fast.so "$HOME/ds41-run/libds41_fast.so"
(cd "$HOME/ds41-run" && sha256sum ds41-serve libds41_fast.so)
```

---

## Generic 4-Node TP=4 Launch & Clock Governance

1. Download and pack `deepseek-ai/DeepSeek-V4.1-Flash-1214` for `WORLD=4` (lossless, no weight modification) into `$HOME/models/ds41-pack-tp4` on each node per [`docs/running.md`](docs/running.md#2-pin-the-checkpoint-and-pack-all-ranks).
2. *(Optional / Recommended for reproducible GB10 thermal governance)* Run [`scripts/spark-clock-control.py`](scripts/spark-clock-control.py) on each node (`--ceiling 2400 --boost-mhz 2520`, see systemd unit example in script docstring).
3. Configure your four node SSH aliases and RoCE/management IPs (`<NODE0_IP>..<NODE3_IP>`) and launch with [`scripts/launch_tp4_lossless.sh`](scripts/launch_tp4_lossless.sh):

```bash
# Preview generated cluster.conf without launching:
DS41_HOSTS="node0 node1 node2 node3" \
DS41_NODE0_IP="<NODE0_IP>" \
DS41_NODE1_IP="<NODE1_IP>" \
DS41_NODE2_IP="<NODE2_IP>" \
DS41_NODE3_IP="<NODE3_IP>" \
MODEL_PACK_DIR="$HOME/models/ds41-pack-tp4" \
CUDA135_LIB_DIR="${CUDA135:-$HOME/toolchains/ds41-cuda135/root/usr/local/cuda-13.5}/targets/sbsa-linux/lib" \
SPARKNET_MAP="/abs/path/to/nodes-ring4.json" \
scripts/launch_tp4_lossless.sh --dry-run

# Launch 4-node lossless TP=4 server (omit --dry-run):
#   - Set DS41_NVME_KV=0 to disable unencrypted local NVMe KV cache persistence.
#   - Set DS41_THINKING_RESERVE_TOKENS=0 to disable the opt-in long-thinking output budget guard.
DS41_HOSTS="node0 node1 node2 node3" \
DS41_NODE0_IP="<NODE0_IP>" \
DS41_NODE1_IP="<NODE1_IP>" \
DS41_NODE2_IP="<NODE2_IP>" \
DS41_NODE3_IP="<NODE3_IP>" \
MODEL_PACK_DIR="$HOME/models/ds41-pack-tp4" \
CUDA135_LIB_DIR="${CUDA135:-$HOME/toolchains/ds41-cuda135/root/usr/local/cuda-13.5}/targets/sbsa-linux/lib" \
SPARKNET_MAP="/abs/path/to/nodes-ring4.json" \
scripts/launch_tp4_lossless.sh

# Cleanly stop the 4-node cluster:
DS41_HOSTS="node0 node1 node2 node3" scripts/launch_tp4_lossless.sh --stop
```

Omit `SPARKNET_MAP` for switched 200 GbE RoCEv2 clusters. See [`docs/switchless-ring.md`](docs/switchless-ring.md) and [`docs/tp4.md`](docs/tp4.md).

---

## SparkModelBench Protocol 5 Disclosure

All disclosures required by SparkModelBench `SUBMISSIONS.md` are tracked in [`submission/entry.template.json`](submission/entry.template.json), with verified per-run scores, cards, and artifact SHA-256 receipts published on the [`v1.0.0` GitHub Release](https://github.com/Cohorra/cohorra-ds41-fast/releases/tag/v1.0.0) and [SparkModelBench](https://github.com/Enntity/sparkmodelbench):

| Field | Disclosure |
| :--- | :--- |
| **Package / Display** | `Cohorra/cohorra-ds41-fast` · `Cohorra ds41-fast v1.0.0 (Lossless)` (`Cohorra`) |
| **Immediate Upstream (`base_engine`)** | `knapcio/ds41-fast v0.18.0` (`45a2f1b4c082b6e1d262fb5b69d78c45d9068dd8`) + selective post-`v0.18.0` TP4 safety/ops cherry-picks |
| **Hardware & Topology** | `4× GB10 (2× DGX Spark + 1× ASUS GX10 + 1× Acer GN100, TP4 Ring)` (`hardware_group: "4× DGX Spark"`, 128 GB unified LPDDR5X each, 512 GB total), switchless 200 Gb/s ConnectX-7 RoCEv2 ring (`Cohorra/dgx-spark-networking @ 51733ba9937a8204cb9d40b5c7a2dd6489f6795f`, Mesh ABI v3, hop-1 SQ drain, Peterson `mesh_wake`, `IDLE_SLEEP_US=0`, strict PCIe ordering `DS41_RING_RO=0`, `RING_SLOTS=5`, `DS41_RING_RT_PRIO=10`, 2 MiB THP RDMA host buffers) |
| **GPU Clock Policy** | `gpu_clock_capped: true`, `gpu_clock_limit_mhz: 2520` via [`scripts/spark-clock-control.py`](scripts/spark-clock-control.py) `v11.2` (`2,400 MHz` stock ceiling, `2,520 MHz` active-band steady decode boost, `2,200 MHz` heavy-prefill knee, fail-closed FE DMI detection) |
| **Checkpoint & Precision** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (HF commit `8108c1f477ea`, `checkpoint_use: "as_shipped"`, `precision: {"target": "native", "kv": "exact"}`: native FP8 dense + MXFP4 routed experts, exact native FP8 window + 288 B packed FP4 compressed KV via `DS41_KV_PACKED_ONLY=1`) |
| **Prefill Fast-Path** | `DS41_FORCE_PREFILL_FAST=31` (upstream `knapcio` bit-16 `sp256`: `0-ULP` bit-exact on text; `256..639`-row image chunks route via SP prefill; SMB 224×224 vision probes are `230` total prompt rows [`184` image tokens + `46` text tokens, `< 256`]) |
| **Speculative Drafting** | Draft-only cyclic-sharded BF16-scale MXFP4 vocab pruning (`DS41_DSPARK_VOCAB_PRUNE=1`), FlashMLA TC DSpark attention (`DS41_DSPARK_TC_ATTN=1`, gated `M_cur <= 16`), lossless `B == 1` wide PLD/SAM (`DS41_C1_WIDE_DRAFT_15=1`), zero-VRAM per-request template/numeric-delta suffix drafter (`DS41_C1_TEMPLATE_DRAFT=1`), and `DS41_YTREE_FORK_CONT=0`; 100% verified by exact unmodified target model (`TVD = 0.0`, `BINV = 1`) |
| **Output Budget Guard** | Opt-in rank-0 `DS41_THINKING_RESERVE_TOKENS=4096` (`DS41_THINKING_RESERVE_MIN_MAX_TOKENS=8192`, `DS41_THINKING_RESERVE_MAX_PCT=25`; `0` to disable). Strictly inactive for `max_tokens < 8192` (all `<= 4096` probes/C4/decode untouched), non-thinking requests, and `ignore_eos=true`. Zero weight modification (`Unchanged = True`). |
| **Prefix Caching & Limits** | General-purpose prefix cache enabled (zero benchmark shortcuts or priming); `1,048,576` max context (`DS41_MAX_MODEL_LEN=1048576`), `20,971,520` KV pool tokens, `64` slots, optional `32 GiB` NVMe KV tier (`DS41_NVME_KV=1`; pass `DS41_NVME_KV=0` to disable) |
| **Capabilities (Full Features)** | All 6 native capabilities enabled on one continuous endpoint (`chat`, `context`, `reasoning`, `text`, `tools`, `vision`); identical target weights, exact KV path, and `BINV=1` math across prompt NLL scoring and generation |

---

## Documentation

- [`docs/running.md`](docs/running.md) — Full build, checkpoint packing, and cluster operations guide
- [`docs/tp4.md`](docs/tp4.md) / [`docs/switchless-ring.md`](docs/switchless-ring.md) — Switched and switchless-ring 4-node cabling & setup
- [`docs/tuning.md`](docs/tuning.md) — Complete runtime environment variable reference (including Cohorra Extensions and PTX ISA Ch. 8 Base Causality notes for `DS41_AR_FENCE1`)
- [`docs/quality.md`](docs/quality.md) — Lossless math, `BINV=1`, and Cohorra TP4 verification guarantees
- [`docs/vision.md`](docs/vision.md) — Native Vision configuration
- [`CHANGELOG.md`](CHANGELOG.md) — Release history (`v1.0.0` and upstream `v0.18.0` lineage)
- [`NOTICE`](NOTICE) & [`CREDITS.md`](CREDITS.md) — Full upstream, academic, Apache-2.0 §4(d), and MIT third-party notices

## License

Released under the [MIT License](LICENSE) (`Copyright (c) 2026 ds41-fast contributors` and `Copyright (c) 2026 Cohorra`) as an MIT-licensed fork of `knapcio/ds41-fast` (`v0.18.0` + selective post-`v0.18.0` TP4 cherry-picks) incorporating Apache-2.0 adapted components. Full third-party notices and license texts are preserved in [`NOTICE`](NOTICE), [`CREDITS.md`](CREDITS.md), [`THIRD_PARTY_LICENSES/Apache-2.0-Flare.txt`](THIRD_PARTY_LICENSES/Apache-2.0-Flare.txt), and [`THIRD_PARTY_LICENSES/Apache-2.0-Aldrise.txt`](THIRD_PARTY_LICENSES/Apache-2.0-Aldrise.txt). Our switchless RoCE transport fork [`Cohorra/dgx-spark-networking`](https://github.com/Cohorra/dgx-spark-networking) is licensed separately under Apache-2.0. DeepSeek-V4.1-Flash-1214 model weights are downloaded separately from Hugging Face under their upstream license.
