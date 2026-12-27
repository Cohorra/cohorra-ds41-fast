# Credits & Acknowledgments

`ds41-fast` is an independent implementation in C++17, CUDA (`sm_121a`), `libibverbs` and zero-dependency Rust, except for explicitly attributed third-party components noted below. It builds on the open weights, specifications, research, contributions and tools below.

## Models, Formats & Platform

- **DeepSeek AI** ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)) — Model weights, tokenizer, official DSML chat encoding (`encoding/encoding.py`) and architecture: CED MoE, CSA2 sparse attention, mHC, Engram lookup tables and DSpark multi-token prediction. You download the weights from Hugging Face. They are not distributed here.
- **NVIDIA** ([DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/), [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference)) — The GB10 platform, CUDA Toolkit and ConnectX-7 RoCE stack. `hyperflare-inference` demonstrated Python-free Rust serving over precompiled GB10 CUDA engines.
- **Immediate Upstream — [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast)** (MIT) — `Cohorra/cohorra-ds41-fast` forks `knapcio/ds41-fast v0.18.0` (`45a2f1b4c082b6e1d262fb5b69d78c45d9068dd8`) and selectively cherry-picks post-`v0.18.0` TP4 safety, startup socket/agreement hardening, ring fault-latching, GB10 display carve-out (`include/ds41_gb10_display_carveout.hpp`, `src/gb10_display_carveout.cpp`), and cluster diagnostics (`scripts/fleet-doctor.py`, `scripts/memguard.sh`) from PR #64 and `v0.19.0` (`471610fe`), preserving all upstream attribution headers verbatim.
- **`kimi-fast` and `kimi-sim-v2`** ([`knapcio/kimi-fast`](https://github.com/knapcio/kimi-fast)) — Earlier GB10 engine and cycle simulator. They informed the rank-pack format, Rust frontend, unified-memory budgeting, `io_uring` slab streaming and simulator calibration.

- **NVIDIA Flare** (Apache-2.0, full license text in [`THIRD_PARTY_LICENSES/Apache-2.0-Flare.txt`](THIRD_PARTY_LICENSES/Apache-2.0-Flare.txt)) — `TinyLfuSketch` in `include/ds41_engram_hot_cache.hpp` is adapted in C++17 from Flare's Rust `Frequency` 4-hash Count-Min Sketch (`helios/src/engram/cache.rs`), modified for per-shard mutex synchronization, `ds41::engram::hash_engram_key()` hashing, and hard Tier-2 memory-budget accounting. Upstream `NOTICE`:
  - `Flare`
  - `Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.`
  - `Copyright 2026 Flare community contributors`
- **ALDRISE (`Aldrise/aldrise-dsv41-spark-quant`)** (Apache-2.0, full license text in [`THIRD_PARTY_LICENSES/Apache-2.0-Aldrise.txt`](THIRD_PARTY_LICENSES/Apache-2.0-Aldrise.txt)) — Originated the opt-in draft-only BF16-scaled MXFP4 vocab-pruned draft head (`DS41_DSPARK_VOCAB_PRUNE`, `include/ds41_dspark_vocab_prune.hpp`, `include/ds41_dspark_vocab_prune.cuh`, including the `2^122` BF16 scale bias + `16.0f` post-scale widening and 32-step MSE quantization search) and the opt-in FlashMLA Tensor-Core DSpark bidirectional attention kernel (`DS41_DSPARK_TC_ATTN`, `src/runtime/18_dspark_kernels.cuh`, adapted from `k_dspark_sparse_attn_tc` for circular `win_start`, `unpack_dspark_window`, `q_blk`, and external RoPE), adapted here for cyclic-sharded TP1–TP4 draft execution and zero-RDMA dynamic OOV injection. Upstream `NOTICE`:
  - `Copyright 2026 Aldridge Research in Intelligent Systems Engineering (ALDRISE)`
- **DeepSeek DeepGEMM and TileKernels** (MIT) — The router's sorted-four top-6 selection follows DeepGEMM's Mega Gate epilogue (`sm100_mega_gate.cuh`), and the Engram gate's precomputed `q_weight * k_weight` follows TileKernels' `engram_fused_weight`. Both are reimplemented here with this engine's integer keys, tie rules and FP64 summation order (`include/ds41_decode_fused.cuh`, `include/ds41_engram_gate.cuh`).

## DGX Spark Community & Prior Work

Thank you to the DGX Spark builders who published their code, notes and measurements:

- **Andy Shu (`@blaesus`)** ([`blaesus/dsgb10`](https://github.com/blaesus/dsgb10)) — Pioneered standalone C++/CUDA serving of DeepSeek-V4.1-Flash on 4× DGX Spark over raw ConnectX-7 RoCE. Inspired the framework-free engine, RoCE ring collectives and unified-memory layout.
- **Jason ([`@jasonchen18616`](https://github.com/jasonchen18616))** ([`jasonchen18616/dsgb10`](https://github.com/jasonchen18616/dsgb10)) — Author of the native-vision and agent-workload fork of dsgb10. Its Responses API, with conversation history held as immutable segments shared between branches, is the model for our [Responses API](docs/running.md#responses-api) store. Reimplemented here without external crates.
- **Patrick Moorhead (`@Picom-code`)** ([`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)) — Extended 4× DGX Spark serving to multi-user concurrency, 1M context, wide-step batching, copy/carryover drafting and exact batch invariance. Twelve of its public kernel and step timings calibrate the offline simulator (`sim/ds41sim`).
- **MiaAI-Lab** ([`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) [MIT], [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) [Apache-2.0]) & **`@krunkosaurus` (Apache-2.0)** — Published 4× DGX Spark serving recipes and community benchmarks, wrote `sparkDash` ([below](#benchmarking-evaluation--runtime-stack)), and originated the two-tier unified-memory watchdog (`scripts/memguard.sh`, with `@krunkosaurus`'s locale-safe `LC_ALL=C` arithmetic and timing, Apache-2.0) and automated pre-flight host & RoCE diagnostics (`scripts/fleet-doctor.py`, Apache-2.0) carried from upstream `knapcio/ds41-fast`. The v0.7.9 L2 prefetch in the decode wait windows and during the attention core (`DS41_L2PF_WINDOWS`, `DS41_ATTN_WINDOW_L2PF`) follows the window plan of its engine's paced prefetch ([`l2pf.cu`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/blob/20e3874/ds41f-4xgx10-switchless/engine/kernels/l2pf.cu), read at `20e3874`, v1.5.2). The two prefetch parts of early decode work (`DS41_EARLY_WORK` bits `4` and `8`) extend it to two more idle gaps. The post-arrival continuation (bit `16` of `DS41_L2PF_WINDOWS`) follows its commit `fab1e46`. The implementation here is our own. That file in turn credits the paced one-block prefetch of [`bertholomus/TensorFold`](https://github.com/bertholomus/TensorFold), as used in [`sudoingX/dgx-spark-deepseek-v41`](https://github.com/sudoingX/dgx-spark-deepseek-v41). The MiaAI-Lab engine builds on `blaesus/dsgb10` and `Picom-code/pico-dgx-ds4` (above). Its deadline-gated verified publish (v1.6, commit `e6f8d01`) inspired early first tokens (`DS41_EARLY_PUBLISH`, `include/ds41_early_publish.hpp`). Their engine also showed two safeguards reimplemented here: tool-call markers authenticated by token ID, and quarantine of a request with non-finite values. The optional NVMe prefix-cache tier (`DS41_NVME_KV`) follows the design of the disk-backed session store in their engine and its Andy Shu / Pico lineage: one preallocated private file per rank, `O_DIRECT`, pinned staging with a writer thread, block checksums and sessions kept across a planned stop. The rank-sharded attention mHC projection (`DS41_MHC_SHARDED`, `include/ds41_mhc_sharded.hpp`) was inspired by the rank-sharded mHC idea in their engine (MIT); the exact 3-group FP32 split40 layout, Direct-MR wave-synchronized transport and implementation here are independent. `include/ds41_dspark_vocab_prune.cuh` adapts the register E2M1-to-BF16 widening helper (`widen16_fp4`) and split-K BF16 Tensor-Core GEMV tile layout from their MIT-licensed `gemv_fp4.cu`.
- **Christopher Owen (`@christopherowen`)** ([`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking), [`christopherowen/spark-ds41f-rattle`](https://github.com/christopherowen/spark-ds41f-rattle)) — Built an independent DeepSeek-V4.1-Flash engine and the Apache-2.0 `dgx-spark-networking` (`sparknet`) switchless RoCE library (also maintained with Cohorra's Mesh ABI v3 lockless Thread Domain / `CQ_EX`, hop-1 SQ drain, Peterson `mesh_wake`, `IDLE_SLEEP_US=0`, and ARM64 `dmb osh`/`dmb oshld` barrier additions in [`Cohorra/dgx-spark-networking`](https://github.com/Cohorra/dgx-spark-networking)). Originated the GB10 RM display scanout carve-out reclamation technique (`display_carveout.py`, Apache-2.0) and original `fleet-doctor` pack-header integrity check carried in upstream `knapcio/ds41-fast` (`include/ds41_gb10_display_carveout.hpp`, `src/gb10_display_carveout.cpp`, `scripts/fleet-doctor.py`). Contributed the opt-in [switchless ring transport](docs/switchless-ring.md) (PR&nbsp;#6), the shared-expert BF16 SwiGLU parity fix (PR&nbsp;#7), the three-node switchless ring architecture &amp; contribution (PR&nbsp;#49), and comprehensive formal-verification and differential-testing bug reports (`spark-ds41f-rattle/docs/ds41-fast-bugs.md`, `#1–#34`) covering GPU memory ordering, CUDA shared-memory races, KV/NVMe crash recovery, RDMA fault handling, tokenizer/DSML edge cases, and image decoder security. `spark-ds41f` also inspired dual stock + Weightless GLP serving (`#59`), special-token provenance, and request-level numerical quarantine.
- **Jason (`@jasonchen18616`)** ([`jasonchen18616/dsgb10`](https://github.com/jasonchen18616/dsgb10)) — **dsgb10**, a native-vision fork of MiaAI-Lab's v1.2 recipe (MIT) for agent workloads. Its incremental tool-call handling across APIs informed the streaming tool-call rules. Its text/image session forks with a reuse cap before the first differing image, content-keyed image feature cache and on-demand image paging inspired cross-modal prefix reuse and the feature cache here (`include/ds41_prefix_image.hpp`, `front/src/vision_cache.rs`). Its adaptive scheduling of long cold reads next to decoding streams ("long weave") inspired the gap target of `DS41_PREFILL_SLICE`. Independent implementations; no code was copied. dsgb10 in turn credits Andy Shu (`@blaesus`), Patrick Moorhead (`@Picom-code`) and MiaAI-Lab for the engine it builds on, and [`@Muwahhidun`](https://github.com/Muwahhidun) for cached-image scheduling work and review.
- **MiaAI-Lab and `@habituallyidle`** — Interruptible prefill and deadline accounting in `DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`, and **Christopher Owen** — deterministic layer yields in `spark-ds41f`. Both inspired `DS41_PREFILL_SLICE`, which is an independent implementation.
- **`@nickharris808`** ([`nickharris808/certhead`](https://github.com/nickharris808/certhead)) — Developed **certhead**: error-bounded low-precision LM-head screening with exact BF16 rescoring. Inspired the `0-ULP` certified INT8 and split-nibble screening in `include/ds41_cert_head_tc.hpp` and `include/ds41_pb_cert_bv.hpp`.
- **SmallTide (`@raspy135`)** ([`raspy135/SmallTide`](https://github.com/raspy135/SmallTide)) — Demonstrated lossless structural record template suffix drafting (`SMALLTIDE_SUFFIX_SPEC`). Inspired the independent, clean-room, zero-VRAM per-request structural template &amp; linear numeric-delta suffix drafter in `include/ds41_c1_template_draft.hpp` (`DS41_C1_TEMPLATE_DRAFT=1`); no code was copied.
- **Matt Suiche and the Weightless project** ([`msuiche/weightless`](https://github.com/msuiche/weightless)) — Created the **GLP (GGUF Layer Projection)** vector format and specification. Implemented clean-room here as [opt-in steering](docs/glp.md) since v0.7.0.

- **Community issue reports &amp; testing** — Thank you to `@wyiky` (issue&nbsp;#51), `@seth586` (issue&nbsp;#54), and `@pedrib` (issue&nbsp;#59, dual stock + Weightless GLP serving) for feature requests, bug reports, diagnostics, and deployment feedback.

## Algorithmic & Systems Foundations

- **DeepInfer** (DeepSeek AI, MIT) — Confidence-scheduled verification that picks the graph size with the best expected tokens per millisecond (`csrc/engine/mtp_varlen.hpp`). The concurrent verify budget in `include/ds41_profiled_budget.hpp` is an independent implementation of that objective with a frozen cost table.
- **DFlash / DSpark** ([`z-lab/dflash`](https://github.com/z-lab/dflash)) — Block-diffusion speculative drafting behind the model's native DSpark draft head.
- **SpecInfer (Miao et al.)** — Tree-attention speculative decoding and distribution-preserving residual rejection sampling (`TVD = 0.0` relative to the target model).
- **Philox4x32-10 (Salmon et al., SC11)** — Counter-based PRNG behind bit-identical FP64 Gumbel-Max verification in solo and batched decode (`include/ds41_sampler.hpp`, `include/ds41_dspark_gumbel_1ag.hpp`).
- **RadixAttention (SGLang)** — Prefix-tree KV sharing design, studied in the standalone `include/ds41_kv_database.hpp`.
- **Suffix automata and corpus suffix trees** — Exact prompt and context n-gram drafting (`include/ds41_stochastic_sam.hpp`, `include/ds41_corpus_suffix.hpp`).
- **DeepSelect** ([`deepseek-ai/DeepSelect`](https://github.com/deepseek-ai/DeepSelect), MIT, © 2025 DeepSeek) — Filtering candidates early and refining only the survivors in shared memory, adapted to the CSA2 candidate and L20 block selectors (`include/ds41_csa2_longctx.cuh`). No code copied.
- **Directional ablation ([Arditi et al.](https://arxiv.org/abs/2406.11717))** — Inference-time residual-stream projection, the basis for GLP steering (`src/ds41_glp.cpp`).

## Benchmarking, Evaluation & Runtime Stack

- **[`enntity/sparkmodelbench`](https://github.com/enntity/sparkmodelbench)** (Jason McCartney, `@jmacftw`) — SparkModelBench and SparkIndex&nbsp;2.3 multi-pillar evaluation suite (quality, fidelity/NLL, 2-hop needles, staggered concurrency, decode and prefill).
- **RigMark** (Alex Ellis) — Independent multi-node benchmark suite for local LLM serving.
- **[`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash)** — Prose decode (`×1`–`×64`) and cold prefill (`4K`–`256K`) benchmark suite.
- **[`knapcio/speedbench`](https://github.com/knapcio/speedbench)** — OpenAI-compatible speed benchmark: `quick` (30 prompts × 3 seeds, 6 categories) and `longctx` (16K and 64K).
- **[`kindlingai/realmark`](https://github.com/kindlingai/realmark)** (Kindling AI) — Multi-turn tool-calling and reasoning evaluation harness.
- **Linux `rdma-core` (`libibverbs`) and Rust `std`** — RoCEv2 RDMA transport and the HTTP/SSE server with no external crates (`front/src/`).

## Third-Party MIT Notices

`include/ds41_dspark_vocab_prune.cuh` adapts the register E2M1-to-BF16 widening helper (`widen16_fp4`) and split-K BF16 Tensor-Core GEMV tile layout from `engine/kernels/gemv_fp4.cu` in [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), which is distributed under the MIT License below:

```text
MIT License

Copyright (c) 2026 Andy Shu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
