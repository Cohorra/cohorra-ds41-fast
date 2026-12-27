// SPDX-License-Identifier: Apache-2.0
#pragma once

// ============================================================================
// include/ds41_dspark_vocab_prune.cuh — Draft-Only Cyclic-Sharded Lossless
//   Vocab Pruning CUDA Kernels (Blackwell sm_121a — Zero Register Spills,
//   Zero BF16 Refine, Single-Pass W4+S_bf16 Read Across M = 1..64)
//
// Modified by Cohorra (2026): zero-spill sm_121a wide<3,4> kernels, cyclic-
// sharded TP1-TP4 draft head, and dynamic OOV ring integration
// (see THIRD_PARTY_LICENSES/Apache-2.0-Aldrise.txt and CREDITS.md).
//
// Attribution:
//   - Per-block-32 BF16-scaled MXFP4 draft head (`2^122` BF16 scale bias +
//     `16.0f` FP32 epilogue post-scale, 32-step MSE search) adapted from
//     `Aldrise/aldrise-dsv41-spark-quant` (Apache-2.0):
//       Copyright 2026 Aldridge Research in Intelligent Systems Engineering (ALDRISE)
//   - Register E2M1-to-BF16 widening helper and split-K BF16 Tensor-Core GEMV
//     tile layout adapted from MiaAI-Lab's MIT-licensed `gemv_fp4.cu`
//     (`Copyright (c) 2026 Andy Shu`).
// ============================================================================

#include "ds41_dspark_vocab_prune.hpp"
#include "ds41_fp4_e2m1.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ds41::dspark_vocab_prune::cuda {

namespace detail {

__device__ __forceinline__ uint4 ldg_stream128(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// 16 E2M1 nibbles (8 bytes in lo, hi) -> 8 bf16x2 words of e2m1(nibble) * s_eff * 2^-4,
// where s_bf16_u16 = bf16(best_s * 2^122) with best_s <= 63.5f.
// FP32 epilogue multiplies once by kBf16PostScale (16.0f = 2^4) to recover exact scale.
__device__ __forceinline__ void widen16_fp4_to_bf16_bf16sc(
    uint32_t lo, uint32_t hi, uint16_t s_bf16_u16, uint32_t (&o)[8]
) {
    const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16(s_bf16_u16));
    const uint32_t v[2] = {lo, hi};
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t w4 = v[h] >> 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t y = __byte_perm(
                v[h], w4, ((4 + j) << 12) | ((4 + j) << 8) | (j << 4) | j);
            uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
            __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&b), f);
            o[4 * h + j] = *reinterpret_cast<uint32_t*>(&r);
        }
    }
}

// Warp-level (1 warp per block-32, 1 float val per lane) 32-step MSE quantizer ->
// tiled E2M1 + tiled BF16(best_s * 2^122). Zero local arrays, zero register spills.
__device__ __forceinline__ void quant_block32_warp_to_tiled_bf16sc(
    float val,
    int dst_row,
    int kb,
    int K,
    uint8_t* __restrict__ W_tiled,
    uint16_t* __restrict__ S_bf16,
    uint32_t* __restrict__ err_flag
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint32_t non_finite_mask = __ballot_sync(0xFFFFFFFFu, !isfinite(val));
    if (non_finite_mask != 0u) {
        if (lane == 0 && err_flag != nullptr) {
            atomicExch(err_flag, 1u);
        }
        return;
    }

    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    uint16_t best_s16 = 0u;
    float best_inv = 0.0f;
    if (amax > 0.0f) {
        float s_max = amax * (1.0f / 6.0f);
        if (s_max > kBf16MaxBestScale) s_max = kBf16MaxBestScale;
        float best_err = 3.402823466e38f;
        #pragma unroll 1
        for (int step = 0; step < 32; ++step) {
            const float frac = 1.0f - (0.5f / 31.0f) * static_cast<float>(step);
            float cand_s = s_max * frac;
            if (cand_s > kBf16MaxBestScale) cand_s = kBf16MaxBestScale;
            const uint16_t cand_s16 = __bfloat16_as_ushort(
                __float2bfloat16_rn(cand_s * kBf16ScaleBias));
            const float s_eff =
                __bfloat162float(__ushort_as_bfloat16(cand_s16)) * kBf16InvScaleBias;
            if (!(s_eff > 0.0f)) continue;
            const float inv_s = 1.0f / s_eff;
            const float q = ds41::quant_fp4_e2m1_scalar(val * inv_s) * s_eff;
            const float diff = val - q;
            float err = diff * diff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                err += __shfl_xor_sync(0xFFFFFFFFu, err, off);
            }
            if (err < best_err) {
                best_err = err;
                best_s16 = cand_s16;
                best_inv = inv_s;
            }
        }
    }

    const uint32_t nib = (best_inv > 0.0f)
                             ? static_cast<uint32_t>(ds41::encode_fp4_e2m1_nibble(val * best_inv))
                             : 0u;
    const uint32_t nib_hi = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
    const uint32_t b0 = (nib & 0xFu) | ((nib_hi & 0xFu) << 4);
    const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 4);
    const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 6);
    const uint32_t word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

    const int    J    = K >> 7;
    const size_t tile = static_cast<size_t>(dst_row >> 3) * J + static_cast<size_t>(kb >> 2);
    const int    g    = dst_row & 7;
    const int    sub  = kb & 3;
    const int    h    = sub >> 1;
    const int    t0   = (sub & 1) * 2;

    if ((lane & 7) == 0) {
        uint8_t* dst = W_tiled + tile * 512u + static_cast<size_t>(g) * 64u;
        const int which_t = t0 + (lane >> 4);
        const int which_w = (lane >> 3) & 1;
        reinterpret_cast<uint32_t*>(dst + which_t * 16 + h * 8)[which_w] = word;
    }
    if (lane == 0) {
        S_bf16[tile * 32u + static_cast<size_t>(g) * 4u + sub] = best_s16;
    }
}

// Warp-level per-row symmetric INT8 Markov-256 quantizer (exact parity with
// dspark_quant_mk_head_bf16_to_i8_kernel in ds41_dspark_diet_cuda.cuh).
__device__ __forceinline__ void quant_mk_row_warp_to_i8(
    const __nv_bfloat16* __restrict__ mk_head_bf16,
    int mk_head_rows,
    int src_row,
    int dst_row,
    int8_t* __restrict__ out_w_i8,
    float* __restrict__ out_row_scale,
    int D_mk
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n8   = D_mk >> 3;
    float amax = 0.0f;

    for (int d8 = lane; d8 < n8; d8 += 32) {
        if (src_row >= 0 && src_row < mk_head_rows) {
            const uint4 hv = __ldg(
                reinterpret_cast<const uint4*>(
                    mk_head_bf16 + static_cast<size_t>(src_row) * D_mk) + d8);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
            amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    const float scale     = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
        out_row_scale[dst_row] = scale;
    }

    auto q8 = [&](float x) -> uint32_t {
        int qi = __float2int_rn(x * inv_scale);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };

    for (int d8 = lane; d8 < n8; d8 += 32) {
        uint2 pk = make_uint2(0u, 0u);
        if (src_row >= 0 && src_row < mk_head_rows && amax > 0.0f) {
            const uint4 hv = __ldg(
                reinterpret_cast<const uint4*>(
                    mk_head_bf16 + static_cast<size_t>(src_row) * D_mk) + d8);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
            pk.x = q8(f0.x) | (q8(f0.y) << 8) | (q8(f1.x) << 16) | (q8(f1.y) << 24);
            pk.y = q8(f2.x) | (q8(f2.y) << 8) | (q8(f3.x) << 16) | (q8(f3.y) << 24);
        }
        reinterpret_cast<uint2*>(out_w_i8 + static_cast<size_t>(dst_row) * D_mk)[d8] = pk;
    }
}

} // namespace detail

// ============================================================================
// 1. Boot & Runtime DynOOV Gather / Scatter-Quant / Inject Kernels
// ============================================================================

// Gathers `count` rows of width `cols` BF16 (as uint4 = 8 BF16 elements) into
// contiguous `dst_bf16[0..count-1]` for chunked allgather_bytes.
__global__ void __launch_bounds__(256)
k_prune_gather_rows_u4(
    const __nv_bfloat16* __restrict__ src_bf16,
    int src_rows,
    const int32_t* __restrict__ src_row_indices,
    int count,
    int cols,
    __nv_bfloat16* __restrict__ dst_bf16
) {
    const int row_idx = static_cast<int>(blockIdx.y);
    if (row_idx >= count) return;
    const int n8 = cols >> 3;
    const int c8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                   static_cast<int>(threadIdx.x);
    if (c8 >= n8) return;

    const int src_row = src_row_indices[row_idx];
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (src_row >= 0 && src_row < src_rows) {
        v = __ldg(reinterpret_cast<const uint4*>(
                      src_bf16 + static_cast<size_t>(src_row) * cols) + c8);
    }
    reinterpret_cast<uint4*>(dst_bf16 + static_cast<size_t>(row_idx) * cols)[c8] = v;
}

// Boot scatter-quantizer: reads `count` rows from `src_bf16` (either contiguous chunk
// when `src_indices == nullptr`, or indexed by `src_indices[i]`), skips rows with
// `dst_indices[i] < 0`, and quantizes into tiled `(W_tiled, S_bf16)`.
// Grid: dim3(K / 128, count), Block: 128 (4 warps/CTA -> 4 blocks of 32 per CTA).
__global__ void __launch_bounds__(128, 4)
k_prune_scatter_quant_mxfp4_bf16sc(
    const __nv_bfloat16* __restrict__ src_bf16,
    int src_rows,
    const int32_t* __restrict__ src_indices, // nullptr => row i is src_bf16[i]
    const int32_t* __restrict__ dst_indices, // dst_indices[i] < 0 => skip
    int count,
    int K,
    uint8_t* __restrict__ W_tiled,
    uint16_t* __restrict__ S_bf16,
    uint32_t* __restrict__ err_flag
) {
    const int i = static_cast<int>(blockIdx.y);
    if (i >= count) return;
    const int dst_row = dst_indices[i];
    if (dst_row < 0) return;

    const int src_row = (src_indices != nullptr) ? src_indices[i] : i;
    if (src_row < 0 || src_row >= src_rows) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kb   = static_cast<int>(blockIdx.x) * 4 + warp;
    if (kb >= (K >> 5)) return;

    const float val = __bfloat162float(
        src_bf16[static_cast<size_t>(src_row) * K + kb * 32 + lane]);
    detail::quant_block32_warp_to_tiled_bf16sc(
        val, dst_row, kb, K, W_tiled, S_bf16, err_flag);
}

// Boot scatter-quantizer for Markov-256 INT8 head (supports both sharded chunk
// `src_indices == nullptr` and replicated local `dst_indices == nullptr`).
// Block: 128 (4 warps/CTA, 1 warp per row).
__global__ void __launch_bounds__(128, 4)
k_prune_scatter_quant_mk_i8(
    const __nv_bfloat16* __restrict__ src_mk_bf16,
    int src_rows,
    const int32_t* __restrict__ src_indices, // nullptr => src_row = i
    const int32_t* __restrict__ dst_indices, // nullptr => dst_row = i
    int count,
    int D_mk,
    int8_t* __restrict__ out_w_i8,
    float* __restrict__ out_row_scale
) {
    const int i = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (i >= count) return;
    const int dst_row = (dst_indices != nullptr) ? dst_indices[i] : i;
    if (dst_row < 0) return;
    const int src_row = (src_indices != nullptr) ? src_indices[i] : i;
    if (src_row < 0) return;
    detail::quant_mk_row_warp_to_i8(
        src_mk_bf16, src_rows, src_row, dst_row, out_w_i8, out_row_scale, D_mk);
}

// Runtime DynOOV head row injector: quantizes `count` local-shard BF16 rows into
// dynamic slots of `(W_tiled, S_bf16)`.
// Grid: dim3(K / 128, count), Block: 128 (4 warps/CTA).
__global__ void __launch_bounds__(128, 4)
k_prune_inject_mxfp4_bf16sc(
    const __nv_bfloat16* __restrict__ head_weight_bf16,
    int head_rows,
    const int32_t* __restrict__ dyn_src_rows,
    const int32_t* __restrict__ dyn_dst_rows,
    int count,
    int K,
    uint8_t* __restrict__ W_tiled,
    uint16_t* __restrict__ S_bf16,
    uint32_t* __restrict__ err_flag
) {
    const int i = static_cast<int>(blockIdx.y);
    if (i >= count) return;
    const int dst_row = dyn_dst_rows[i];
    const int src_row = dyn_src_rows[i];
    if (dst_row < 0 || src_row < 0 || src_row >= head_rows) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kb   = static_cast<int>(blockIdx.x) * 4 + warp;
    if (kb >= (K >> 5)) return;

    const float val = __bfloat162float(
        head_weight_bf16[static_cast<size_t>(src_row) * K + kb * 32 + lane]);
    detail::quant_block32_warp_to_tiled_bf16sc(
        val, dst_row, kb, K, W_tiled, S_bf16, err_flag);
}

// Runtime DynOOV Markov INT8 injector + atomic-free LUT slot update.
// Block: 128 (4 warps/CTA, 1 warp per injected OOV token).
__global__ void __launch_bounds__(128, 4)
k_prune_inject_mk_i8_and_lut(
    const __nv_bfloat16* __restrict__ mk_head_bf16, // nullptr if no Markov head
    int mk_head_rows,
    int mk_head_replicated, // 1 => index by gid, 0 => index by dyn_src_rows[i]
    const int32_t* __restrict__ dyn_src_rows,
    const int32_t* __restrict__ dyn_dst_rows,
    const int32_t* __restrict__ dyn_gids,
    int count,
    int D_mk,
    int8_t* __restrict__ out_mk_w_i8,
    float* __restrict__ out_mk_row_scale,
    int32_t* __restrict__ prune_to_global
) {
    const int i    = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (i >= count) return;

    const int dst_row = dyn_dst_rows[i];
    const int gid     = dyn_gids[i];
    if (dst_row < 0) return;

    if (mk_head_bf16 != nullptr && out_mk_w_i8 != nullptr && out_mk_row_scale != nullptr && D_mk > 0) {
        const int mk_src = mk_head_replicated ? gid : dyn_src_rows[i];
        detail::quant_mk_row_warp_to_i8(
            mk_head_bf16, mk_head_rows, mk_src, dst_row, out_mk_w_i8, out_mk_row_scale, D_mk);
    }
    if (lane == 0 && prune_to_global != nullptr) {
        prune_to_global[dst_row] = gid;
    }
}

// ============================================================================
// 2. Pruned Head BF16-TC GEMV/GEMM Kernels (W4 + S_bf16 Read ONCE, M=1..64)
//    Zero BF16 stripe refinement; single FP32 `* kBf16PostScale` epilogue.
// ============================================================================

template <int MT = 2, int WN = 1, int WK = 8>
__global__ void __launch_bounds__(32 * WN * WK)
k_prune_mxfp4_bf16sc_tc_r8(
    const __nv_bfloat16* __restrict__ x, int M,
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S_bf16,
    int N, int K, float* __restrict__ yf
) {
    constexpr int RB       = 8;
    constexpr int KU       = 2;
    constexpr int ROWS_CTA = WN * 8 * MT;
    __shared__ float red[WK * RB * ROWS_CTA];

    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int wi_n  = warp % WN;
    const int wi_k  = warp / WN;
    const int n_cta = static_cast<int>(blockIdx.x) * ROWS_CTA;
    const int n0    = n_cta + wi_n * 8 * MT;
    const int J     = K >> 7;
    const int j0    = (J * wi_k) / WK;
    const int j1    = (J * (wi_k + 1)) / WK;
    const bool live = g < M;

    const uint8_t*  wrow[MT];
    const uint16_t* srow[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int n = n0 + 8 * i;
        wrow[i] = W + static_cast<size_t>(n >> 3) * J * 512u + 16 * lane;
        srow[i] = S_bf16 + static_cast<size_t>(n >> 3) * J * 32u + 4 * g;
    }
    const __nv_bfloat16* xrow = x + static_cast<size_t>(live ? g : 0) * K + 16 * t;
    const int sh = 16 * (t >> 1);

    float c[MT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;

    uint4 ba[KU][MT], bb[KU][MT];
    uint2 sa[KU][MT], sb[KU][MT];
    auto load = [&](uint4 (&b)[KU][MT], uint2 (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u < j1) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    b[u][i] = detail::ldg_stream128(wrow[i] + static_cast<size_t>(j + u) * 512u);
                    s[u][i] = __ldg(reinterpret_cast<const uint2*>(
                        srow[i] + static_cast<size_t>(j + u) * 32u));
                }
            }
        }
    };
    auto comp = [&](const uint4 (&b)[KU][MT], const uint2 (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u >= j1) break;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k0 = (2 * (j + u) + h) * 64;
                uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0;
                if (live) {
                    a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
                    a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const uint16_t s16 = static_cast<uint16_t>(
                        ((h ? s[u][i].y : s[u][i].x) >> sh) & 0xFFFFu);
                    uint32_t wv[8];
                    detail::widen16_fp4_to_bf16_bf16sc(
                        h ? b[u][i].z : b[u][i].x,
                        h ? b[u][i].w : b[u][i].y,
                        s16, wv);
                    detail::mma_bf16_m16n8k16(c[i], a0.x, 0u, a0.y, 0u, wv[0], wv[1]);
                    detail::mma_bf16_m16n8k16(c[i], a0.z, 0u, a0.w, 0u, wv[2], wv[3]);
                    detail::mma_bf16_m16n8k16(c[i], a1.x, 0u, a1.y, 0u, wv[4], wv[5]);
                    detail::mma_bf16_m16n8k16(c[i], a1.z, 0u, a1.w, 0u, wv[6], wv[7]);
                }
            }
        }
    };

    load(ba, sa, j0);
    for (int j = j0; j < j1; j += 2 * KU) {
        if (j + KU < j1) load(bb, sb, j + KU);
        comp(ba, sa, j);
        if (j + KU >= j1) break;
        if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
        comp(bb, sb, j + KU);
    }

    if (live) {
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wi_n * 8 * MT + 8 * i + 2 * t;
            red[(wi_k * RB + g) * ROWS_CTA + r]     = c[i][0];
            red[(wi_k * RB + g) * ROWS_CTA + r + 1] = c[i][1];
        }
    }
    __syncthreads();
    for (int idx = static_cast<int>(threadIdx.x); idx < M * ROWS_CTA; idx += static_cast<int>(blockDim.x)) {
        const int m = idx / ROWS_CTA;
        const int r = idx - m * ROWS_CTA;
        float v = 0.0f;
        #pragma unroll
        for (int k = 0; k < WK; ++k) v += red[(k * RB + m) * ROWS_CTA + r];
        yf[static_cast<size_t>(m) * N + n_cta + r] = v * kBf16PostScale;
    }
}

template <int MT = 2, int WN = 1, int WK = 8>
__global__ void __launch_bounds__(32 * WN * WK)
k_prune_mxfp4_bf16sc_tc_r16(
    const __nv_bfloat16* __restrict__ x, int M,
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S_bf16,
    int N, int K, float* __restrict__ yf
) {
    constexpr int RB       = 16;
    constexpr int KU       = 2;
    constexpr int ROWS_CTA = WN * 8 * MT;
    __shared__ float red[WK * RB * ROWS_CTA];

    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int wi_n   = warp % WN;
    const int wi_k   = warp / WN;
    const int n_cta  = static_cast<int>(blockIdx.x) * ROWS_CTA;
    const int n0     = n_cta + wi_n * 8 * MT;
    const int J      = K >> 7;
    const int j0     = (J * wi_k) / WK;
    const int j1     = (J * (wi_k + 1)) / WK;
    const bool live  = g < M;
    const bool live2 = (g + 8) < M;

    const uint8_t*  wrow[MT];
    const uint16_t* srow[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int n = n0 + 8 * i;
        wrow[i] = W + static_cast<size_t>(n >> 3) * J * 512u + 16 * lane;
        srow[i] = S_bf16 + static_cast<size_t>(n >> 3) * J * 32u + 4 * g;
    }
    const __nv_bfloat16* xrow  = x + static_cast<size_t>(live  ? g     : 0) * K + 16 * t;
    const __nv_bfloat16* xrow2 = x + static_cast<size_t>(live2 ? g + 8 : 0) * K + 16 * t;
    const int sh = 16 * (t >> 1);

    float c[MT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;

    uint4 ba[KU][MT], bb[KU][MT];
    uint2 sa[KU][MT], sb[KU][MT];
    auto load = [&](uint4 (&b)[KU][MT], uint2 (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u < j1) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    b[u][i] = detail::ldg_stream128(wrow[i] + static_cast<size_t>(j + u) * 512u);
                    s[u][i] = __ldg(reinterpret_cast<const uint2*>(
                        srow[i] + static_cast<size_t>(j + u) * 32u));
                }
            }
        }
    };
    auto comp = [&](const uint4 (&b)[KU][MT], const uint2 (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u >= j1) break;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k0 = (2 * (j + u) + h) * 64;
                uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0, b0 = a0, b1 = a0;
                if (live) {
                    a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
                    a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
                }
                if (live2) {
                    b0 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0));
                    b1 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0 + 8));
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const uint16_t s16 = static_cast<uint16_t>(
                        ((h ? s[u][i].y : s[u][i].x) >> sh) & 0xFFFFu);
                    uint32_t wv[8];
                    detail::widen16_fp4_to_bf16_bf16sc(
                        h ? b[u][i].z : b[u][i].x,
                        h ? b[u][i].w : b[u][i].y,
                        s16, wv);
                    detail::mma_bf16_m16n8k16(c[i], a0.x, b0.x, a0.y, b0.y, wv[0], wv[1]);
                    detail::mma_bf16_m16n8k16(c[i], a0.z, b0.z, a0.w, b0.w, wv[2], wv[3]);
                    detail::mma_bf16_m16n8k16(c[i], a1.x, b1.x, a1.y, b1.y, wv[4], wv[5]);
                    detail::mma_bf16_m16n8k16(c[i], a1.z, b1.z, a1.w, b1.w, wv[6], wv[7]);
                }
            }
        }
    };

    load(ba, sa, j0);
    for (int j = j0; j < j1; j += 2 * KU) {
        if (j + KU < j1) load(bb, sb, j + KU);
        comp(ba, sa, j);
        if (j + KU >= j1) break;
        if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
        comp(bb, sb, j + KU);
    }

    if (live) {
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wi_n * 8 * MT + 8 * i + 2 * t;
            red[(wi_k * RB + g) * ROWS_CTA + r]     = c[i][0];
            red[(wi_k * RB + g) * ROWS_CTA + r + 1] = c[i][1];
        }
    }
    if (live2) {
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wi_n * 8 * MT + 8 * i + 2 * t;
            red[(wi_k * RB + g + 8) * ROWS_CTA + r]     = c[i][2];
            red[(wi_k * RB + g + 8) * ROWS_CTA + r + 1] = c[i][3];
        }
    }
    __syncthreads();
    for (int idx = static_cast<int>(threadIdx.x); idx < M * ROWS_CTA; idx += static_cast<int>(blockDim.x)) {
        const int m = idx / ROWS_CTA;
        const int r = idx - m * ROWS_CTA;
        float v = 0.0f;
        #pragma unroll
        for (int k = 0; k < WK; ++k) v += red[(k * RB + m) * ROWS_CTA + r];
        yf[static_cast<size_t>(m) * N + n_cta + r] = v * kBf16PostScale;
    }
}

// Wide BF16-TC kernel for M in [17..64]: MT=1, ROWS_CTA=8, M_TILES in {2,3,4}.
// Loads and widens W4 + S_bf16 ONCE per (u, h) and reuses across all M_TILES.
// __launch_bounds__(256, M_TILES <= 2 ? 2 : 1) keeps 2 CTAs/SM at M<=32 and 0 spills at M=33..64.
template <int M_TILES, int WK = 8>
__global__ void __launch_bounds__(256, M_TILES <= 2 ? 2 : 1)
k_prune_mxfp4_bf16sc_tc_wide(
    const __nv_bfloat16* __restrict__ x, int M,
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S_bf16,
    int N, int K, float* __restrict__ yf
) {
    static_assert(M_TILES >= 2 && M_TILES <= 4);
    static_assert(WK == 8);
    constexpr int RB       = 16 * M_TILES;
    constexpr int KU       = 2;
    constexpr int ROWS_CTA = 8;
    __shared__ float red[WK * RB * ROWS_CTA];

    const int wi_k  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int n_cta = static_cast<int>(blockIdx.x) * ROWS_CTA;
    const int J     = K >> 7;
    const int j0    = (J * wi_k) / WK;
    const int j1    = (J * (wi_k + 1)) / WK;

    const uint8_t*  wrow = W + static_cast<size_t>(n_cta >> 3) * J * 512u + 16 * lane;
    const uint16_t* srow = S_bf16 + static_cast<size_t>(n_cta >> 3) * J * 32u + 4 * g;
    const int sh = 16 * (t >> 1);

    float c[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        c[mt][0] = c[mt][1] = c[mt][2] = c[mt][3] = 0.0f;
    }

    uint4 ba[KU], bb[KU];
    uint2 sa[KU], sb[KU];
    auto load = [&](uint4 (&b)[KU], uint2 (&s)[KU], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u < j1) {
                b[u] = detail::ldg_stream128(wrow + static_cast<size_t>(j + u) * 512u);
                s[u] = __ldg(reinterpret_cast<const uint2*>(
                    srow + static_cast<size_t>(j + u) * 32u));
            }
        }
    };
    auto comp = [&](const uint4 (&b)[KU], const uint2 (&s)[KU], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u >= j1) break;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k0 = (2 * (j + u) + h) * 64;
                const uint16_t s16 = static_cast<uint16_t>(
                    ((h ? s[u].y : s[u].x) >> sh) & 0xFFFFu);
                uint32_t wv[8];
                detail::widen16_fp4_to_bf16_bf16sc(
                    h ? b[u].z : b[u].x,
                    h ? b[u].w : b[u].y,
                    s16, wv);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int m_lo = mt * 16 + g;
                    const int m_hi = mt * 16 + g + 8;
                    uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0, b0 = a0, b1 = a0;
                    if (m_lo < M) {
                        const __nv_bfloat16* xr = x + static_cast<size_t>(m_lo) * K + 16 * t + k0;
                        a0 = __ldg(reinterpret_cast<const uint4*>(xr));
                        a1 = __ldg(reinterpret_cast<const uint4*>(xr + 8));
                    }
                    if (m_hi < M) {
                        const __nv_bfloat16* xr = x + static_cast<size_t>(m_hi) * K + 16 * t + k0;
                        b0 = __ldg(reinterpret_cast<const uint4*>(xr));
                        b1 = __ldg(reinterpret_cast<const uint4*>(xr + 8));
                    }
                    detail::mma_bf16_m16n8k16(c[mt], a0.x, b0.x, a0.y, b0.y, wv[0], wv[1]);
                    detail::mma_bf16_m16n8k16(c[mt], a0.z, b0.z, a0.w, b0.w, wv[2], wv[3]);
                    detail::mma_bf16_m16n8k16(c[mt], a1.x, b1.x, a1.y, b1.y, wv[4], wv[5]);
                    detail::mma_bf16_m16n8k16(c[mt], a1.z, b1.z, a1.w, b1.w, wv[6], wv[7]);
                }
            }
        }
    };

    load(ba, sa, j0);
    for (int j = j0; j < j1; j += 2 * KU) {
        if (j + KU < j1) load(bb, sb, j + KU);
        comp(ba, sa, j);
        if (j + KU >= j1) break;
        if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
        comp(bb, sb, j + KU);
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m_lo = mt * 16 + g;
        const int m_hi = mt * 16 + g + 8;
        if (m_lo < M) {
            red[(wi_k * RB + m_lo) * ROWS_CTA + 2 * t]     = c[mt][0];
            red[(wi_k * RB + m_lo) * ROWS_CTA + 2 * t + 1] = c[mt][1];
        }
        if (m_hi < M) {
            red[(wi_k * RB + m_hi) * ROWS_CTA + 2 * t]     = c[mt][2];
            red[(wi_k * RB + m_hi) * ROWS_CTA + 2 * t + 1] = c[mt][3];
        }
    }
    __syncthreads();
    for (int idx = static_cast<int>(threadIdx.x); idx < M * ROWS_CTA; idx += static_cast<int>(blockDim.x)) {
        const int m = idx >> 3;
        const int r = idx & 7;
        float v = 0.0f;
        #pragma unroll
        for (int k = 0; k < WK; ++k) v += red[(k * RB + m) * ROWS_CTA + r];
        yf[static_cast<size_t>(m) * N + n_cta + r] = v * kBf16PostScale;
    }
}

// ============================================================================
// 3. Public Launchers
// ============================================================================

inline cudaError_t launch_prune_gather_rows(
    const __nv_bfloat16* d_src_bf16,
    int src_rows,
    const int32_t* d_src_indices,
    int count,
    int cols,
    __nv_bfloat16* d_dst_bf16,
    cudaStream_t stream
) {
    if (count <= 0) return cudaSuccess;
    if (!d_src_bf16 || !d_src_indices || !d_dst_bf16 || src_rows <= 0 || cols <= 0 || (cols & 7) != 0) {
        return cudaErrorInvalidValue;
    }
    const int n8 = cols >> 3;
    const dim3 grid(static_cast<unsigned int>((n8 + 255) / 256), static_cast<unsigned int>(count));
    k_prune_gather_rows_u4<<<grid, 256, 0, stream>>>(
        d_src_bf16, src_rows, d_src_indices, count, cols, d_dst_bf16);
    return cudaGetLastError();
}

inline cudaError_t launch_prune_scatter_quant_mxfp4_bf16sc(
    const __nv_bfloat16* d_src_bf16,
    int src_rows,
    const int32_t* d_src_indices,
    const int32_t* d_dst_indices,
    int count,
    int K,
    uint8_t* d_w_tiled,
    uint16_t* d_s_bf16,
    uint32_t* d_err_flag,
    cudaStream_t stream
) {
    if (count <= 0) return cudaSuccess;
    if (!d_src_bf16 || !d_dst_indices || !d_w_tiled || !d_s_bf16 ||
        src_rows <= 0 || K <= 0 || (K & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(static_cast<unsigned int>(K >> 7), static_cast<unsigned int>(count));
    k_prune_scatter_quant_mxfp4_bf16sc<<<grid, 128, 0, stream>>>(
        d_src_bf16, src_rows, d_src_indices, d_dst_indices, count, K, d_w_tiled, d_s_bf16, d_err_flag);
    return cudaGetLastError();
}

inline cudaError_t launch_prune_scatter_quant_mk_i8(
    const __nv_bfloat16* d_src_mk_bf16,
    int src_rows,
    const int32_t* d_src_indices,
    const int32_t* d_dst_indices,
    int count,
    int D_mk,
    int8_t* d_out_w_i8,
    float* d_out_row_scale,
    cudaStream_t stream
) {
    if (count <= 0) return cudaSuccess;
    if (!d_src_mk_bf16 || !d_out_w_i8 || !d_out_row_scale ||
        src_rows <= 0 || D_mk <= 0 || (D_mk & 7) != 0) {
        return cudaErrorInvalidValue;
    }
    const unsigned int grid = static_cast<unsigned int>((count + 3) / 4);
    k_prune_scatter_quant_mk_i8<<<grid, 128, 0, stream>>>(
        d_src_mk_bf16, src_rows, d_src_indices, d_dst_indices, count, D_mk, d_out_w_i8, d_out_row_scale);
    return cudaGetLastError();
}

inline cudaError_t launch_prune_inject_dyn_oov(
    const __nv_bfloat16* d_head_bf16,
    int head_rows,
    const __nv_bfloat16* d_mk_head_bf16,
    int mk_head_rows,
    bool mk_head_replicated,
    const int32_t* d_dyn_src_rows,
    const int32_t* d_dyn_dst_rows,
    const int32_t* d_dyn_gids,
    int count,
    int K,
    int D_mk,
    uint8_t* d_w_tiled,
    uint16_t* d_s_bf16,
    int8_t* d_mk_w_i8,
    float* d_mk_row_scale,
    int32_t* d_prune_to_global,
    uint32_t* d_err_flag,
    cudaStream_t stream
) {
    if (count <= 0) return cudaSuccess;
    if (!d_head_bf16 || !d_dyn_src_rows || !d_dyn_dst_rows || !d_dyn_gids ||
        !d_w_tiled || !d_s_bf16 || !d_prune_to_global ||
        head_rows <= 0 || K <= 0 || (K & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid_h(static_cast<unsigned int>(K >> 7), static_cast<unsigned int>(count));
    k_prune_inject_mxfp4_bf16sc<<<grid_h, 128, 0, stream>>>(
        d_head_bf16, head_rows, d_dyn_src_rows, d_dyn_dst_rows,
        count, K, d_w_tiled, d_s_bf16, d_err_flag);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const unsigned int grid_m = static_cast<unsigned int>((count + 3) / 4);
    k_prune_inject_mk_i8_and_lut<<<grid_m, 128, 0, stream>>>(
        d_mk_head_bf16, mk_head_rows, mk_head_replicated ? 1 : 0,
        d_dyn_src_rows, d_dyn_dst_rows, d_dyn_gids, count, D_mk,
        d_mk_w_i8, d_mk_row_scale, d_prune_to_global);
    return cudaGetLastError();
}

inline bool launch_pruned_mxfp4_draft_head(
    const __nv_bfloat16* d_x,
    const DeviceView& head,
    float* d_y,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    if (!d_x || !head.valid() || !d_y || M <= 0 ||
        head.v_loc != N || head.hidden != K || !shape_valid(N, K) ||
        ((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(head.w4) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(head.s_bf16) & 7u) != 0u)) {
        return false;
    }

    for (int m0 = 0; m0 < M; m0 += 64) {
        const int chunk = (M - m0 < 64) ? (M - m0) : 64;
        const __nv_bfloat16* x_chunk = d_x + static_cast<size_t>(m0) * K;
        float*               y_chunk = d_y + static_cast<size_t>(m0) * N;
        if (chunk <= 8) {
            const dim3 grid(static_cast<unsigned int>(N / 16));
            k_prune_mxfp4_bf16sc_tc_r8<2, 1, 8><<<grid, 256, 0, stream>>>(
                x_chunk, chunk, head.w4, head.s_bf16, N, K, y_chunk);
        } else if (chunk <= 16) {
            const dim3 grid(static_cast<unsigned int>(N / 16));
            k_prune_mxfp4_bf16sc_tc_r16<2, 1, 8><<<grid, 256, 0, stream>>>(
                x_chunk, chunk, head.w4, head.s_bf16, N, K, y_chunk);
        } else if (chunk <= 32) {
            const dim3 grid(static_cast<unsigned int>(N / 8));
            k_prune_mxfp4_bf16sc_tc_wide<2, 8><<<grid, 256, 0, stream>>>(
                x_chunk, chunk, head.w4, head.s_bf16, N, K, y_chunk);
        } else if (chunk <= 48) {
            const dim3 grid(static_cast<unsigned int>(N / 8));
            k_prune_mxfp4_bf16sc_tc_wide<3, 8><<<grid, 256, 0, stream>>>(
                x_chunk, chunk, head.w4, head.s_bf16, N, K, y_chunk);
        } else {
            const dim3 grid(static_cast<unsigned int>(N / 8));
            k_prune_mxfp4_bf16sc_tc_wide<4, 8><<<grid, 256, 0, stream>>>(
                x_chunk, chunk, head.w4, head.s_bf16, N, K, y_chunk);
        }
    }
    return true;
}

} // namespace ds41::dspark_vocab_prune::cuda
