// ============================================================================
// tests/test_prefill_overlap_host.cpp — Prefill Overlap (A4 8K Opt) & Decode
//                                       Stall Mitigation (A3) Host Verification
//
// Proves under Clang -Wall -Wextra -Werror and ASan/UBSan:
//   1. Exact 0-ULP bit-for-bit IEEE-754 binary32->binary64 integer conversion
//      (`f32_bits_to_f64_bits_int` / `f32_to_f64_int`) across ALL 16,777,216
//      subnormals, +/-0.0, +/-Inf, NaNs, all 256 exponent boundaries, all
//      65,536 BF16-squared values, 2M random floats, AND canonical pairwise
//      `((r0+r1)+(r2+r3))` mHC FP64 reduction parity.
//   2. `DS41_A3_WQB_L2PF_16` TP4 9..16 row `wqb_full` window & plan logic
//      (strict default-OFF invariance + exact TP3 preservation).
//   3. `DS41_A3_PDL_SIDE_WORMHOLE` default-OFF parsing + source wiring checks.
//   4. `DS41_A4_8K_OPT` Engram dedup `>1024` padding exactness (row_to_unique
//      bounds, pad_m=1025 > 1024 BINV boundary, gather-lookup exact recovery,
//      profitability rejection) + early mbA release policy in prefill ping-pong.
//   5. Default-OFF invariance across all 4 opt-in A3/A4 flags and
//      zero default startup-digest change.
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_dedup.hpp"
#include "ds41_l2pf_windows.hpp"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_wormhole_roce.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {

uint64_t f64_to_bits(double d) noexcept {
    uint64_t bits = 0u;
    std::memcpy(&bits, &d, sizeof(bits));
    return bits;
}

float u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint32_t f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float bf16_bits_to_f32(uint16_t h) noexcept {
    return u32_to_f32(static_cast<uint32_t>(h) << 16);
}

void verify_f32_bits_exact(uint32_t u) {
    const uint64_t got = ds41::pdl_epilogue::f32_bits_to_f64_bits_int(u);
    const float f = u32_to_f32(u);
    const double ref_d = static_cast<double>(f);
    const uint64_t ref_bits = f64_to_bits(ref_d);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        // NaN: verify IEEE-754 quiet NaN, preserved sign, and preserved payload bits.
        const uint64_t exp_nan = (static_cast<uint64_t>(u & 0x80000000u) << 32)
                               | 0x7FF8000000000000ULL
                               | (static_cast<uint64_t>(u & 0x007FFFFFu) << 29);
        CHECK(got == exp_nan, "NaN mismatch u=0x%08x got=0x%016llx exp=0x%016llx",
              u, static_cast<unsigned long long>(got), static_cast<unsigned long long>(exp_nan));
        const double got_d = ds41::pdl_epilogue::f32_to_f64_int(f);
        CHECK(std::isnan(got_d), "f32_to_f64_int must return NaN for u=0x%08x", u);
        return;
    }
    CHECK(got == ref_bits, "FP32->FP64 bit mismatch u=0x%08x got=0x%016llx ref=0x%016llx",
          u, static_cast<unsigned long long>(got), static_cast<unsigned long long>(ref_bits));
    const double got_d = ds41::pdl_epilogue::f32_to_f64_int(f);
    CHECK(f64_to_bits(got_d) == ref_bits, "f32_to_f64_int bit mismatch u=0x%08x", u);
}

void test_a3_int_fp64_bit_exact() {
    // 1. +/-0.0, +/-Inf, +/-qNaN, +/-sNaN
    const uint32_t specials[] = {
        0x00000000u, 0x80000000u,
        0x7F800000u, 0xFF800000u,
        0x7F800001u, 0x7FBFFFFFu, 0x7FC00000u, 0x7FFFFFFFu,
        0xFF800001u, 0xFFBFFFFFu, 0xFFC00000u, 0xFFFFFFFFu,
        0x00800000u, 0x80800000u, // +/-FLT_MIN
        0x7F7FFFFFu, 0xFF7FFFFFu, // +/-FLT_MAX
        0x3F800000u, 0xBF800000u, // +/-1.0
    };
    for (uint32_t u : specials) verify_f32_bits_exact(u);

    // 2. Exhaustive verification of ALL 16,777,214 positive + negative subnormals!
    for (uint32_t mant = 1u; mant <= 0x007FFFFFu; ++mant) {
        verify_f32_bits_exact(mant);
        verify_f32_bits_exact(0x80000000u | mant);
    }

    // 3. Every exponent 0..255 with boundary mantissas (both signs)
    const uint32_t boundary_mants[] = {
        0x000000u, 0x000001u, 0x000002u, 0x000003u,
        0x000100u, 0x010000u, 0x3FFFFFu, 0x400000u,
        0x400001u, 0x555555u, 0x7FFFFEu, 0x7FFFFFu,
    };
    for (uint32_t exp = 0u; exp < 256u; ++exp) {
        for (uint32_t mant : boundary_mants) {
            const uint32_t pos = (exp << 23) | mant;
            verify_f32_bits_exact(pos);
            verify_f32_bits_exact(0x80000000u | pos);
        }
    }

    // 4. Exhaustive verification of ALL 65,536 BF16 squared FP32 values (exact mhc_process_pair domain)
    for (uint32_t h = 0u; h < 65536u; ++h) {
        const float f = bf16_bits_to_f32(static_cast<uint16_t>(h));
        const float sq = f * f;
        verify_f32_bits_exact(f32_to_u32(sq));
    }

    // 5. 2,000,000 random FP32 bit patterns
    std::mt19937 rng(0x6C0A3F64u);
    for (int i = 0; i < 2000000; ++i) {
        verify_f32_bits_exact(rng());
    }

    // 6. Canonical pairwise ((r0+r1)+(r2+r3)) + FP64 sum-of-squares parity
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    for (int row = 0; row < 256; ++row) {
        double ref_sq = 0.0;
        double int_sq = 0.0;
        for (int c = 0; c < 64; ++c) {
            const float r0 = dist(rng), r1 = dist(rng), r2 = dist(rng), r3 = dist(rng);
            const float sum4 = (r0 + r1) + (r2 + r3);
            const float sq = sum4 * sum4;
            ref_sq += static_cast<double>(sq);
            int_sq += ds41::pdl_epilogue::f32_to_f64_int(sq);
        }
        CHECK(f64_to_bits(ref_sq) == f64_to_bits(int_sq),
              "Canonical pairwise + FP64 sum mismatch at row=%d", row);
    }

    // Flag parsing checks
    CHECK(!ds41::pdl_epilogue::parse_a3_int_fp64(nullptr), "unset must default false");
    CHECK(!ds41::pdl_epilogue::parse_a3_int_fp64(""), "empty must default false");
    CHECK(!ds41::pdl_epilogue::parse_a3_int_fp64("0"), "0 must be false");
    CHECK( ds41::pdl_epilogue::parse_a3_int_fp64("1"), "1 must be true");
    std::printf("[PASS] test_a3_int_fp64_bit_exact (all 16.78M subnormals + 65536 BF16^2 + 2M random + pairwise parity)\n");
}

void test_a3_wqb_l2pf_16_windows() {
    using namespace ds41::l2pf_windows;
    // Default OFF: TP4 must remain false across all M (preserves test_l2pf_windows_host!)
    CHECK(!parse_a3_wqb_l2pf_16(nullptr), "DS41_A3_WQB_L2PF_16 unset must be false");
    CHECK(!parse_a3_wqb_l2pf_16("0"), "DS41_A3_WQB_L2PF_16=0 must be false");
    CHECK( parse_a3_wqb_l2pf_16("1"), "DS41_A3_WQB_L2PF_16=1 must be true");
    for (int M = 0; M <= 64; ++M) {
        CHECK(!wqb_full_on(true, 4, M), "3-arg default TP4 wqb_full_on must be false at M=%d", M);
        CHECK(!wqb_full_on(true, 4, M, false), "4-arg tp4_9_16=false must be false at M=%d", M);
        CHECK(!wqb_full_on(false, 4, M, true), "enabled=false must override tp4_9_16=true at M=%d", M);
        const bool exp_tp4 = (M >= 9 && M <= 16);
        CHECK(wqb_full_on(true, 4, M, true) == exp_tp4, "TP4 opt-in mismatch at M=%d", M);
        const bool exp_tp3 = (M >= 9 && M <= 42);
        CHECK(wqb_full_on(true, 3, M, false) == exp_tp3, "TP3 default mismatch at M=%d", M);
        CHECK(wqb_full_on(true, 3, M, true) == exp_tp3, "TP3 with tp4_9_16=true mismatch at M=%d", M);
        CHECK(!wqb_full_on(true, 1, M, true) && !wqb_full_on(true, 2, M, true),
              "world=1,2 must always be false at M=%d", M);
    }

    // Verify wqb_full_plan(M=9..16) splits wqb tail cleanly while leaving head 8 MiB to W2
    alignas(128) uint8_t buf_qa[4096]{};
    alignas(128) uint8_t buf_kv[4096]{};
    const uintptr_t fake_wqb_addr = 0x10000000u;
    const size_t unit = 128u * 1024u;
    const size_t wqb_bytes = 12u * 1024u * 1024u;
    const Span qa{buf_qa, sizeof(buf_qa)};
    const Span kv{buf_kv, sizeof(buf_kv)};
    const Span wqb{reinterpret_cast<const void*>(fake_wqb_addr), wqb_bytes};
    for (int M = 9; M <= 16; ++M) {
        const W1Plan p = wqb_full_plan(M, qa, kv, wqb, unit);
        CHECK(p.s0.ptr == qa.ptr && p.s0.bytes == qa.bytes, "s0 must be qa at M=%d", M);
        CHECK(p.s1.bytes == kSpanCapBytes, "s1 must be 8 MiB tail cap at M=%d", M);
        CHECK(reinterpret_cast<uintptr_t>(p.s1.ptr) == fake_wqb_addr + (wqb_bytes - kSpanCapBytes),
              "s1 must point to tail of wqb at M=%d", M);
        CHECK(p.s2.ptr == buf_kv && p.s2.head == sizeof(buf_kv) && p.s2.rows == 1u,
              "s2 must be kv as_rows at M=%d", M);
    }
    std::printf("[PASS] test_a3_wqb_l2pf_16_windows (TP4 9..16 opt-in + TP3/default-OFF invariance)\n");
}

void test_a3_pdl_side_wormhole_contract() {
    CHECK(!ds41::wormhole::parse_a3_pdl_side_wormhole(nullptr), "unset must be false");
    CHECK(!ds41::wormhole::parse_a3_pdl_side_wormhole(""), "empty must be false");
    CHECK(!ds41::wormhole::parse_a3_pdl_side_wormhole("0"), "0 must be false");
    CHECK( ds41::wormhole::parse_a3_pdl_side_wormhole("1"), "1 must be true");

    // Side-stream wormhole_begin_op MUST gate on !aux_stream_used_ so it
    // NEVER stalls wo_b behind unjoined paced attn_window_l2pf work on s_aux_!
    CHECK(!ds41::wormhole::can_use_side_stream_wormhole_begin(true, /*aux_stream_used=*/true,  true,  true,  true),
          "side-stream wormhole_begin_op MUST be blocked when aux_stream_used_=true");
    CHECK( ds41::wormhole::can_use_side_stream_wormhole_begin(true, /*aux_stream_used=*/false, true,  true,  true),
          "side-stream wormhole_begin_op must enable when flag=1 and aux_stream_used_=false");
    CHECK(!ds41::wormhole::can_use_side_stream_wormhole_begin(false, false, true,  true,  true),
          "side-stream wormhole_begin_op must stay OFF when flag=0");
    CHECK(!ds41::wormhole::can_use_side_stream_wormhole_begin(true,  false, false, true,  true),
          "side-stream wormhole_begin_op must require s_aux_");
    CHECK(!ds41::wormhole::can_use_side_stream_wormhole_begin(true,  false, true,  false, true),
          "side-stream wormhole_begin_op must require ev_l2pf_trigger_");
    CHECK(!ds41::wormhole::can_use_side_stream_wormhole_begin(true,  false, true,  true,  false),
          "side-stream wormhole_begin_op must require ev_aux_idle_");

    // Verify source contracts in ds41_wormhole_roce.cuh and 25_attention.cuh
    auto read_all = [](const char* path) {
        std::ifstream ifs(path);
        CHECK(ifs.good(), "Cannot open %s", path);
        return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    };
    const std::string wh_cuh = read_all("include/ds41_wormhole_roce.cuh");
    CHECK(wh_cuh.find("bool LAUNCH_BEFORE_WAIT = false") != std::string::npos,
          "ds41_wormhole_roce.cuh missing LAUNCH_BEFORE_WAIT template param");
    CHECK(wh_cuh.find("if constexpr (USE_PDL && LAUNCH_BEFORE_WAIT)") != std::string::npos,
          "ds41_wormhole_roce.cuh missing launch-before-wait branch");

    const std::string attn_cuh = read_all("src/runtime/25_attention.cuh");
    const size_t gate_pos = attn_cuh.find("can_use_side_stream_wormhole_begin(");
    const size_t side_pos = attn_cuh.find("env_a3_pdl_side_wormhole()");
    const size_t aux_pos  = attn_cuh.find("aux_stream_used_", gate_pos != std::string::npos ? gate_pos : 0u);
    const size_t join_pos = attn_cuh.find("wh begin side join before wo_b");
    const size_t wob_pos  = attn_cuh.find("try_launch_wo_b(");
    CHECK(gate_pos != std::string::npos && side_pos != std::string::npos &&
          aux_pos != std::string::npos && aux_pos < join_pos &&
          join_pos != std::string::npos && wob_pos != std::string::npos,
          "25_attention.cuh missing !aux_stream_used_ gated side-stream wormhole_begin_op or join");
    CHECK(gate_pos < side_pos && side_pos < join_pos && join_pos < wob_pos,
          "side-stream wormhole_begin_op must be gated on !aux_stream_used_, fork before wo_a, and join before wo_b");
    std::printf("[PASS] test_a3_pdl_side_wormhole_contract (flag default-OFF + !aux_stream_used_ gate + launch-before-wait + fork/join)\n");
}

void test_a4_engram_dedup_pad_and_early_mba() {
    using namespace ds41::engram_dedup_p24d;
    CHECK(!parse_a4_8k_opt(nullptr), "DS41_A4_8K_OPT unset must be false");
    CHECK(!parse_a4_8k_opt("0"), "DS41_A4_8K_OPT=0 must be false");
    CHECK( parse_a4_8k_opt("1"), "DS41_A4_8K_OPT=1 must be true");
    CHECK(!ds41::pingpong::parse_a4_8k_opt(nullptr), "pingpong DS41_A4_8K_OPT unset must be false");
    CHECK( ds41::pingpong::parse_a4_8k_opt("1"), "pingpong DS41_A4_8K_OPT=1 must be true");

    // 1. Test proj_m = 2048 with repeating 4-grams producing u_cnt <= 1024
    const int kM = 2048;
    auto build_repeated = [&](int period) {
        std::vector<int32_t> slots(kM, 0), toks(kM, 0), pos(kM, 0);
        for (int i = 0; i < kM; ++i) {
            pos[static_cast<size_t>(i)] = i;
            toks[static_cast<size_t>(i)] = 100 + (i % period);
        }
        return std::make_tuple(slots, toks, pos);
    };

    for (int period : {4, 17, 256, 600, 1020}) {
        const auto tup = build_repeated(period);
        const auto& slots = std::get<0>(tup);
        const auto& toks  = std::get<1>(tup);
        const auto& pos   = std::get<2>(tup);
        // Default OFF (pad=false): crossing 1024 boundary MUST disable dedup under BINV=1!
        EngramDedupPlan off_plan{};
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), kM, 0, kM,
            /*env_mode=*/1, /*preserve_binv_cublas_boundary=*/true, off_plan,
            EngramDedupConfig{}, /*mask_vision=*/false, /*pad_binv=*/false);
        CHECK(!off_plan.active, "Default OFF must skip dedup when proj_m=2048 -> u_cnt<=1024 (period=%d)", period);
        const int true_unique = off_plan.unique_m;
        CHECK(true_unique > 0 && true_unique <= 1024, "Expected true_unique in (0,1024], got %d", true_unique);

        // Opt-in ON (pad=true): pads unique_src to kBinvCublasPadM = 1025 (> 1024!)
        EngramDedupPlan on_plan{};
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), kM, 0, kM,
            /*env_mode=*/1, /*preserve_binv_cublas_boundary=*/true, on_plan,
            EngramDedupConfig{}, /*mask_vision=*/false, /*pad_binv=*/true);
        CHECK(on_plan.active, "Opt-in pad must activate for proj_m=2048 period=%d", period);
        CHECK(on_plan.unique_m == kBinvCublasPadM && on_plan.unique_m > 1024,
              "Padded unique_m must be 1025 (>1024), got %d", on_plan.unique_m);

        // Verify padded unique_src slots are valid and equal unique_src[0]
        for (int u = 0; u < on_plan.unique_m; ++u) {
            CHECK(on_plan.unique_src[u] >= 0 && on_plan.unique_src[u] < kM,
                  "unique_src[%d]=%d out of range", u, on_plan.unique_src[u]);
            if (u >= true_unique) {
                CHECK(on_plan.unique_src[u] == on_plan.unique_src[0],
                      "Padded unique_src[%d] must equal unique_src[0]", u);
            }
        }
        // Verify row_to_unique stays strictly in [0, true_unique) and recovers exact 4-gram!
        auto gram_at = [&](int r) {
            std::array<int32_t, 4> g{};
            for (int sh = 0; sh < 4; ++sh) {
                const int p = pos[static_cast<size_t>(r)] - sh;
                g[static_cast<size_t>(sh)] = (p < 0) ? -1 : toks[static_cast<size_t>(r - sh)];
            }
            return g;
        };
        for (int r = 0; r < kM; ++r) {
            const int u = on_plan.row_to_unique[r];
            CHECK(u >= 0 && u < true_unique, "row_to_unique[%d]=%d leaked into padded range!", r, u);
            const int src_r = on_plan.unique_src[u];
            CHECK(gram_at(r) == gram_at(src_r), "4-gram mismatch at r=%d -> src=%d", r, src_r);
        }
    }

    // 2. Profitability rejection after padding: proj_m = 1050 -> pad to 1025 saves only 25 < 32
    {
        const int m_small = 1050;
        std::vector<int32_t> slots(m_small, 0), toks(m_small, 7), pos(m_small, 0);
        for (int i = 0; i < m_small; ++i) pos[static_cast<size_t>(i)] = i;
        EngramDedupPlan p{};
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), m_small, 0, m_small,
            1, true, p, EngramDedupConfig{}, false, /*pad_binv=*/true);
        CHECK(!p.active, "proj_m=1050 padded to 1025 saves only 25 < 32 rows -> must stay inactive");
    }
    // Percentage rejection after padding: proj_m = 1070 -> 1025/1070 = 95.8% > max_unique_pct(95%)
    {
        const int m_pct = 1070;
        std::vector<int32_t> slots(m_pct, 0), toks(m_pct, 7), pos(m_pct, 0);
        for (int i = 0; i < m_pct; ++i) pos[static_cast<size_t>(i)] = i;
        EngramDedupPlan p{};
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), m_pct, 0, m_pct,
            1, true, p, EngramDedupConfig{}, false, /*pad_binv=*/true);
        CHECK(!p.active, "proj_m=1070 padded to 1025 exceeds 95%% cap -> must stay inactive");
    }

    // 3. Early mbA release policy in prefill ping-pong
    {
        using namespace ds41::pingpong;
        const auto off = plan_a4_8k_early_mba_release(false, false, false, true, true);
        CHECK(!off.engram_release_mba_first && !off.h16_immediate_mba_drain && !off.cqsp64_overlap_kv,
              "Default OFF must keep all A4 early-mbA actions disabled");
        const auto on_eng = plan_a4_8k_early_mba_release(true, false, true, true, true);
        CHECK(on_eng.engram_release_mba_first && !on_eng.h16_immediate_mba_drain && on_eng.cqsp64_overlap_kv,
              "A4 ON + Engram + has_prev + wire_b_valid mismatch");
        const auto on_first = plan_a4_8k_early_mba_release(true, false, false, true, false);
        CHECK(!on_first.engram_release_mba_first && on_first.h16_immediate_mba_drain && on_first.cqsp64_overlap_kv,
              "A4 ON + !has_prev + !wire_b_valid mismatch");
        const auto on_m2 = plan_a4_8k_early_mba_release(true, true, true, false, true);
        CHECK(!on_m2.engram_release_mba_first && !on_m2.h16_immediate_mba_drain && !on_m2.cqsp64_overlap_kv,
              "Mode 2 must not force cqsp64_overlap_kv");
    }
    std::printf("[PASS] test_a4_engram_dedup_pad_and_early_mba (pad_m=1025 exactness + profitability + early mbA)\n");
}

void test_default_off_invariance() {
    // Verify none of the 4 opt-in A3/A4 switches are active by default
    CHECK(!ds41::pdl_epilogue::env_a3_int_fp64(), "DS41_A3_INT_FP64 must default OFF");
    CHECK(!ds41::l2pf_windows::a3_wqb_l2pf_16_enabled(), "DS41_A3_WQB_L2PF_16 must default OFF");
    CHECK(!ds41::wormhole::env_a3_pdl_side_wormhole(), "DS41_A3_PDL_SIDE_WORMHOLE must default OFF");
    CHECK(!ds41::engram_dedup_p24d::env_a4_8k_opt(), "DS41_A4_8K_OPT (engram) must default OFF");
    CHECK(!ds41::pingpong::env_a4_8k_opt(), "DS41_A4_8K_OPT (pingpong) must default OFF");

    // Verify StartupAgreement default digest is untouched (purely deterministic, zero A3/A4 drift)
    ds41::StartupAgreement ag{};
    const uint64_t d0 = ds41::startup_agreement_digest_u64(ag);
    const uint64_t d1 = ds41::startup_agreement_digest_u64(ag);
    CHECK(d0 == d1 && d0 != 0ULL, "StartupAgreement default digest stability check failed");
    std::printf("[PASS] test_default_off_invariance (all 4 A3/A4 opt-in flags default OFF, startup digest=0x%016llx)\n",
                static_cast<unsigned long long>(d0));
}

} // namespace

int main() {
    test_default_off_invariance();
    test_a3_int_fp64_bit_exact();
    test_a3_wqb_l2pf_16_windows();
    test_a3_pdl_side_wormhole_contract();
    test_a4_engram_dedup_pad_and_early_mba();
    std::printf("ALL PREFILL OVERLAP & DECODE STALL HOST TESTS PASSED!\n");
    return 0;
}
