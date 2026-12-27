#pragma once
// ============================================================================
// include/ds41_c1_wide_draft15.hpp — Strictly B == 1 Lossless Wide Drafting
//   (K_total <= 15, M <= 16, 0-ULP / TVD=0 / BINV=1 Safe)
//
// Opt-in via DS41_C1_WIDE_DRAFT_15=1 (default 0; active ONLY on literal "1").
// When disabled:
//   - digest_u64() == 0ULL (ZERO change to cluster startup agreement digest)
//   - TreeCostV2Config default digest remains untouched (0xa7e8257f75ec951fULL)
//   - ZERO behavior change on C1..C64!
//
// When enabled, strictly gated to B == 1 (live_request_count == 1 &&
// eligible_decode_count == 1 && pre_partition_elig_count == 1 &&
// !use_block_verify && Shared-Gumbel + BINV=1):
//   1. Unlocks linear K=8 (M=9) via a local calibrated TreeCostV2Config copy
//      without mutating engine->c1_tree_cost_v2.
//   2. Ramps pre-DSpark indexed PLD up to K <= 15 (M <= 16) using two-stage
//      ramp gating and full rate-maximizing sweep over m in [min_tokens..target].
//   3. Extends unpruned fork-free neural drafts with rate-gated post-DSpark
//      PLD/SAM tails up to K_total <= 15 (M <= 16), strictly rejected on
//      low-reach prose (s_neural < min_tail_reach) or ties.
//   4. Pure host-testable helper classify_dspark_auto_seed_prefill() fixing
//      the latent M >= 10 speculative verify DSpark SWA auto-seed hazard.
//
// Zero CUDA dependencies so host unit tests & ASan/UBSan verify directly.
// ============================================================================

#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_tp3_cost_scale.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace ds41::c1_wide15 {

inline constexpr int    kMaxTotalK           = 15;
inline constexpr int    kMaxVerifyM          = 16;
inline constexpr int    kMaxNeuralK          = 8;
inline constexpr int    kMinWideK            = 8;
inline constexpr int    kFirstRampTargetK    = 11;
inline constexpr int    kFullRampMinMatch    = 12;
inline constexpr int    kTailMinMatch        = 4;
inline constexpr double kDefaultMinTailReach = 0.45;
inline constexpr double kMinTailReachLo      = 0.10;
inline constexpr double kMinTailReachHi      = 0.99;

static_assert(kMaxTotalK == pld::PldResult::kMaxDraft,
              "WideDraft15 kMaxTotalK must match PldResult::kMaxDraft");
static_assert(kMaxTotalK <= c1::CensoredSurvivalWindow::kMaxDepth,
              "WideDraft15 kMaxTotalK must fit CensoredSurvivalWindow");
static_assert(kMaxVerifyM == kMaxTotalK + 1, "kMaxVerifyM must equal kMaxTotalK + 1");

// Pure classifier for DSpark SWA-128 KV auto-seeding in forward_tokens().
// Gates the contiguous_single_slot branch with !has_any_spec_snapshot so
// B == 1 speculative verify batches with M = 10..16 NEVER auto-seed unverified
// rows before rollback, while prefill (has_any_spec_snapshot == false) remains
// 100% identical to compute_forward_auto_seeded_start_row().
inline constexpr bool classify_dspark_auto_seed_prefill(
    int M,
    bool last_only_head,
    bool do_head,
    uint32_t prompt_total_len,
    bool contiguous_single_slot,
    bool has_any_spec_snapshot,
    int32_t first_pos,
    int max_neural_spec_k
) noexcept {
    return (M > 1) &&
           (last_only_head || !do_head || (prompt_total_len > 0u) ||
            (contiguous_single_slot && !has_any_spec_snapshot &&
             (first_pos == 0 || M > max_neural_spec_k + 1)));
}

struct WideDraft15Config {
    static constexpr double kDefaultStepMs[kMaxVerifyM + 1] = {
        0.0,
        21.00, 23.42, 25.89, 27.78, 29.85, 31.77, 33.59, 34.87,
        36.60, 38.40, 40.20, 42.00, 43.80, 45.60, 47.40, 49.20
    };

    bool   enabled        = false; // DS41_C1_WIDE_DRAFT_15 (default 0; active ONLY on "1")
    bool   unlock_k8      = false; // DS41_C1_WIDE_UNLOCK_K8 (default 0; opt-in M=9 neural unlock)
    int    max_total_k    = kMaxTotalK;          // DS41_C1_WIDE_MAX_K [8..15], default 15
    double min_tail_reach = kDefaultMinTailReach; // DS41_C1_WIDE_MIN_TAIL_REACH [0.10..0.99], default 0.45
    double step_ms[kMaxVerifyM + 1] = {
        0.0,
        21.00, 23.42, 25.89, 27.78, 29.85, 31.77, 33.59, 34.87,
        36.60, 38.40, 40.20, 42.00, 43.80, 45.60, 47.40, 49.20
    };

    static int64_t quant_us(double ms) noexcept {
        return c1::TreeCostV2Config::quant_us(ms);
    }

    static int64_t quant_1e4(double x) noexcept {
        return c1::TreeCostV2Config::quant_1e4(x);
    }

    static bool parse_strict_opt_in_val(const char* v) noexcept {
        return (v != nullptr) && (v[0] == '1') && (v[1] == '\0');
    }

    static int parse_int_clamped(const char* name, int def, int lo, int hi) noexcept {
        const char* v = std::getenv(name);
        if (!v || !*v) return def;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0') return def;
        if (parsed < lo) return lo;
        if (parsed > hi) return hi;
        return static_cast<int>(parsed);
    }

    static double parse_double_range(const char* name, double def, double lo, double hi) noexcept {
        const char* v = std::getenv(name);
        if (!v || !*v) return def;
        char* end = nullptr;
        const double d = std::strtod(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(d) || d < lo || d > hi) return def;
        return d;
    }

    void canonicalize() noexcept {
        max_total_k    = std::clamp(max_total_k, kMinWideK, kMaxTotalK);
        min_tail_reach = static_cast<double>(quant_1e4(
            std::clamp(min_tail_reach, kMinTailReachLo, kMinTailReachHi))) / 10000.0;
        step_ms[0] = 0.0;
        for (int i = 1; i <= kMaxVerifyM; ++i) {
            const double clamped = std::isfinite(step_ms[i]) ? std::clamp(step_ms[i], 5.0, 250.0) : kDefaultStepMs[i];
            step_ms[i] = static_cast<double>(quant_us(clamped)) / 1000.0;
        }
        // Enforce strict non-decreasing monotonicity across [1..16].
        for (int i = 2; i <= kMaxVerifyM; ++i) {
            if (step_ms[i] < step_ms[i - 1]) step_ms[i] = step_ms[i - 1];
        }
    }

    // Optional override via DS41_C1_WIDE_STEP_MS="9:36.2,10:37.9,..." (keys in [9..16]).
    // Validates strict monotonicity (parsed[i] > parsed[i - 1]) across M=8..16 and
    // quantizes to exact microseconds matching TreeCostV2Config. Rejects malformed,
    // out-of-range, duplicate-decreasing, or non-monotone specs without mutating step_ms.
    bool apply_step_ms_spec(const char* spec) noexcept {
        if (!spec || !*spec) return false;
        double parsed[kMaxVerifyM + 1];
        bool has_val[kMaxVerifyM + 1]{};
        for (int i = 0; i <= kMaxVerifyM; ++i) parsed[i] = step_ms[i];

        int count = 0;
        const char* p = spec;
        while (*p != '\0') {
            while (*p == ' ' || *p == '\t' || *p == ',') ++p;
            if (*p == '\0') break;
            char* end_m = nullptr;
            const long mv = std::strtol(p, &end_m, 10);
            if (!end_m || end_m == p || *end_m != ':' || mv < 9 || mv > kMaxVerifyM) return false;
            char* end_ms = nullptr;
            const double msv = std::strtod(end_m + 1, &end_ms);
            if (!end_ms || end_ms == end_m + 1 || !std::isfinite(msv) || msv < 5.0 || msv > 250.0) {
                return false;
            }
            parsed[mv] = static_cast<double>(quant_us(msv)) / 1000.0;
            has_val[mv] = true;
            ++count;
            p = end_ms;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p != '\0' && *p != ',') return false;
        }
        if (count <= 0) return false;

        int prev_m  = -1;
        int first_m = -1;
        int last_m  = -1;
        for (int i = 9; i <= kMaxVerifyM; ++i) {
            if (!has_val[i]) continue;
            if (prev_m >= 9 && parsed[i] <= parsed[prev_m]) return false;
            prev_m = i;
            if (first_m < 0) first_m = i;
            last_m = i;
        }
        if (first_m >= 9 && last_m > first_m) {
            int left = first_m;
            for (int right = first_m + 1; right <= last_m; ++right) {
                if (!has_val[right]) continue;
                const double slope = (parsed[right] - parsed[left]) / static_cast<double>(right - left);
                for (int mid = left + 1; mid < right; ++mid) {
                    parsed[mid] = static_cast<double>(quant_us(
                        parsed[left] + slope * static_cast<double>(mid - left))) / 1000.0;
                    has_val[mid] = true;
                }
                left = right;
            }
            if (first_m > 9) {
                const double slope = std::max(0.25, parsed[first_m + 1] - parsed[first_m]);
                for (int i = first_m - 1; i >= 9; --i) {
                    parsed[i] = static_cast<double>(quant_us(std::max(5.0, parsed[i + 1] - slope))) / 1000.0;
                }
            }
            if (last_m < kMaxVerifyM) {
                const double slope = std::max(0.25, parsed[last_m] - parsed[last_m - 1]);
                for (int i = last_m + 1; i <= kMaxVerifyM; ++i) {
                    parsed[i] = static_cast<double>(quant_us(std::min(250.0, parsed[i - 1] + slope))) / 1000.0;
                }
            }
        }
        // Validate strict monotonicity across M=9..16 and strictly above step_ms[8].
        for (int i = 9; i <= kMaxVerifyM; ++i) {
            if (parsed[i] <= parsed[i - 1]) return false;
        }
        for (int i = 9; i <= kMaxVerifyM; ++i) step_ms[i] = parsed[i];
        return true;
    }

    static WideDraft15Config from_env(
        const c1::TreeCostV2Config& base = c1::TreeCostV2Config{},
        const tp3_cost::Scale& scale = {},
        int world = 4
    ) noexcept {
        WideDraft15Config cfg{};
        cfg.enabled        = parse_strict_opt_in_val(std::getenv("DS41_C1_WIDE_DRAFT_15"));
        cfg.unlock_k8      = parse_strict_opt_in_val(std::getenv("DS41_C1_WIDE_UNLOCK_K8"));
        cfg.max_total_k    = parse_int_clamped("DS41_C1_WIDE_MAX_K", kMaxTotalK, kMinWideK, kMaxTotalK);
        cfg.min_tail_reach = parse_double_range("DS41_C1_WIDE_MIN_TAIL_REACH",
                                                kDefaultMinTailReach, kMinTailReachLo, kMinTailReachHi);
        for (int m = 0; m <= 8; ++m) {
            cfg.step_ms[m] = base.step_ms[m];
        }
        const bool apply_tp3 = (world == 3) && scale.on();
        const double one_row_ref = c1::TreeCostV2Config::kDefaultStepMs[1];
        for (int m = 9; m <= kMaxVerifyM; ++m) {
            cfg.step_ms[m] = apply_tp3
                ? scale.step(kDefaultStepMs[m], one_row_ref)
                : kDefaultStepMs[m];
        }
        // If base M=8 was custom-raised above default M=9, keep default M=9..16 monotone above base M=8.
        if (cfg.step_ms[9] <= cfg.step_ms[8]) {
            const double slope = apply_tp3 ? (1.80 * scale.more_rows) : 1.80;
            for (int m = 9; m <= kMaxVerifyM; ++m) {
                cfg.step_ms[m] = std::min(250.0, cfg.step_ms[m - 1] + slope);
            }
        }
        if (const char* spec = std::getenv("DS41_C1_WIDE_STEP_MS"); spec && *spec) {
            (void)cfg.apply_step_ms_spec(spec);
        }
        cfg.canonicalize();
        return cfg;
    }

    // Canonical FNV-1a startup agreement digest over active wide-draft config.
    // Returns 0ULL when disabled so default startup agreement is bit-identical.
    uint64_t digest_u64() const noexcept {
        if (!enabled) return 0ULL;
        WideDraft15Config c = *this;
        c.canonicalize();
        uint64_t h = 14695981039346656037ULL;
        auto mix_u64 = [&h](uint64_t v) noexcept {
            for (int i = 0; i < 8; ++i) {
                h ^= (v >> (8 * i)) & 0xFFULL;
                h *= 1099511628211ULL;
            }
        };
        mix_u64(0x4331574431353031ULL); // "C1WD1501"
        mix_u64(c.unlock_k8 ? 1ULL : 0ULL);
        mix_u64(static_cast<uint64_t>(c.max_total_k));
        mix_u64(static_cast<uint64_t>(quant_1e4(c.min_tail_reach)));
        for (int m = 9; m <= kMaxVerifyM; ++m) {
            mix_u64(static_cast<uint64_t>(quant_us(c.step_ms[m])));
        }
        return h ? h : 0x4331574431353031ULL;
    }
};

// Startup agreement digest fold helper. Leaves binary_digest_u64 untouched when wide15_tag == 0ULL.
inline uint64_t fold_startup_agreement(uint64_t binary_digest_u64, uint64_t wide15_tag) noexcept {
    if (wide15_tag == 0ULL) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (const char ch : {'W', 'D', '1', '5'}) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(ch));
        h *= 1099511628211ULL;
    }
    for (int i = 0; i < 8; ++i) {
        h ^= (wide15_tag >> (8 * i)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

// Strict B == 1 eligibility gate: false whenever disabled, concurrent/draining
// (pre_partition_elig_count != 1 or c1_controller_eligible == false), exact
// Block/Token verify, unsupported sampler filters, or C1 GPU pipeline active.
inline constexpr bool is_wide15_eligible(
    const WideDraft15Config& cfg,
    bool c1_controller_eligible,
    int pre_partition_elig_count,
    bool pld_sampler_eligible,
    bool use_block_verify
) noexcept {
    return cfg.enabled &&
           c1_controller_eligible &&
           (pre_partition_elig_count == 1) &&
           pld_sampler_eligible &&
           !use_block_verify;
}

// Guard against legacy 1-row selective fork (section 3a.7) pushing wide chains
// past M=16 into M=17 (which disables DECODE_PDL and doubles M_SMEM 16 -> 32).
inline constexpr bool allow_legacy_selective_fork(
    bool c1_wide15_step,
    bool has_sam_chain,
    int k_slot,
    int total_verify_rows
) noexcept {
    if (!c1_wide15_step) return true;
    if (has_sam_chain || k_slot > kMaxNeuralK) return false;
    if (total_verify_rows + 1 > kMaxVerifyM) return false;
    return true;
}

// Returns a step-local TreeCostV2Config copy unlocking linear K=8 (M=9) ONLY when
// opt-in DS41_C1_WIDE_UNLOCK_K8=1 is set; otherwise leaves M=9 untouched so
// WideDraft15 leaps directly from M=8 to wide PLD/tail M=11..16 without hitting
// the M=8->9 kernel cliff on neural-only steps.
inline c1::TreeCostV2Config make_k8_unlocked_cost(
    const c1::TreeCostV2Config& base,
    const WideDraft15Config& wcfg
) noexcept {
    if (!wcfg.unlock_k8) return base;
    c1::TreeCostV2Config out = base;
    out.k8_unlocked = true;
    const double m9_raw = std::isfinite(wcfg.step_ms[9]) ? std::clamp(wcfg.step_ms[9], 5.0, 250.0) : WideDraft15Config::kDefaultStepMs[9];
    const double m9_q   = static_cast<double>(WideDraft15Config::quant_us(m9_raw)) / 1000.0;
    out.step_ms[9] = std::max(out.step_ms[8], m9_q);
    return out;
}

// Modeled primary-chain step latency (ms) for draft width k in [0..15] (M = k + 1 in [1..16]).
// Uses base.primary_ms(k) for k <= 7 and wcfg.step_ms[k + 1] for k in [8..15], plus max(0, kv_delta_ms).
inline double primary_ms(
    const c1::TreeCostV2Config& base,
    const WideDraft15Config& wcfg,
    int k,
    double kv_delta_ms = 0.0
) noexcept {
    const int kc = std::clamp(k, 0, kMaxTotalK);
    const double base_ms = (kc <= 7)
        ? base.primary_ms(kc)
        : std::max(base.primary_ms(7), wcfg.step_ms[kc + 1]);
    const double kv = (std::isfinite(kv_delta_ms) && kv_delta_ms > 0.0) ? kv_delta_ms : 0.0;
    return std::max(5.0, base_ms + kv);
}

// Two-stage ramp for pre-DSpark PLD target width (up to min(room, wcfg.max_total_k, 15)):
//   - Stage 1 (!last_pld_full && match_len >= 16 && pld_cooldown == 0): up to min(hi, 11)
//   - Stage 2 (last_pld_full && match_len >= 12): full up to min(hi, 15)
//   - Otherwise: neural width (clamped to hi).
inline int wide_pld_target(
    const pld::PldResult& cand,
    int neural_k,
    const c1::C1AdaptiveDepthState& st,
    const WideDraft15Config& wcfg,
    int room
) noexcept {
    const int hi = std::min({room, wcfg.max_total_k, kMaxTotalK});
    if (hi <= 0) return 0;
    const int base_target = std::clamp(neural_k, 1, hi);
    if (!wcfg.enabled) return base_target;

    const int mlen = static_cast<int>(cand.match_len);
    if (st.last_pld_full && mlen >= kFullRampMinMatch &&
        (st.pld_cooldown == 0 || mlen >= c1::C1AdaptiveDepthState::kStrongMatchBypass)) {
        return std::max(base_target, hi);
    }
    if (!st.last_pld_full && mlen >= c1::C1AdaptiveDepthState::kStrongMatchBypass && st.pld_cooldown == 0) {
        return std::max(base_target, std::min(hi, kFirstRampTargetK));
    }
    return base_target;
}

// Evaluates EVERY candidate width m in [min_tokens .. min(cand.count, target_k)]
// using pld_surv.expected_emit(m, pld_prior_p, kPriorWeight) / max(5.0, primary_ms(base, wcfg, m, kv) - d_saved)
// and picks rate-maximizing m* requiring >= rate_neural (or >= rate_neural * 1.05 if m* < neural_k).
inline c1::PldSelection select_wide_pld_draft(
    const pld::PldResult& cand,
    int neural_k,
    int target_k,
    const c1::C1AdaptiveDepthState& st,
    const c1::C1AdaptConfig& cfg,
    const c1::TreeCostV2Config& base,
    const WideDraft15Config& wcfg,
    double kv_delta_ms = 0.0,
    double draft_ms_saved = 3.35
) noexcept {
    c1::PldSelection sel{};
    const int min_match = std::clamp(cfg.pld_min_match,
                                     static_cast<int>(pld::PromptLookup::kGram),
                                     pld::PromptLookup::kMaxBackward);
    const int min_tokens = std::clamp(cfg.pld_min_tokens, 1, c1::C1AdaptConfig::kHardMaxK);
    const int k_neural_eff = std::clamp(neural_k, 1, kMaxNeuralK);
    const int k_cap = std::clamp(target_k, 1, std::min(std::clamp(wcfg.max_total_k, kMinWideK, kMaxTotalK), kMaxTotalK));
    const int k_hi  = std::min<int>(static_cast<int>(cand.count), k_cap);

    if (cand.count == 0u || static_cast<int>(cand.match_len) < min_match) {
        sel.kind = c1::PldDecisionKind::Miss;
        return sel;
    }
    if (st.pld_cooldown > 0 && static_cast<int>(cand.match_len) < c1::C1AdaptiveDepthState::kStrongMatchBypass) {
        sel.kind = c1::PldDecisionKind::CooldownSuppressed;
        return sel;
    }
    if (k_hi < min_tokens) {
        sel.kind = c1::PldDecisionKind::WeakHit;
        return sel;
    }

    const int partial_min_match = std::max(min_match + 2, 8);
    const bool partial_match_ok = (static_cast<int>(cand.match_len) >= partial_min_match);
    if (k_hi < k_neural_eff && !partial_match_ok) {
        sel.kind = c1::PldDecisionKind::Miss;
        return sel;
    }

    const double d_saved = (std::isfinite(draft_ms_saved) && draft_ms_saved > 0.0) ? draft_ms_saved : 0.0;
    const double t_neural = primary_ms(base, wcfg, k_neural_eff, kv_delta_ms);
    const double rate_neural = (st.neural_steps > 0u && st.neural_rate_ema > 0.0)
        ? st.neural_rate_ema
        : (st.neural_surv.expected_emit(k_neural_eff,
                                        c1::C1AdaptiveDepthState::kNeuralPriorP,
                                        c1::C1AdaptiveDepthState::kPriorWeight) / t_neural);

    const int match_bonus = std::clamp(static_cast<int>(cand.match_len) - 4, 0, 10);
    const double pld_prior_p = std::clamp(0.84 + 0.01 * static_cast<double>(match_bonus), 0.84, 0.94);

    const int m_lo = partial_match_ok ? min_tokens : std::max(min_tokens, k_neural_eff);
    int    best_qual_m    = 0;
    double best_qual_rate = -1.0;
    double best_raw_rate  = 0.0;
    for (int m = m_lo; m <= k_hi; ++m) {
        const double t_m = std::max(5.0, primary_ms(base, wcfg, m, kv_delta_ms) - d_saved);
        const double e_m = st.pld_surv.expected_emit(m, pld_prior_p, c1::C1AdaptiveDepthState::kPriorWeight);
        const double r_m = e_m / t_m;
        if (r_m > best_raw_rate) best_raw_rate = r_m;

        const double req = (m < k_neural_eff)
            ? (rate_neural * c1::C1AdaptiveDepthState::kPromotionMargin)
            : rate_neural;
        if (r_m >= req && r_m > best_qual_rate) {
            best_qual_rate = r_m;
            best_qual_m    = m;
        }
    }

    sel.neural_rate = rate_neural;
    if (best_qual_m > 0) {
        sel.use_pld  = true;
        sel.chosen_k = best_qual_m;
        sel.pld_rate = best_qual_rate;
        sel.kind     = (best_qual_m >= k_neural_eff)
            ? c1::PldDecisionKind::FullHit
            : c1::PldDecisionKind::PartialHit;
    } else {
        sel.pld_rate = best_raw_rate;
        sel.kind     = (k_hi >= k_neural_eff)
            ? c1::PldDecisionKind::FullRejected
            : c1::PldDecisionKind::PartialRejected;
    }
    return sel;
}

// Rate-gated post-DSpark wide tail selector (strictly B == 1, fork-free, !use_block_verify).
// Rejects immediately when disabled, tail_avail < min_chain, s_neural < min_tail_reach,
// or match_len < 4. Sweeps add in [min_chain .. min(tail_avail, max_total_k - k_neural)]
// comparing (e_neural + s_neural * sum_{r=1..add} tail_surv(r)) / primary_ms(..., k_neural + add)
// against e_neural / primary_ms(..., k_neural). Strictly requires rate > best_rate (0 on ties).
inline int select_wide_tail_len(
    int k_neural,
    double e_neural,
    double s_neural,
    int tail_avail,
    int match_len,
    int min_chain,
    const c1::CensoredSurvivalWindow& pld_surv,
    const c1::TreeCostV2Config& base,
    const WideDraft15Config& wcfg,
    double kv_delta_ms = 0.0
) noexcept {
    if (!wcfg.enabled) return 0;
    const int k_cap = std::clamp(wcfg.max_total_k, kMinWideK, kMaxTotalK);
    if (k_neural < 1 || k_neural > kMaxNeuralK || k_neural >= k_cap) return 0;
    if (!std::isfinite(e_neural) || e_neural < 1.0) return 0;
    if (!std::isfinite(s_neural) || s_neural < wcfg.min_tail_reach) return 0;
    if (match_len < kTailMinMatch) return 0;

    const int eff_min = std::max(1, min_chain);
    const int max_add = std::min(tail_avail, k_cap - k_neural);
    if (max_add < eff_min) return 0;

    const double s_clamped = std::clamp(s_neural, 0.0, 1.0);
    const double t_base    = primary_ms(base, wcfg, k_neural, kv_delta_ms);
    double best_rate       = e_neural / t_base;
    int    best_add        = 0;

    const int match_bonus = std::clamp(match_len - 4, 0, 10);
    const double prior_p  = std::clamp(0.84 + 0.01 * static_cast<double>(match_bonus), 0.84, 0.94);

    double sum_tail = 0.0;
    for (int r = 1; r <= max_add; ++r) {
        sum_tail += pld_surv.blended_survival(r, prior_p, c1::C1AdaptiveDepthState::kPriorWeight);
        if (r < eff_min) continue;
        const double e_tot = e_neural + s_clamped * sum_tail;
        const double t_tot = primary_ms(base, wcfg, k_neural + r, kv_delta_ms);
        const double rate  = e_tot / t_tot;
        // Strict '>' keeps 0 / shorter tail on ties.
        if (rate > best_rate) {
            best_rate = rate;
            best_add  = r;
        }
    }
    return best_add;
}

} // namespace ds41::c1_wide15
