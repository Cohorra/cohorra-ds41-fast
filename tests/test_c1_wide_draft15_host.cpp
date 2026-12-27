// tests/test_c1_wide_draft15_host.cpp — Host verification for C1 Wide Drafting (`DS41_C1_WIDE_DRAFT_15`)
//   Strictly B == 1 lossless wide speculative drafting (K_total <= 15, M <= 16).
#include "ds41_c1_wide_draft15.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using ds41::bverify::SpecVerifyPolicy;
using ds41::c1::C1AdaptConfig;
using ds41::c1::C1AdaptiveDepthState;
using ds41::c1::C1EligibilityInput;
using ds41::c1::C1SpecStats;
using ds41::c1::CensoredSurvivalWindow;
using ds41::c1::DraftSource;
using ds41::c1::PldDecisionKind;
using ds41::c1::TreeCostV2Config;
using ds41::c1_wide15::WideDraft15Config;
using ds41::pld::PldResult;

void clear_wide15_env() noexcept {
    const char* keys[] = {
        "DS41_C1_WIDE_DRAFT_15",
        "DS41_C1_WIDE_UNLOCK_K8",
        "DS41_C1_WIDE_MAX_K",
        "DS41_C1_WIDE_MIN_TAIL_REACH",
        "DS41_C1_WIDE_STEP_MS",
        "DS41_C1_TREE_COST_V2",
        "DS41_C1_TREE_COST_V2_MS",
        "DS41_C1_TREE_V2_STEP_MS",
        "DS41_C1_K8_UNLOCK_TP3",
        "DS41_TP3_COST_SCALE",
    };
    for (const char* k : keys) ::unsetenv(k);
}

void test_defaults_parsing_and_startup_digest() {
    clear_wide15_env();

    // Default OFF: digest == 0ULL, startup agreement untouched, TreeCostV2 digest unchanged.
    const TreeCostV2Config tv2_def = TreeCostV2Config::from_env();
    assert(tv2_def.digest_u64() == 0xa7e8257f75ec951fULL);

    const WideDraft15Config off = WideDraft15Config::from_env(tv2_def);
    assert(!off.enabled);
    assert(off.max_total_k == 15);
    assert(std::fabs(off.min_tail_reach - 0.45) < 1e-9);
    assert(off.digest_u64() == 0ULL);
    const uint64_t base_dig = 0xCAFEBABE12345678ULL;
    assert(ds41::c1_wide15::fold_startup_agreement(base_dig, off.digest_u64()) == base_dig);

    // Strict opt-in: ONLY literal "1" enables; everything else stays OFF.
    for (const char* bad : {"", "0", "2", "true", "yes", "on", "1junk", " 1", "1 "}) {
        ::setenv("DS41_C1_WIDE_DRAFT_15", bad, 1);
        const WideDraft15Config c = WideDraft15Config::from_env(tv2_def);
        assert(!c.enabled);
        assert(c.digest_u64() == 0ULL);
    }

    ::setenv("DS41_C1_WIDE_DRAFT_15", "1", 1);
    const WideDraft15Config on = WideDraft15Config::from_env(tv2_def);
    assert(on.enabled);
    assert(on.max_total_k == 15);
    assert(std::fabs(on.min_tail_reach - 0.45) < 1e-9);
    assert(std::fabs(on.step_ms[8] - 34.87) < 1e-9);
    assert(std::fabs(on.step_ms[9] - 36.60) < 1e-9);
    assert(std::fabs(on.step_ms[16] - 49.20) < 1e-9);
    const uint64_t d_on = on.digest_u64();
    assert(d_on != 0ULL);
    assert(ds41::c1_wide15::fold_startup_agreement(base_dig, d_on) != base_dig);
    // Default TreeCostV2Config digest MUST remain untouched even when DS41_C1_WIDE_DRAFT_15=1!
    assert(TreeCostV2Config::from_env().digest_u64() == 0xa7e8257f75ec951fULL);

    // Knobs clamp cleanly and change startup digest.
    ::setenv("DS41_C1_WIDE_MAX_K", "12", 1);
    const WideDraft15Config c_k12 = WideDraft15Config::from_env(tv2_def);
    assert(c_k12.max_total_k == 12 && c_k12.digest_u64() != d_on);

    ::setenv("DS41_C1_WIDE_MAX_K", "3", 1);
    assert(WideDraft15Config::from_env(tv2_def).max_total_k == 8);
    ::setenv("DS41_C1_WIDE_MAX_K", "99", 1);
    assert(WideDraft15Config::from_env(tv2_def).max_total_k == 15);
    ::setenv("DS41_C1_WIDE_MAX_K", "bogus", 1);
    assert(WideDraft15Config::from_env(tv2_def).max_total_k == 15);
    ::unsetenv("DS41_C1_WIDE_MAX_K");

    ::setenv("DS41_C1_WIDE_MIN_TAIL_REACH", "0.60", 1);
    const WideDraft15Config c_r60 = WideDraft15Config::from_env(tv2_def);
    assert(std::fabs(c_r60.min_tail_reach - 0.60) < 1e-9 && c_r60.digest_u64() != d_on);
    for (const char* bad_r : {"0.05", "1.05", "nan", "inf", "abc"}) {
        ::setenv("DS41_C1_WIDE_MIN_TAIL_REACH", bad_r, 1);
        assert(std::fabs(WideDraft15Config::from_env(tv2_def).min_tail_reach - 0.45) < 1e-9);
    }
    ::unsetenv("DS41_C1_WIDE_MIN_TAIL_REACH");

    // DS41_C1_WIDE_STEP_MS: valid full, sparse, singleton, us quantization, and rejection of invalid/non-monotone.
    ::setenv("DS41_C1_WIDE_STEP_MS", "9:36.20,10:37.90,11:39.60,12:41.30,13:43.00,14:44.70,15:46.40,16:48.10", 1);
    const WideDraft15Config c_ms = WideDraft15Config::from_env(tv2_def);
    assert(std::fabs(c_ms.step_ms[9] - 36.20) < 1e-9);
    assert(std::fabs(c_ms.step_ms[16] - 48.10) < 1e-9);
    assert(c_ms.digest_u64() != d_on);

    // Sparse interpolation: 9:36.0,16:50.0 -> step +2.0 ms per row.
    ::setenv("DS41_C1_WIDE_STEP_MS", "9:36.0,16:50.0", 1);
    const WideDraft15Config c_sp = WideDraft15Config::from_env(tv2_def);
    for (int m = 9; m <= 16; ++m) {
        const double exp = 36.0 + 2.0 * static_cast<double>(m - 9);
        assert(std::fabs(c_sp.step_ms[m] - exp) < 1e-6);
    }

    // Exact microsecond quantization matches TreeCostV2Config (36.20049 -> 36.200 vs 36.20051 -> 36.201).
    ::setenv("DS41_C1_WIDE_STEP_MS", "9:36.20049", 1);
    const WideDraft15Config c_qlo = WideDraft15Config::from_env(tv2_def);
    ::setenv("DS41_C1_WIDE_STEP_MS", "9:36.20051", 1);
    const WideDraft15Config c_qhi = WideDraft15Config::from_env(tv2_def);
    assert(std::fabs(c_qlo.step_ms[9] - 36.200) < 1e-9);
    assert(std::fabs(c_qhi.step_ms[9] - 36.201) < 1e-9);
    assert(c_qlo.digest_u64() != c_qhi.digest_u64());

    // Invalid / non-monotone / out-of-range specs rejected cleanly without mutating defaults.
    for (const char* bad_spec : {
             "8:35.0",          // key < 9
             "17:55.0",         // key > 16
             "9:34.87",         // <= step_ms[8] (strict monotonicity required)
             "9:33.0",          // < step_ms[8]
             "9:40.0",          // > step_ms[10] (38.40)
             "9:36.5,10:36.5",  // equal (not strictly increasing)
             "9:37.0,10:36.5",  // decreasing
             "9:nan",
             "9:300.0",
             "garbage"}) {
        ::setenv("DS41_C1_WIDE_STEP_MS", bad_spec, 1);
        const WideDraft15Config c_bad = WideDraft15Config::from_env(tv2_def);
        assert(c_bad.digest_u64() == d_on);
        assert(std::fabs(c_bad.step_ms[9] - 36.60) < 1e-9);
    }
    ::unsetenv("DS41_C1_WIDE_STEP_MS");

    // TP3 scaling on world == 3 scales M=9..16 cleanly and stays strictly monotone above M=8.
    const auto s3 = ds41::tp3_cost::kThreeRanks;
    const TreeCostV2Config tv2_tp3 = TreeCostV2Config::from_env(s3, 3);
    const WideDraft15Config w_tp3 = WideDraft15Config::from_env(tv2_tp3, s3, 3);
    const WideDraft15Config w_tp4 = WideDraft15Config::from_env(tv2_def, s3, 4);
    assert(w_tp4.digest_u64() == d_on); // world == 4 ignores tp3 scale
    assert(w_tp3.digest_u64() != d_on);
    assert(w_tp3.step_ms[9] > w_tp3.step_ms[8]);
    for (int m = 9; m <= 16; ++m) {
        const double expected = static_cast<double>(WideDraft15Config::quant_us(
            s3.step(WideDraft15Config::kDefaultStepMs[m], TreeCostV2Config::kDefaultStepMs[1]))) / 1000.0;
        assert(std::fabs(w_tp3.step_ms[m] - expected) < 1e-9);
        assert(w_tp3.step_ms[m] > w_tp3.step_ms[m - 1]);
    }
    clear_wide15_env();
}

void test_strict_b1_eligibility() {
    WideDraft15Config cfg{};
    cfg.enabled = true;

    C1EligibilityInput ok{};
    ok.c1_enabled              = true;
    ok.batch_invariant_exact   = true;
    ok.live_request_count      = 1;
    ok.eligible_decode_count   = 1;
    ok.use_spec_dspark         = true;
    ok.use_spec_eagle3         = false;
    ok.spec_verify_policy      = SpecVerifyPolicy::Gumbel;
    ok.c1_gpu_pipeline_enabled = false;

    const bool ctrl_ok = ds41::c1::is_c1_controller_eligible(ok);
    const bool samp_t0 = ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, false, 0.0f, 1.0f, 0);
    const bool samp_t1 = ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, 0.7f, 1.0f, 0);
    assert(ds41::c1_wide15::is_wide15_eligible(cfg, ctrl_ok, 1, samp_t0, false));
    assert(ds41::c1_wide15::is_wide15_eligible(cfg, ctrl_ok, 1, samp_t1, false));

    // Disabled config -> false
    WideDraft15Config off = cfg; off.enabled = false;
    assert(!ds41::c1_wide15::is_wide15_eligible(off, ctrl_ok, 1, samp_t0, false));

    // Any C >= 2 or draining singleton -> false
    assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ctrl_ok, 2, samp_t0, false));
    assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ctrl_ok, 4, samp_t0, false));
    assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ctrl_ok, 8, samp_t0, false));
    auto drain = ok; drain.live_request_count = 2;
    assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ds41::c1::is_c1_controller_eligible(drain), 1, samp_t0, false));
    auto c2 = ok; c2.live_request_count = 2; c2.eligible_decode_count = 2;
    assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ds41::c1::is_c1_controller_eligible(c2), 2, samp_t0, false));

    // Block/Token verify or use_block_verify -> false
    assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ctrl_ok, 1, samp_t0, true));
    for (auto pol : {SpecVerifyPolicy::Token, SpecVerifyPolicy::Block, SpecVerifyPolicy::C1Block}) {
        auto bp = ok; bp.spec_verify_policy = pol;
        const bool s_ok = ds41::c1::is_pld_sampler_eligible(true, pol, true, 0.7f, 1.0f, 0);
        assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ds41::c1::is_c1_controller_eligible(bp), 1, s_ok, false));
    }

    // Unsupported sampler filters at T > 0 -> false
    const bool samp_top_p = ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, 0.7f, 0.95f, 0);
    const bool samp_top_k = ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, 0.7f, 1.0f, 40);
    const bool samp_nostoch = ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, false, 0.7f, 1.0f, 0);
    assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ctrl_ok, 1, samp_top_p, false));
    assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ctrl_ok, 1, samp_top_k, false));
    assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ctrl_ok, 1, samp_nostoch, false));

    // C1 GPU pipeline active -> false
    auto pipe = ok; pipe.c1_gpu_pipeline_enabled = true;
    assert(!ds41::c1_wide15::is_wide15_eligible(cfg, ds41::c1::is_c1_controller_eligible(pipe), 1, samp_t0, false));
}

void test_k8_unlocked_cost_and_primary_ms() {
    clear_wide15_env();
    const TreeCostV2Config base = TreeCostV2Config::from_env();
    const uint64_t orig_digest = base.digest_u64();
    assert(orig_digest == 0xa7e8257f75ec951fULL);
    assert(!base.k8_unlocked && std::fabs(base.step_ms[9] - 38.50) < 1e-9);

    WideDraft15Config wcfg = WideDraft15Config::from_env(base);
    wcfg.enabled = true;
    // Regression check: by default (unlock_k8 == false), M=9 remains locked so neural-only steps skip M=8->9 cliff!
    assert(!wcfg.unlock_k8);
    const uint64_t dig_k8_off = wcfg.digest_u64();
    const TreeCostV2Config kept_base = ds41::c1_wide15::make_k8_unlocked_cost(base, wcfg);
    assert(!kept_base.k8_unlocked && std::fabs(kept_base.step_ms[9] - 38.50) < 1e-9);

    // Opt-in DS41_C1_WIDE_UNLOCK_K8=1 folds into digest and unlocks K=8 at calibrated M=9 price!
    ::setenv("DS41_C1_WIDE_DRAFT_15", "1", 1);
    ::setenv("DS41_C1_WIDE_UNLOCK_K8", "1", 1);
    wcfg = WideDraft15Config::from_env(base);
    assert(wcfg.enabled && wcfg.unlock_k8);
    assert(wcfg.digest_u64() != dig_k8_off);
    const TreeCostV2Config unlocked = ds41::c1_wide15::make_k8_unlocked_cost(base, wcfg);

    // Regression check: opt_tree.valid==false && k_slot==15 && p1<0.60 && p2>0.22
    // MUST NOT enter legacy plan_selective_fork() and push M=16 -> M=17!
    assert(!ds41::c1_wide15::allow_legacy_selective_fork(true, /*has_sam_chain=*/true, 15, 16));
    assert(!ds41::c1_wide15::allow_legacy_selective_fork(true, /*has_sam_chain=*/false, 15, 16));
    assert(!ds41::c1_wide15::allow_legacy_selective_fork(true, /*has_sam_chain=*/true, 8, 9));
    assert(!ds41::c1_wide15::allow_legacy_selective_fork(true, /*has_sam_chain=*/false, 9, 10));
    assert(ds41::c1_wide15::allow_legacy_selective_fork(true, /*has_sam_chain=*/false, 7, 8));
    assert(ds41::c1_wide15::allow_legacy_selective_fork(false, /*has_sam_chain=*/true, 15, 16));

    // Base config completely untouched!
    assert(!base.k8_unlocked && std::fabs(base.step_ms[9] - 38.50) < 1e-9);
    assert(base.digest_u64() == orig_digest);

    // Copy unlocks K=8 at calibrated M=9 price (36.60 ms) while preserving M=1..8.
    assert(unlocked.k8_unlocked);
    assert(std::fabs(unlocked.step_ms[9] - 36.60) < 1e-9);
    for (int m = 1; m <= 8; ++m) {
        assert(std::fabs(unlocked.step_ms[m] - base.step_ms[m]) < 1e-9);
    }

    // High-confidence chain: blocked at K=7 under base (38.50 + 5% untested hurdle), unlocks K=8 under unlocked!
    const float conf_hi[8] = {0.97f, 0.97f, 0.97f, 0.97f, 0.97f, 0.97f, 0.97f, 0.97f};
    const int k_base = ds41::c1::select_verify_k_linear(8, conf_hi, base, 0.0, nullptr, false, 8);
    const int k_unl  = ds41::c1::select_verify_k_linear(8, conf_hi, unlocked, 0.0, nullptr, false, 8);
    assert(k_base == 7);
    assert(k_unl == 8);

    const double p1_hi[8] = {0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97};
    double e7 = 1.0, r7 = 1.0;
    for (int j = 0; j < 7; ++j) { r7 *= p1_hi[j]; e7 += r7; }
    assert(!ds41::c1::should_choose_linear_k8(p1_hi, 8, e7, base.primary_ms(7), base, 0.0, nullptr, false));
    assert(ds41::c1::should_choose_linear_k8(p1_hi, 8, e7, unlocked.primary_ms(7), unlocked, 0.0, nullptr, false));

    // Low-confidence prose chain: must NOT pick K=8 even when unlocked!
    const float conf_lo[8] = {0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f};
    assert(ds41::c1::select_verify_k_linear(8, conf_lo, unlocked, 0.0, nullptr, false, 8) < 8);

    // primary_ms checks across k = 0..15 + kv_delta_ms.
    for (int k = 0; k <= 7; ++k) {
        assert(std::fabs(ds41::c1_wide15::primary_ms(base, wcfg, k, 0.0) - base.primary_ms(k)) < 1e-9);
    }
    for (int k = 8; k <= 15; ++k) {
        assert(std::fabs(ds41::c1_wide15::primary_ms(base, wcfg, k, 0.0) - wcfg.step_ms[k + 1]) < 1e-9);
        assert(std::fabs(ds41::c1_wide15::primary_ms(base, wcfg, k, 4.5) - (wcfg.step_ms[k + 1] + 4.5)) < 1e-9);
    }
    // Negative / NaN kv_delta_ms treated safely as 0.
    assert(std::fabs(ds41::c1_wide15::primary_ms(base, wcfg, 12, -5.0) - wcfg.step_ms[13]) < 1e-9);
    assert(std::fabs(ds41::c1_wide15::primary_ms(base, wcfg, 12, std::numeric_limits<double>::quiet_NaN()) -
                     wcfg.step_ms[13]) < 1e-9);
}

void test_wide_pld_ramp_and_selection() {
    clear_wide15_env();
    const TreeCostV2Config base = TreeCostV2Config::from_env();
    WideDraft15Config wcfg = WideDraft15Config::from_env(base);
    wcfg.enabled = true;
    C1AdaptConfig acfg = C1AdaptConfig::from_env();
    C1AdaptiveDepthState st{};
    st.reset(5);

    // 1. Two-stage ramp:
    //    - Cold start (!last_pld_full), match_len=10 -> stays at neural_k (5)
    PldResult cand{};
    cand.count = 15u;
    cand.match_len = 10u;
    assert(ds41::c1_wide15::wide_pld_target(cand, 5, st, wcfg, 15) == 5);

    //    - Cold start (!last_pld_full), match_len=16, cooldown==0 -> Stage 1 ramps to 11!
    cand.match_len = 16u;
    assert(ds41::c1_wide15::wide_pld_target(cand, 5, st, wcfg, 15) == 11);

    //    - Cooldown > 0 suppresses Stage 1 ramp even on match_len=20!
    st.pld_cooldown = 1;
    cand.match_len = 20u;
    assert(ds41::c1_wide15::wide_pld_target(cand, 5, st, wcfg, 15) == 5);
    st.pld_cooldown = 0;

    //    - After full PLD accept (last_pld_full == true): match_len >= 12 -> Stage 2 ramps to 15!
    st.observe_pld_step(11, 11);
    assert(st.last_pld_full);
    cand.match_len = 12u;
    assert(ds41::c1_wide15::wide_pld_target(cand, 5, st, wcfg, 15) == 15);
    //    - Respects room & max_total_k!
    assert(ds41::c1_wide15::wide_pld_target(cand, 5, st, wcfg, 10) == 10);
    WideDraft15Config w12 = wcfg; w12.max_total_k = 12;
    assert(ds41::c1_wide15::wide_pld_target(cand, 5, st, w12, 15) == 12);
    //    - Match_len < 12 drops back to neural_k even with last_pld_full == true.
    cand.match_len = 11u;
    assert(ds41::c1_wide15::wide_pld_target(cand, 5, st, wcfg, 15) == 5);

    // 2. Full rate sweep selects K=15 on sustained exact copy!
    for (int i = 0; i < 4; ++i) st.observe_pld_step(11, 11);
    cand.count = 15u;
    cand.match_len = 20u;
    const auto sel15 = ds41::c1_wide15::select_wide_pld_draft(
        cand, 5, 15, st, acfg, base, wcfg, 0.0, 3.35);
    assert(sel15.use_pld && sel15.kind == PldDecisionKind::FullHit && sel15.chosen_k == 15);

    // 3. Survival cliff at depth 6: repeated (15 drafted, 6 accepted) MUST truncate chosen_k near 6!
    C1AdaptiveDepthState st_cliff{};
    st_cliff.reset(5);
    for (int i = 0; i < 6; ++i) st_cliff.observe_pld_step(15, 6);
    const auto sel_cliff = ds41::c1_wide15::select_wide_pld_draft(
        cand, 5, 15, st_cliff, acfg, base, wcfg, 0.0, 3.35);
    assert(sel_cliff.use_pld && sel_cliff.chosen_k == 6);

    // 4. Strong competing neural rate rejects unprofitable PLD!
    C1AdaptiveDepthState st_fast{};
    st_fast.reset(5);
    st_fast.neural_steps = 10;
    st_fast.neural_rate_ema = 0.50; // 500 tok/s unbeatable neural
    const auto sel_rej = ds41::c1_wide15::select_wide_pld_draft(
        cand, 5, 15, st_fast, acfg, base, wcfg, 0.0, 3.35);
    assert(!sel_rej.use_pld && sel_rej.kind == PldDecisionKind::FullRejected);

    // 5. Partial hit requires match_len >= max(min_match + 2, 8) and 1.05x margin!
    C1AdaptiveDepthState st_part{};
    st_part.reset(5);
    st_part.neural_steps = 5;
    st_part.neural_rate_ema = 0.13;
    PldResult pcand{};
    pcand.count = 4u;
    pcand.match_len = 7u; // < 8 -> Miss
    assert(ds41::c1_wide15::select_wide_pld_draft(pcand, 5, 5, st_part, acfg, base, wcfg, 0.0, 3.35).kind ==
           PldDecisionKind::Miss);
    pcand.match_len = 10u; // >= 8 and profitable -> PartialHit
    const auto sel_ph = ds41::c1_wide15::select_wide_pld_draft(pcand, 5, 5, st_part, acfg, base, wcfg, 0.0, 3.35);
    assert(sel_ph.use_pld && sel_ph.kind == PldDecisionKind::PartialHit && sel_ph.chosen_k == 4);

    // 6. Full candidate (1.00x threshold) is NOT blocked when a partial candidate fails 1.05x!
    C1AdaptiveDepthState st_edge{};
    st_edge.reset(5);
    for (int i = 0; i < 6; ++i) st_edge.observe_pld_step(5, 4); // depth 5 fails, so m=4 has slightly higher raw rate
    PldResult ecand{};
    ecand.count = 5u;
    ecand.match_len = 10u;
    const double t4 = std::max(5.0, ds41::c1_wide15::primary_ms(base, wcfg, 4, 0.0) - 3.35);
    const double t5 = std::max(5.0, ds41::c1_wide15::primary_ms(base, wcfg, 5, 0.0) - 3.35);
    const double r4 = st_edge.pld_surv.expected_emit(4, 0.90, C1AdaptiveDepthState::kPriorWeight) / t4;
    const double r5 = st_edge.pld_surv.expected_emit(5, 0.90, C1AdaptiveDepthState::kPriorWeight) / t5;
    assert(r4 > r5);
    st_edge.neural_steps = 5;
    // Place neural_rate just below r5 so r5 >= neural_rate while r4 < 1.05 * neural_rate!
    if (r4 < r5 * 1.05) {
        st_edge.neural_rate_ema = r5 * 0.995;
        const auto sel_edge = ds41::c1_wide15::select_wide_pld_draft(
            ecand, 5, 5, st_edge, acfg, base, wcfg, 0.0, 3.35);
        assert(sel_edge.use_pld && sel_edge.kind == PldDecisionKind::FullHit && sel_edge.chosen_k == 5);
    }
}

void test_wide_tail_selection() {
    clear_wide15_env();
    const TreeCostV2Config base = TreeCostV2Config::from_env();
    WideDraft15Config wcfg = WideDraft15Config::from_env(base);
    wcfg.enabled = true;
    CensoredSurvivalWindow pld_surv{};

    // 1. Disabled -> 0
    WideDraft15Config off = wcfg; off.enabled = false;
    assert(ds41::c1_wide15::select_wide_tail_len(7, 6.8, 0.75, 8, 12, 2, pld_surv, base, off) == 0);

    // 2. Low-reach prose (s_neural < min_tail_reach = 0.45) -> strictly 0!
    assert(ds41::c1_wide15::select_wide_tail_len(5, 4.1, 0.32, 10, 16, 2, pld_surv, base, wcfg) == 0);
    assert(ds41::c1_wide15::select_wide_tail_len(5, 4.4, 0.449, 10, 16, 2, pld_surv, base, wcfg) == 0);

    // 3. Short match_len < 4 or tail_avail < min_chain -> 0!
    assert(ds41::c1_wide15::select_wide_tail_len(7, 6.8, 0.75, 8, 3, 2, pld_surv, base, wcfg) == 0);
    assert(ds41::c1_wide15::select_wide_tail_len(7, 6.8, 0.75, 1, 12, 2, pld_surv, base, wcfg) == 0);

    // 4. Non-finite inputs -> fail-closed 0!
    const double nan = std::numeric_limits<double>::quiet_NaN();
    assert(ds41::c1_wide15::select_wide_tail_len(7, nan, 0.75, 8, 12, 2, pld_surv, base, wcfg) == 0);
    assert(ds41::c1_wide15::select_wide_tail_len(7, 6.8, nan, 8, 12, 2, pld_surv, base, wcfg) == 0);

    // 5. High-reach code/JSON chain extends cleanly up to K_total = 15 (add = 8 after k_neural = 7)!
    const int add_code = ds41::c1_wide15::select_wide_tail_len(
        7, 6.85, 0.75, 8, 14, 2, pld_surv, base, wcfg, 0.0);
    assert(add_code == 8);

    // Respects max_total_k!
    WideDraft15Config w11 = wcfg; w11.max_total_k = 11;
    assert(ds41::c1_wide15::select_wide_tail_len(7, 6.85, 0.75, 8, 14, 2, pld_surv, base, w11, 0.0) == 4);

    // 6. Poisoned tail survival (repeated 0/5 failures) self-throttles back to 0!
    CensoredSurvivalWindow bad_surv{};
    for (int i = 0; i < 6; ++i) bad_surv.observe(5, 0);
    assert(ds41::c1_wide15::select_wide_tail_len(7, 6.85, 0.75, 8, 14, 2, bad_surv, base, wcfg, 0.0) == 0);

    // 7. Marginal reach stops at intermediate optimal add* (does not over-extend to 15).
    const int add_marg = ds41::c1_wide15::select_wide_tail_len(
        5, 4.65, 0.46, 10, 4, 2, pld_surv, base, wcfg, 0.0);
    assert(add_marg > 0 && add_marg < 10);

    // 8. Long-context kv_delta_ms increases or preserves optimal tail length (fixed overhead amortized).
    const int add_longctx = ds41::c1_wide15::select_wide_tail_len(
        5, 4.65, 0.46, 10, 4, 2, pld_surv, base, wcfg, 25.0);
    assert(add_longctx >= add_marg);

    // 9. Exact tie retains 0 (never appends zero-EV rows).
    //    Construct base rate == candidate rate at k_neural=7, add=1 with high e_neural so marginal is <= base.
    assert(ds41::c1_wide15::select_wide_tail_len(7, 12.0, 0.45, 8, 4, 1, pld_surv, base, wcfg, 0.0) == 0);
}

void test_dspark_auto_seed_prefill_bugfix() {
    constexpr int kMaxNeural = 8;

    // Critical latent bug fix: B == 1 speculative verify (has_any_spec_snapshot == true)
    // with M = 10..16 MUST NEVER classify as prefill chunk!
    for (int M = 2; M <= 16; ++M) {
        assert(!ds41::c1_wide15::classify_dspark_auto_seed_prefill(
            M, /*last_only_head=*/false, /*do_head=*/true, /*prompt_total_len=*/0u,
            /*contiguous_single_slot=*/true, /*has_any_spec_snapshot=*/true,
            /*first_pos=*/128, kMaxNeural));
        // Even at first_pos == 0 with active spec snapshot -> still false!
        assert(!ds41::c1_wide15::classify_dspark_auto_seed_prefill(
            M, /*last_only_head=*/false, /*do_head=*/true, /*prompt_total_len=*/0u,
            /*contiguous_single_slot=*/true, /*has_any_spec_snapshot=*/true,
            /*first_pos=*/0, kMaxNeural));
    }

    // Prefill chunks (has_any_spec_snapshot == false) remain 100% identical to 10_step_common.cuh:454!
    assert(ds41::c1_wide15::classify_dspark_auto_seed_prefill(16, false, true, 0u, true, false, 128, kMaxNeural));
    assert(ds41::c1_wide15::classify_dspark_auto_seed_prefill(10, false, true, 0u, true, false, 128, kMaxNeural));
    assert(!ds41::c1_wide15::classify_dspark_auto_seed_prefill(9, false, true, 0u, true, false, 128, kMaxNeural));
    assert(ds41::c1_wide15::classify_dspark_auto_seed_prefill(4, false, true, 0u, true, false, 0, kMaxNeural));
    assert(ds41::c1_wide15::classify_dspark_auto_seed_prefill(4, true, true, 0u, false, false, 64, kMaxNeural));
    assert(ds41::c1_wide15::classify_dspark_auto_seed_prefill(4, false, false, 0u, false, false, 64, kMaxNeural));
    assert(ds41::c1_wide15::classify_dspark_auto_seed_prefill(4, false, true, 128u, false, false, 64, kMaxNeural));
    assert(!ds41::c1_wide15::classify_dspark_auto_seed_prefill(1, true, true, 1u, true, false, 0, kMaxNeural));
}

void test_survival_window_and_spec_stats_wide15() {
    // 1. CensoredSurvivalWindow supports K <= 15 with zero extra bytes.
    static_assert(CensoredSurvivalWindow::kMaxDepth == 15);
    CensoredSurvivalWindow w{};
    w.observe(15, 15); // censored full accept
    w.observe(15, 10); // uncensored rejection at depth 11
    for (int d = 1; d <= 10; ++d) {
        assert(std::fabs(w.km_survival(d) - 1.0) < 1e-12);
    }
    for (int d = 11; d <= 15; ++d) {
        assert(std::fabs(w.km_survival(d) - 0.5) < 1e-12);
    }
    const double e15 = w.expected_emit(15, 0.90, 2.0);
    const double e10 = w.expected_emit(10, 0.90, 2.0);
    assert(std::isfinite(e15) && e15 > e10 && e15 <= 16.0);

    // 2. C1SpecStats records M=1..16, overflow M=17, pld_K=0..15, and wide_tail_* accurately.
    C1SpecStats stats{};
    stats.record_step(DraftSource::PLD, 15, 14, 16, false);
    stats.record_step(DraftSource::PLD, 11, 11, 12, false);
    stats.record_step(DraftSource::Neural, 13, 11, 14, false, /*wide_tail_k=*/6, /*wide_tail_acc=*/4);
    stats.record_step(DraftSource::Neural, 8, 8, 9, true);
    stats.record_step(DraftSource::Neural, 5, 3, 17, false); // overflow M > 16 -> [0]

    assert(stats.steps_total == 5u);
    assert(stats.pld_steps == 2u && stats.neural_steps == 3u);
    assert(stats.verify_m_hist[16] == 1u);
    assert(stats.verify_m_hist[12] == 1u);
    assert(stats.verify_m_hist[14] == 1u);
    assert(stats.verify_m_hist[9] == 1u);
    assert(stats.verify_m_hist[0] == 1u);
    assert(stats.pld_k_hist[15] == 1u && stats.pld_k_hist[11] == 1u);
    assert(stats.neural_k_hist[7] == 1u); // 13 - 6 = 7
    assert(stats.neural_k_hist[8] == 1u);
    assert(stats.wide_tail_steps == 1u);
    assert(stats.wide_tail_drafted == 6u && stats.wide_tail_accepted == 4u);
    assert(stats.k8_linear_selected == 1u);
    stats.log_summary("wide15_unit_test");
}

void test_binv_determinism_and_ema_non_distortion() {
    clear_wide15_env();
    const TreeCostV2Config base = TreeCostV2Config::from_env();
    WideDraft15Config wcfg = WideDraft15Config::from_env(base);
    wcfg.enabled = true;
    const TreeCostV2Config eff = ds41::c1_wide15::make_k8_unlocked_cost(base, wcfg);
    const C1AdaptConfig acfg = C1AdaptConfig::from_env();

    auto run_trace = [&]() -> std::vector<int> {
        C1AdaptiveDepthState st{};
        st.reset(5);
        std::vector<int> decisions;
        for (int step = 0; step < 48; ++step) {
            const int nk = st.select_neural_width(acfg, eff, 5, 8, 0.0, 0.25);
            PldResult cand{};
            cand.count = static_cast<uint8_t>((step % 4 == 0) ? 15 : 0);
            cand.match_len = static_cast<uint8_t>((step % 4 == 0) ? 18 : 0);
            const int tgt = ds41::c1_wide15::wide_pld_target(cand, nk, st, wcfg, 15);
            const auto psel = ds41::c1_wide15::select_wide_pld_draft(
                cand, nk, tgt, st, acfg, eff, wcfg, 0.0, 3.35);
            if (psel.use_pld) {
                decisions.push_back(100 + psel.chosen_k);
                st.observe_pld_step(psel.chosen_k, psel.chosen_k);
            } else {
                const int add = ds41::c1_wide15::select_wide_tail_len(
                    nk, static_cast<double>(nk) + 0.5, 0.72, 8, 12, 2, st.pld_surv, eff, wcfg, 0.0);
                decisions.push_back(nk * 10 + add);
                const int emitted = nk + add + 1;
                const int neural_emitted = (add > 0) ? std::min(emitted, nk + 1) : emitted;
                const double mod_ms = C1AdaptiveDepthState::modeled_primary_ms(eff, nk, 0.0);
                st.observe_neural_step(nk, nk, neural_emitted, mod_ms, 5, acfg);
                if (add > 0) st.pld_surv.observe(add, add);
            }
        }
        // Verify neural_rate_ema stays strictly bounded by neural rate (never inflated by 16-tok wide tail!).
        assert(st.neural_rate_ema > 0.15 && st.neural_rate_ema < 0.26);
        return decisions;
    };

    const auto run1 = run_trace();
    const auto run2 = run_trace();
    assert(run1 == run2);
}

} // namespace

int main() {
    test_defaults_parsing_and_startup_digest();
    test_strict_b1_eligibility();
    test_k8_unlocked_cost_and_primary_ms();
    test_wide_pld_ramp_and_selection();
    test_wide_tail_selection();
    test_dspark_auto_seed_prefill_bugfix();
    test_survival_window_and_spec_stats_wide15();
    test_binv_determinism_and_ema_non_distortion();
    std::puts("test_c1_wide_draft15_host: ALL PASSED");
    return 0;
}
