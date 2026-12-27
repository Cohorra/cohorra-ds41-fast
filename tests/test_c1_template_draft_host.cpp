// tests/test_c1_template_draft_host.cpp — Host + ASan/UBSan verification for
//   `DS41_C1_TEMPLATE_DRAFT` (strictly B == 1 structural
//   template & linear numeric-delta suffix drafter).

#include "ds41_c1_template_draft.hpp"
#include "ds41_c1_wide_draft15.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_fails;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));           \
        }                                                                                  \
    } while (0)

struct EnvGuard {
    std::string name;
    bool        had = false;
    std::string old;
    explicit EnvGuard(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            old = v;
        }
    }
    ~EnvGuard() {
        if (had) ::setenv(name.c_str(), old.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
    void set(const char* v) { ::setenv(name.c_str(), v, 1); }
    void unset() { ::unsetenv(name.c_str()); }
};

// Build a synthetic vocabulary covering bare 0..999, zero-padded 00..09, 000..099,
// and space-prefixed numbers plus structural JSON/CSV tokens.
struct TestVocab {
    static constexpr int32_t kNumBase      = 1000; // 1000..1999 => "0".."999"
    static constexpr int32_t kPad2Base     = 2000; // 2000..2009 => "00".."09"
    static constexpr int32_t kPad3Base     = 2100; // 2100..2199 => "000".."099"
    static constexpr int32_t kSpaceNumBase = 3000; // 3000..3099 => " 0".." 99"

    // Structural literal token IDs
    static constexpr int32_t kLBrace    = 10; // "{"
    static constexpr int32_t kIdKey     = 11; // "\"id\""
    static constexpr int32_t kColonSp   = 12; // ": "
    static constexpr int32_t kCommaSp   = 13; // ", "
    static constexpr int32_t kStatusKey = 14; // "\"status\""
    static constexpr int32_t kOkVal     = 15; // "\"ok\""
    static constexpr int32_t kRBrace    = 16; // "}"
    static constexpr int32_t kComma     = 17; // ","
    static constexpr int32_t kTrue      = 18; // "true"
    static constexpr int32_t kNewline   = 19; // "\n"
    static constexpr int32_t kRowPrefix = 20; // "\"row_"
    static constexpr int32_t kQuote     = 21; // "\""
    static constexpr int32_t kNameKey   = 22; // "\"name\""
    static constexpr int32_t kQuoteCom  = 23; // "\","
    static constexpr int32_t kRoleKey   = 24; // " \"role\""
    static constexpr int32_t kAdminVal  = 25; // "\"admin\""
    static constexpr int32_t kAlpha     = 40;
    static constexpr int32_t kBeta      = 41;
    static constexpr int32_t kGamma     = 42;
    static constexpr int32_t kAlice     = 43;
    static constexpr int32_t kBob       = 44;
    static constexpr int32_t kSmith     = 45;
    static constexpr int32_t kCharlie   = 46;

    static int32_t num(int v) noexcept { return kNumBase + v; }
    static int32_t pad2(int v) noexcept { return (v < 10) ? (kPad2Base + v) : (kNumBase + v); }
    static int32_t pad3(int v) noexcept { return (v < 100) ? (kPad3Base + v) : (kNumBase + v); }
    static int32_t snum(int v) noexcept { return kSpaceNumBase + v; }

    static void populate(ds41::c1_template::NumericTokenMap& m) {
        char buf[16];
        for (int v = 0; v <= 999; ++v) {
            const int n = std::snprintf(buf, sizeof(buf), "%d", v);
            m.register_token(kNumBase + v, buf, static_cast<size_t>(n));
        }
        for (int v = 0; v <= 9; ++v) {
            const int n = std::snprintf(buf, sizeof(buf), "%02d", v);
            m.register_token(kPad2Base + v, buf, static_cast<size_t>(n));
        }
        for (int v = 0; v <= 99; ++v) {
            const int n = std::snprintf(buf, sizeof(buf), "%03d", v);
            m.register_token(kPad3Base + v, buf, static_cast<size_t>(n));
        }
        for (int v = 0; v <= 99; ++v) {
            const int n = std::snprintf(buf, sizeof(buf), " %d", v);
            m.register_token(kSpaceNumBase + v, buf, static_cast<size_t>(n));
        }
    }
};

void test_default_off_and_gating() {
    using namespace ds41::c1_template;
    EnvGuard g_tmpl("DS41_C1_TEMPLATE_DRAFT");
    EnvGuard g_wide("DS41_C1_WIDE_DRAFT_15");

    g_tmpl.unset();
    g_wide.unset();
    const auto def = TemplateDraftConfig::from_env();
    CHECK(!def.enabled, "DS41_C1_TEMPLATE_DRAFT must default OFF");
    CHECK(def.digest_u64() == 0ULL, "default-OFF digest_u64 must be 0ULL");
    const uint64_t seed = 0x123456789ABCDEF0ULL;
    CHECK(fold_startup_agreement(seed, def.digest_u64()) == seed,
          "default-OFF startup fold must leave digest bit-identical");

    for (const char* bad : {"", "0", "2", "true", "on", "1 "}) {
        g_tmpl.set(bad);
        const auto c = TemplateDraftConfig::from_env();
        CHECK(!c.enabled && c.digest_u64() == 0ULL, "non-literal-'1' must stay OFF");
    }

    g_tmpl.set("1");
    const auto on = TemplateDraftConfig::from_env();
    CHECK(on.enabled, "literal '1' enables DS41_C1_TEMPLATE_DRAFT");
    CHECK(on.digest_u64() != 0ULL, "enabled digest must be non-zero");
    CHECK(fold_startup_agreement(seed, on.digest_u64()) != seed,
          "enabled startup fold must alter digest");

    // Strict B == 1 gating via c1_wide15_step
    g_wide.set("1");
    const auto wcfg = ds41::c1_wide15::WideDraft15Config::from_env();
    const bool wide_c1 = ds41::c1_wide15::is_wide15_eligible(wcfg, true, 1, true, false);
    const bool wide_c4 = ds41::c1_wide15::is_wide15_eligible(wcfg, false, 4, true, false);
    const bool wide_c8 = ds41::c1_wide15::is_wide15_eligible(wcfg, false, 8, true, false);
    const bool wide_bv = ds41::c1_wide15::is_wide15_eligible(wcfg, true, 1, true, true);
    CHECK(is_template_draft_eligible(on, wide_c1), "eligible on B==1 non-BV when wide15 active");
    CHECK(!is_template_draft_eligible(on, wide_c4), "NEVER eligible on B==4");
    CHECK(!is_template_draft_eligible(on, wide_c8), "NEVER eligible on B==8");
    CHECK(!is_template_draft_eligible(on, wide_bv), "NEVER eligible on BlockVerify");
    CHECK(!is_template_draft_eligible(def, wide_c1), "OFF when DS41_C1_TEMPLATE_DRAFT=0");
}

void test_tokenizer_json_loader() {
    using namespace ds41::c1_template;
    const std::string json =
        R"({"version":"1.0","added_tokens":[{"id":128000,"content":"<|bos|>"}],)"
        R"("model":{"type":"BPE","vocab":{)"
        R"("hello":10,"0":100,"1":101,"2":102,"9":109,"10":110,"99":199,"100":200,)"
        R"("01":301,"02":302,"09":309,"001":401,"002":402,)"
        R"("\u01201":501,"\u01202":502," 3":503,"\"quote\"":600,"12345":700}}})";

    NumericTokenMap m;
    CHECK(m.load_from_tokenizer_json_bytes(json.data(), json.size()), "tokenizer.json vocab parse succeeded");
    CHECK(m.loaded(), "map reports loaded");
    CHECK(m.digit_token(0) == 100 && m.digit_token(1) == 101 && m.digit_token(9) == 109, "digit reverse map");
    CHECK(m.encode(10, 0, false) == 110 && m.encode(100, 0, false) == 200, "bare multi-digit encode");
    CHECK(m.encode(1, 2, false) == 301 && m.encode(9, 2, false) == 309 && m.encode(10, 2, false) == 110,
          "zero-padded width-2 encode & carry to 10");
    CHECK(m.encode(1, 3, false) == 401 && m.encode(100, 3, false) == 200,
          "zero-padded width-3 encode & carry to 100");
    CHECK(m.encode(1, 0, true) == 501 && m.encode(2, 0, true) == 502 && m.encode(3, 0, true) == 503,
          "UTF-8 \\u0120 and ASCII space leading-space numbers");

    TokenNumMeta meta{};
    CHECK(!m.decode(10, &meta), "non-numeric 'hello' not decoded");
    CHECK(!m.decode(600, &meta), "escaped quote string not decoded");
    CHECK(!m.decode(700, &meta), "5-digit number ignored");
    CHECK(m.decode(302, &meta) && meta.val == 2 && meta.pad_width == 2u && !meta.leading_space(), "decode '02'");
    CHECK(m.decode(501, &meta) && meta.val == 1 && meta.leading_space(), "decode '\\u01201'");

    // Malformed / truncated JSON fails closed cleanly.
    const std::string bad1 = R"({"model":{"vocab":{"1":)}})";
    CHECK(!m.load_from_tokenizer_json_bytes(bad1.data(), bad1.size()), "malformed JSON returns false");
    CHECK(!m.loaded(), "failed load clears map");
    CHECK(!m.load_from_tokenizer_json_bytes("", 0u), "empty buffer returns false");
}

void test_json_incrementing_records() {
    using namespace ds41::c1_template;
    using V = TestVocab;

    TemplateDrafter td;
    V::populate(td.num_map());

    // {"id": 1, "status": "ok"}, {"id": 2, "status": "ok"}, {"id": 3
    auto append_rec = [](std::vector<int32_t>& h, int id, bool complete) {
        h.push_back(V::kLBrace);
        h.push_back(V::kIdKey);
        h.push_back(V::kColonSp);
        h.push_back(V::num(id));
        if (!complete) return;
        h.push_back(V::kCommaSp);
        h.push_back(V::kStatusKey);
        h.push_back(V::kColonSp);
        h.push_back(V::kOkVal);
        h.push_back(V::kRBrace);
        h.push_back(V::kCommaSp);
    };

    std::vector<int32_t> hist;
    append_rec(hist, 1, true);
    append_rec(hist, 2, true);
    append_rec(hist, 3, false); // frontier right after "3"

    ds41::pld::PromptLookup pld;
    pld.append_batch(hist.data(), hist.size());

    // Verbatim PLD misses because ("{", "\"id\"", ": ", "3") has never appeared before.
    const auto verbatim = pld.propose(15);
    CHECK(verbatim.count == 0u, "verbatim PLD misses on new incrementing ID=3");

    // TemplateDrafter predicts all 15 tokens: , "status": "ok"}, {"id": 4, "status": "ok"},
    const auto res = td.propose(pld, 15);
    CHECK(res.matcher_kind == TemplateResult::kKindStride, "stride matcher selected");
    CHECK(res.has_numeric_delta, "numeric delta active");
    CHECK(res.pld.count == 15u, "predicts full K=15 tokens across record boundary");
    CHECK(res.pld.distance == 10u, "exact stride P=10");
    CHECK(res.pld.match_len >= 12u, "honest structural match_len >= 12");

    const int32_t expected[15] = {
        V::kCommaSp, V::kStatusKey, V::kColonSp, V::kOkVal, V::kRBrace, V::kCommaSp,
        V::kLBrace, V::kIdKey, V::kColonSp, V::num(4),
        V::kCommaSp, V::kStatusKey, V::kColonSp, V::kOkVal, V::kRBrace
    };
    for (int j = 0; j < 15; ++j) {
        CHECK(res.pld.tokens[j] == expected[j], "JSON record predicted token matches exact ground truth including id=4");
    }

    // Verify end-to-end integration with WideDraft15 select_wide_pld_draft gate!
    ds41::c1::C1AdaptConfig adapt_cfg{};
    ds41::c1::TreeCostV2Config cost_v2{};
    cost_v2.enabled = true;
    ds41::c1_wide15::WideDraft15Config wcfg{};
    wcfg.enabled = true;
    ds41::c1::C1AdaptiveDepthState st{};
    st.last_pld_full = true;
    const int target_k = ds41::c1_wide15::wide_pld_target(res.pld, 5, st, wcfg, 15);
    CHECK(target_k == 15, "wide_pld_target unlocks full K=15 for template match");
    const auto sel = ds41::c1_wide15::select_wide_pld_draft(
        res.pld, 5, target_k, st, adapt_cfg, cost_v2, wcfg, 0.0, 3.35);
    CHECK(sel.use_pld && sel.chosen_k >= 12 && sel.chosen_k <= 15,
          "select_wide_pld_draft accepts template draft with K=12..15");

    // Also test frontier at `{` where verbatim PLD matches stale id=2 at distance=10,
    // while TemplateDrafter predicts fresh id=3!
    std::vector<int32_t> hist_at_brace;
    append_rec(hist_at_brace, 1, true);
    append_rec(hist_at_brace, 2, true);
    hist_at_brace.push_back(V::kLBrace);
    ds41::pld::PromptLookup pld2;
    pld2.append_batch(hist_at_brace.data(), hist_at_brace.size());
    const auto verb2 = pld2.propose(15);
    const auto tmpl2 = td.propose(pld2, 15);
    CHECK(verb2.count > 0u && verb2.distance == 10u && verb2.tokens[2] == V::num(2),
          "verbatim PLD copies stale id=2");
    CHECK(tmpl2.has_numeric_delta && tmpl2.pld.distance == 10u && tmpl2.pld.tokens[2] == V::num(3),
          "TemplateDrafter upgrades stale id=2 -> fresh id=3 at matching stride");
}

void test_padded_and_multitoken_digits() {
    using namespace ds41::c1_template;
    using V = TestVocab;

    // 1. Zero-padded "row_08", "row_09" -> carries cleanly to "row_10"!
    {
        TemplateDrafter td;
        V::populate(td.num_map());
        const std::vector<int32_t> hist = {
            V::kRowPrefix, V::pad2(7), V::kQuote, V::kCommaSp,
            V::kRowPrefix, V::pad2(8), V::kQuote, V::kCommaSp,
            V::kRowPrefix, V::pad2(9), V::kQuote, V::kCommaSp,
        };
        const auto res = td.propose_tokens(hist.data(), hist.size(), 12);
        CHECK(res.pld.count == 12u && res.has_numeric_delta, "zero-padded sequence predicts K=12");
        CHECK(res.pld.tokens[0] == V::kRowPrefix && res.pld.tokens[1] == V::num(10),
              "row_09 carries to row_10");
        CHECK(res.pld.tokens[4] == V::kRowPrefix && res.pld.tokens[5] == V::num(11),
              "second projected record reaches row_11");
        CHECK(res.pld.tokens[9] == V::num(12), "third projected record reaches row_12");
    }

    // 2. Step-by-10 (101 -> 111 -> 121 -> 131)
    {
        TemplateDrafter td;
        V::populate(td.num_map());
        const std::vector<int32_t> hist = {
            V::kLBrace, V::kIdKey, V::kColonSp, V::num(101), V::kRBrace, V::kCommaSp,
            V::kLBrace, V::kIdKey, V::kColonSp, V::num(111), V::kRBrace, V::kCommaSp,
            V::kLBrace, V::kIdKey, V::kColonSp, V::num(121),
        };
        const auto res = td.propose_tokens(hist.data(), hist.size(), 10);
        CHECK(res.pld.count == 10u && res.pld.tokens[5] == V::num(131), "delta=+10 predicts 131");
    }

    // 3. Multi-token single-digit carry ("1","8" -> "1","9" -> "2","0" -> "2","1")
    {
        TemplateDrafter td;
        // Register ONLY single digits "0".."9" (simulating single-digit tokenizer)
        for (int d = 0; d <= 9; ++d) {
            char ch = static_cast<char>('0' + d);
            td.num_map().register_token(V::num(d), &ch, 1u);
        }
        const std::vector<int32_t> hist = {
            V::kRowPrefix, V::num(1), V::num(8), V::kQuote, V::kNewline,
            V::kRowPrefix, V::num(1), V::num(9), V::kQuote, V::kNewline,
        };
        const auto res = td.propose_tokens(hist.data(), hist.size(), 10);
        CHECK(res.pld.count == 10u && res.has_numeric_delta, "multi-token digit carry predicts K=10");
        CHECK(res.pld.tokens[0] == V::kRowPrefix &&
              res.pld.tokens[1] == V::num(2) && res.pld.tokens[2] == V::num(0) &&
              res.pld.tokens[3] == V::kQuote && res.pld.tokens[4] == V::kNewline,
              "19 carries digit-by-digit to 20");
        CHECK(res.pld.tokens[6] == V::num(2) && res.pld.tokens[7] == V::num(1),
              "next projected record reaches 21");
    }
}

void test_csv_and_gapped_fallback() {
    using namespace ds41::c1_template;
    using V = TestVocab;

    TemplateDrafter td;
    V::populate(td.num_map());

    // 1. CSV rows: 10,alpha,true\n 11,beta,true\n 12,...
    // Right after "12,", the next token is an unpredictable name -> MUST return count == 0!
    {
        const std::vector<int32_t> hist_before_name = {
            V::num(10), V::kComma, V::kAlpha, V::kComma, V::kTrue, V::kNewline,
            V::num(11), V::kComma, V::kBeta,  V::kComma, V::kTrue, V::kNewline,
            V::num(12), V::kComma,
        };
        const auto res = td.propose_tokens(hist_before_name.data(), hist_before_name.size(), 15);
        CHECK(res.pld.count == 0u, "CSV stops cleanly right before varying name column");
    }
    // Right after "12,gamma", predicts ",true\n13," and stops right before next varying name!
    {
        const std::vector<int32_t> hist_after_name = {
            V::num(10), V::kComma, V::kAlpha, V::kComma, V::kTrue, V::kNewline,
            V::num(11), V::kComma, V::kBeta,  V::kComma, V::kTrue, V::kNewline,
            V::num(12), V::kComma, V::kGamma,
        };
        const auto res = td.propose_tokens(hist_after_name.data(), hist_after_name.size(), 15);
        CHECK(res.pld.count == 5u && res.has_numeric_delta, "CSV after varying name predicts 5 exact tokens");
        CHECK(res.pld.tokens[0] == V::kComma &&
              res.pld.tokens[1] == V::kTrue &&
              res.pld.tokens[2] == V::kNewline &&
              res.pld.tokens[3] == V::num(13) &&
              res.pld.tokens[4] == V::kComma,
              "CSV predicts ',true\\n13,' and stops before unpredictable name");
    }

    // 2. Variable-length records (stride matcher misses because "Bob Smith" has 2 tokens vs "Alice" 1 token!)
    // Gapped [t[-3], t[-2], *, t[0]] matcher catches `"name": "<varying>",` and projects boilerplate + id=3!
    {
        const std::vector<int32_t> hist_var = {
            // Record 1 (11 tokens): {"name": "Alice", "role": "admin", "id": 1}
            V::kLBrace, V::kNameKey, V::kColonSp, V::kAlice, V::kQuoteCom,
            V::kRoleKey, V::kColonSp, V::kAdminVal, V::kCommaSp, V::kIdKey, V::kColonSp, V::num(1), V::kRBrace, V::kNewline,
            // Record 2 (12 tokens — extra kSmith token breaks fixed stride!):
            V::kLBrace, V::kNameKey, V::kColonSp, V::kBob, V::kSmith, V::kQuoteCom,
            V::kRoleKey, V::kColonSp, V::kAdminVal, V::kCommaSp, V::kIdKey, V::kColonSp, V::num(2), V::kRBrace, V::kNewline,
            // Record 3 frontier after `"Charlie",` (gapped on [kNameKey, kColonSp, *, kQuoteCom]):
            V::kLBrace, V::kNameKey, V::kColonSp, V::kCharlie, V::kQuoteCom,
        };
        const auto res = td.propose_tokens(hist_var.data(), hist_var.size(), 15);
        CHECK(res.matcher_kind == TemplateResult::kKindGapped, "gapped matcher fires on variable-length records");
        CHECK(res.pld.count >= 8u && res.has_numeric_delta, "gapped matcher predicts shared suffix + incremented id=3");
        CHECK(res.pld.tokens[0] == V::kRoleKey &&
              res.pld.tokens[1] == V::kColonSp &&
              res.pld.tokens[2] == V::kAdminVal &&
              res.pld.tokens[3] == V::kCommaSp &&
              res.pld.tokens[4] == V::kIdKey &&
              res.pld.tokens[5] == V::kColonSp &&
              res.pld.tokens[6] == V::num(3) &&
              res.pld.tokens[7] == V::kRBrace,
              "gapped matcher predicts exact role/admin/id=3/} continuation");
    }
}

void test_post_dspark_tail() {
    using namespace ds41::c1_template;
    using V = TestVocab;

    TemplateDrafter td;
    V::populate(td.num_map());

    // Committed: records 1 & 2 complete; neural DSpark drafted `{"id": 3` (4 tokens).
    std::vector<int32_t> comm;
    for (int id : {1, 2}) {
        comm.insert(comm.end(), {
            V::kLBrace, V::kIdKey, V::kColonSp, V::num(id),
            V::kCommaSp, V::kStatusKey, V::kColonSp, V::kOkVal, V::kRBrace, V::kCommaSp
        });
    }
    ds41::pld::PromptLookup pld;
    pld.append_batch(comm.data(), comm.size());

    const int32_t neural_draft[4] = {V::kLBrace, V::kIdKey, V::kColonSp, V::num(3)};
    const auto tail = td.propose_for_tail(pld, neural_draft, 4, 11);
    CHECK(tail.pld.count == 11u && tail.has_numeric_delta, "post-DSpark tail predicts 11 tokens");
    CHECK(tail.pld.tokens[0] == V::kCommaSp && tail.pld.tokens[9] == V::num(4),
          "post-DSpark tail completes record 3 and increments to id=4");

    // Gate via select_wide_tail_len
    ds41::c1::TreeCostV2Config cost_v2{};
    cost_v2.enabled = true;
    ds41::c1_wide15::WideDraft15Config wcfg{};
    wcfg.enabled = true;
    ds41::c1::CensoredSurvivalWindow surv{};
    const int add = ds41::c1_wide15::select_wide_tail_len(
        4, 4.6, 0.85, static_cast<int>(tail.pld.count), static_cast<int>(tail.pld.match_len),
        2, surv, cost_v2, wcfg, 0.0);
    CHECK(add >= 6 && add <= 11, "select_wide_tail_len accepts high-reach template tail");
}

void test_prose_zero_false_triggers_and_latency() {
    using namespace ds41::c1_template;
    using V = TestVocab;

    TemplateDrafter td;
    V::populate(td.num_map());

    // Generate 4096 non-repeating prose-like tokens (Zipf-ish vocab 5000..15000 + occasional common words 100..200).
    std::mt19937 rng(20261226u);
    std::vector<int32_t> prose(4096u);
    for (size_t i = 0; i < prose.size(); ++i) {
        if ((rng() % 5u) == 0u) {
            prose[i] = 100 + static_cast<int32_t>(rng() % 100u);
        } else {
            prose[i] = 5000 + static_cast<int32_t>(rng() % 10000u);
        }
    }

    ds41::pld::PromptLookup pld;
    pld.append_batch(prose.data(), prose.size());

    int false_triggers = 0;
    std::vector<double> us_samples;
    us_samples.reserve(256u);
    for (int step = 0; step < 256; ++step) {
        const int32_t tok = 5000 + static_cast<int32_t>(rng() % 10000u);
        pld.append(tok);
        const auto t0 = std::chrono::steady_clock::now();
        const auto res = td.propose(pld, 15);
        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
        us_samples.push_back(us);
        if (res.pld.count > 0u) ++false_triggers;
    }
    std::sort(us_samples.begin(), us_samples.end());
    const double p99_us = us_samples[(us_samples.size() * 99u) / 100u];
    CHECK(false_triggers == 0, "zero false triggers on 256 non-repeating prose steps");
#if defined(__has_feature)
#define DS41_HAS_ASAN __has_feature(address_sanitizer)
#else
#define DS41_HAS_ASAN 0
#endif
#if !defined(__SANITIZE_ADDRESS__) && !DS41_HAS_ASAN && !defined(__SANITIZE_UNDEFINED__)
    const double max_p99_us = (std::getenv("CI") != nullptr) ? 100.0 : 25.0;
    CHECK(p99_us < max_p99_us, "prose lookup p99 latency must stay within budget");
#endif
    std::printf("  prose 4096-tok negative control: false_triggers=%d, p99=%.2f us\n", false_triggers, p99_us);
}

void test_engine_wiring_contracts() {
    auto slurp = [](const char* path) {
        std::ifstream f(path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), {});
    };
    const std::string e12 = slurp("src/engine/12_step_tp4.cuh");
    const std::string e14 = slurp("src/engine/14_c_api.cuh");
    CHECK(!e12.empty() && !e14.empty(), "engine sources readable");
    CHECK(e12.find("ds41::c1_template::is_template_draft_eligible(") != std::string::npos,
          "12_step_tp4.cuh gates template drafter via is_template_draft_eligible");
    CHECK(e12.find("engine->c1_template_drafter.propose(*r.pld_index, pld_room)") != std::string::npos,
          "12_step_tp4.cuh wires pre-DSpark template fallback");
    CHECK(e12.find("engine->c1_template_drafter.propose_for_tail(") != std::string::npos,
          "12_step_tp4.cuh wires post-DSpark template tail fallback");
    CHECK(e14.find("ds41::c1_template::fold_startup_agreement(") != std::string::npos,
          "14_c_api.cuh folds template draft config into startup agreement");
}

} // namespace

int main() {
    test_default_off_and_gating();
    test_tokenizer_json_loader();
    test_json_incrementing_records();
    test_padded_and_multitoken_digits();
    test_csv_and_gapped_fallback();
    test_post_dspark_tail();
    test_prose_zero_false_triggers_and_latency();
    test_engine_wiring_contracts();
    if (g_fails > 0) {
        std::fprintf(stderr, "FAIL: test_c1_template_draft_host (%d/%d failed)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("PASS: test_c1_template_draft_host (%d checks, 0 failures)\n", g_checks);
    return 0;
}
