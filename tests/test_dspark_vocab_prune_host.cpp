// tests/test_dspark_vocab_prune_host.cpp — Host unit tests for draft-only cyclic-sharded vocab pruning:
//   Draft-Only Cyclic-Sharded Lossless Vocab Pruning (`DS41_DSPARK_VOCAB_PRUNE=1`)
//
// Zero CUDA dependencies; compiles and runs under -Wall -Wextra -Werror and ASan/UBSan.

#include "ds41_dspark_vocab_prune.hpp"
#include "ds41_decode_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#define REQUIRE(cond) do {                                                           \
    if (!(cond)) {                                                                   \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

namespace {

using namespace ds41::dspark_vocab_prune;

struct EnvRestorer {
    ~EnvRestorer() {
        ::unsetenv("DS41_DSPARK_VOCAB_PRUNE");
        ::unsetenv("DS41_DSPARK_VOCAB_LUT");
        ::unsetenv("DS41_DSPARK_VOCAB_DYN_OOV");
    }
};

void test_config_strict_opt_in_and_digest() {
    EnvRestorer guard;
    ::unsetenv("DS41_DSPARK_VOCAB_PRUNE");
    ::unsetenv("DS41_DSPARK_VOCAB_LUT");
    ::unsetenv("DS41_DSPARK_VOCAB_DYN_OOV");

    // Strict literal "1" parsing
    REQUIRE(!Config::parse_strict_opt_in_val(nullptr));
    REQUIRE(!Config::parse_strict_opt_in_val(""));
    REQUIRE(!Config::parse_strict_opt_in_val("0"));
    REQUIRE(!Config::parse_strict_opt_in_val("2"));
    REQUIRE(!Config::parse_strict_opt_in_val("-1"));
    REQUIRE(!Config::parse_strict_opt_in_val("true"));
    REQUIRE(!Config::parse_strict_opt_in_val("10"));
    REQUIRE(!Config::parse_strict_opt_in_val(" 1"));
    REQUIRE(!Config::parse_strict_opt_in_val("1 "));
    REQUIRE(Config::parse_strict_opt_in_val("1"));

    // DynOOV parsing + clamping [512, 8192]
    REQUIRE(Config::parse_dyn_oov_val(nullptr) == kDefaultDynGlobal);
    REQUIRE(Config::parse_dyn_oov_val("") == kDefaultDynGlobal);
    REQUIRE(Config::parse_dyn_oov_val("bad") == kDefaultDynGlobal);
    REQUIRE(Config::parse_dyn_oov_val("1024x") == kDefaultDynGlobal);
    REQUIRE(Config::parse_dyn_oov_val("0") == kMinDynGlobal);
    REQUIRE(Config::parse_dyn_oov_val("128") == kMinDynGlobal);
    REQUIRE(Config::parse_dyn_oov_val("512") == 512);
    REQUIRE(Config::parse_dyn_oov_val("2048") == 2048);
    REQUIRE(Config::parse_dyn_oov_val("8192") == 8192);
    REQUIRE(Config::parse_dyn_oov_val("999999") == kMaxDynGlobal);

    // Disabled by default -> digest == 0ULL and fold is exact no-op
    Config off = Config::from_env();
    REQUIRE(!off.enabled);
    REQUIRE(off.dyn_oov_glob == kDefaultDynGlobal);
    REQUIRE(off.dyn_per_rank(4) == 512);
    REQUIRE(off.dyn_per_rank(3) == 688); // round_up_16(2048 / 3 = 682) == 688
    REQUIRE(off.dyn_per_rank(1) == 2048);
    REQUIRE(off.digest_u64(0x123456789ABCDEF0ULL) == 0ULL);

    const uint64_t base_digest = 0xCAFEBABE12345678ULL;
    REQUIRE(fold_startup_agreement(base_digest, 0ULL) == base_digest);

    // Non-"1" values must stay disabled
    ::setenv("DS41_DSPARK_VOCAB_PRUNE", "2", 1);
    REQUIRE(!Config::from_env().enabled);
    ::setenv("DS41_DSPARK_VOCAB_PRUNE", "true", 1);
    REQUIRE(!Config::from_env().enabled);

    // Exact "1" enables and folds non-zero digest sensitive to lut_digest and dyn_oov_glob
    ::setenv("DS41_DSPARK_VOCAB_PRUNE", "1", 1);
    Config on1 = Config::from_env();
    REQUIRE(on1.enabled);
    const uint64_t tag_a = on1.digest_u64(0x1111111111111111ULL);
    const uint64_t tag_b = on1.digest_u64(0x2222222222222222ULL);
    REQUIRE(tag_a != 0ULL);
    REQUIRE(tag_b != 0ULL);
    REQUIRE(tag_a != tag_b);
    REQUIRE(fold_startup_agreement(base_digest, tag_a) != base_digest);
    REQUIRE(fold_startup_agreement(base_digest, tag_a) != fold_startup_agreement(base_digest, tag_b));

    ::setenv("DS41_DSPARK_VOCAB_DYN_OOV", "4096", 1);
    Config on2 = Config::from_env();
    REQUIRE(on2.dyn_oov_glob == 4096);
    REQUIRE(on2.dyn_per_rank(4) == 1024);
    REQUIRE(on2.digest_u64(0x1111111111111111ULL) != tag_a);

    ::setenv("DS41_DSPARK_VOCAB_DYN_OOV", "512", 1);
    Config on3 = Config::from_env();
    REQUIRE(on3.dyn_per_rank(4) == 128);
}

void test_static_lut_builders() {
    // 1. Prefix fallback
    std::vector<int32_t> pref;
    REQUIRE(build_static_lut_prefix_fallback(kDefaultStaticGlobal, kVocabFull, pref));
    REQUIRE(static_cast<int>(pref.size()) == kDefaultStaticGlobal);
    for (int i = 0; i < kDefaultStaticGlobal; ++i) {
        REQUIRE(pref[static_cast<size_t>(i)] == i);
    }
    const uint64_t d_pref1 = static_lut_digest_u64(pref);
    const uint64_t d_pref2 = static_lut_digest_u64(pref);
    REQUIRE(d_pref1 == d_pref2);
    REQUIRE(!build_static_lut_prefix_fallback(0, kVocabFull, pref));
    REQUIRE(!build_static_lut_prefix_fallback(kVocabFull + 1, kVocabFull, pref));

    // 2. Synthetic tokenizer.json bytes (added_tokens + 256 byte base + ASCII BPE priority + non-ASCII fill)
    std::string js;
    js.reserve(65536u);
    js += "{\"version\":\"1.0\",\"added_tokens\":[";
    js += "{\"id\":0,\"content\":\"<bos>\",\"special\":true},";
    js += "{\"id\":1,\"content\":\"<eos>\",\"special\":true},";
    js += "{\"id\":128000,\"content\":\"<think>\",\"special\":true},";
    js += "{\"id\":128001,\"content\":\"</think>\",\"special\":true},";
    js += "{\"id\":128002,\"content\":\"<|placeholder_0|>\",\"special\":true},";
    js += "{\"id\":128003,\"content\":\"<|UNUSED_TOKEN_7|>\",\"special\":true},";
    js += "{\"id\":128004,\"content\":\"<|dsml_invoke|>\",\"special\":true}";
    js += "],\"normalizer\":null,\"model\":{\"type\":\"BPE\",\"vocab\":{";
    bool first = true;
    auto add_entry = [&](const std::string& tok, int id) {
        if (!first) js += ",";
        first = false;
        js += "\"" + tok + "\":" + std::to_string(id);
    };
    // Low-ID non-ASCII tokens (IDs 260..279) — must lose priority to printable ASCII tokens >= 300!
    for (int i = 0; i < 20; ++i) {
        // CJK character \u4E2D + suffix
        add_entry("\\u4E2D_" + std::to_string(i), 260 + i);
    }
    // Non-printable byte-level BPE token (raw byte 0 = \u0100) at id 280
    add_entry("\\u0100bad", 280);
    // Printable ASCII byte-level BPE tokens at IDs 300..399 (using \u0120=space, \u010A=newline, \u0109=tab)
    for (int i = 0; i < 100; ++i) {
        std::string prefix = (i % 3 == 0) ? "\\u0120" : ((i % 3 == 1) ? "\\u010A" : "\\u0109");
        add_entry(prefix + "tok" + std::to_string(i), 300 + i);
    }
    // Higher-ID non-ASCII tokens at IDs 450..499
    for (int i = 0; i < 50; ++i) {
        add_entry("\\u00E9_" + std::to_string(i), 450 + i);
    }
    js += "},\"merges\":[]}}";

    // Target count = 320:
    //   5 non-placeholder added_tokens (0, 1, 128000, 128001, 128004)
    // + 256 base byte tokens (3..258)
    // = 261 tokens -> 59 slots left -> MUST be filled by ASCII BPE IDs 300..358 (NOT 260..280)!
    std::vector<int32_t> lut_ascii_prio;
    REQUIRE(build_static_lut_from_tokenizer_json_bytes(
        js.data(), js.size(), 320, kVocabFull, lut_ascii_prio));
    REQUIRE(lut_ascii_prio.size() == 320u);
    for (size_t i = 1u; i < lut_ascii_prio.size(); ++i) {
        REQUIRE(lut_ascii_prio[i - 1u] < lut_ascii_prio[i]);
    }
    std::unordered_set<int32_t> s320(lut_ascii_prio.begin(), lut_ascii_prio.end());
    // Non-placeholder added_tokens kept
    REQUIRE(s320.count(0) == 1u);
    REQUIRE(s320.count(1) == 1u);
    REQUIRE(s320.count(128000) == 1u);
    REQUIRE(s320.count(128001) == 1u);
    REQUIRE(s320.count(128004) == 1u);
    // Placeholder / unused added_tokens excluded
    REQUIRE(s320.count(128002) == 0u);
    REQUIRE(s320.count(128003) == 0u);
    // All 256 byte-level base tokens 3..258 kept
    for (int id = 3; id <= 258; ++id) REQUIRE(s320.count(id) == 1u);
    // ASCII BPE IDs 300..358 selected ahead of non-ASCII IDs 260..280!
    for (int id = 300; id <= 358; ++id) REQUIRE(s320.count(id) == 1u);
    REQUIRE(s320.count(359) == 0u);
    for (int id = 260; id <= 280; ++id) REQUIRE(s320.count(id) == 0u);

    // Stage 4 fill test: target_count = 370 (261 + 100 ASCII = 361 -> 9 slots filled by lowest non-ASCII 260..268)
    std::vector<int32_t> lut_fill;
    REQUIRE(build_static_lut_from_tokenizer_json_bytes(
        js.data(), js.size(), 370, kVocabFull, lut_fill));
    REQUIRE(lut_fill.size() == 370u);
    std::unordered_set<int32_t> s370(lut_fill.begin(), lut_fill.end());
    for (int id = 300; id <= 399; ++id) REQUIRE(s370.count(id) == 1u);
    for (int id = 260; id <= 268; ++id) REQUIRE(s370.count(id) == 1u);
    REQUIRE(s370.count(269) == 0u);
    REQUIRE(s370.count(450) == 0u);

    // File-based tokenizer.json + .bin LUT roundtrip & validation
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path();
    const fs::path tok_file = tmp_dir / "ds41_test_vp_tokenizer.json";
    const fs::path bin_ok   = tmp_dir / "ds41_test_vp_lut_ok.bin";
    const fs::path bin_bad1 = tmp_dir / "ds41_test_vp_lut_dup.bin";
    const fs::path bin_bad2 = tmp_dir / "ds41_test_vp_lut_oob.bin";
    const fs::path bin_bad3 = tmp_dir / "ds41_test_vp_lut_unaligned.bin";

    {
        std::ofstream f(tok_file, std::ios::binary);
        f.write(js.data(), static_cast<std::streamsize>(js.size()));
    }
    std::vector<int32_t> lut_from_file;
    REQUIRE(build_static_lut_from_tokenizer_json(tok_file.string(), 320, kVocabFull, lut_from_file));
    REQUIRE(lut_from_file == lut_ascii_prio);

    // Shuffled valid 4096-entry raw LE uint32_t[] binary
    std::vector<uint32_t> bin_ids(kMinStaticGlobal);
    for (int i = 0; i < kMinStaticGlobal; ++i) {
        bin_ids[static_cast<size_t>(i)] = static_cast<uint32_t>(i * 3 + 7);
    }
    std::mt19937 rng(42u);
    std::shuffle(bin_ids.begin(), bin_ids.end(), rng);
    auto write_bin = [](const fs::path& p, const std::vector<uint32_t>& ids) {
        std::ofstream f(p, std::ios::binary);
        for (uint32_t v : ids) {
            uint8_t b[4] = {
                static_cast<uint8_t>(v & 0xFFu),
                static_cast<uint8_t>((v >> 8) & 0xFFu),
                static_cast<uint8_t>((v >> 16) & 0xFFu),
                static_cast<uint8_t>((v >> 24) & 0xFFu),
            };
            f.write(reinterpret_cast<const char*>(b), 4);
        }
    };
    write_bin(bin_ok, bin_ids);

    std::vector<int32_t> loaded_bin;
    REQUIRE(load_static_lut_bin(bin_ok.string(), kVocabFull, loaded_bin));
    REQUIRE(static_cast<int>(loaded_bin.size()) == kMinStaticGlobal);
    for (int i = 0; i < kMinStaticGlobal; ++i) {
        REQUIRE(loaded_bin[static_cast<size_t>(i)] == i * 3 + 7);
    }

    // Duplicate ID rejected
    auto dup_ids = bin_ids;
    dup_ids[123] = dup_ids[456];
    write_bin(bin_bad1, dup_ids);
    REQUIRE(!load_static_lut_bin(bin_bad1.string(), kVocabFull, loaded_bin));

    // Out-of-range ID rejected
    auto oob_ids = bin_ids;
    oob_ids[77] = static_cast<uint32_t>(kVocabFull);
    write_bin(bin_bad2, oob_ids);
    REQUIRE(!load_static_lut_bin(bin_bad2.string(), kVocabFull, loaded_bin));

    // Non-multiple-of-64 count rejected
    auto unaligned_ids = bin_ids;
    unaligned_ids.push_back(99999u);
    write_bin(bin_bad3, unaligned_ids);
    REQUIRE(!load_static_lut_bin(bin_bad3.string(), kVocabFull, loaded_bin));

    // Non-existent path rejected
    REQUIRE(!load_static_lut_bin((tmp_dir / "ds41_nonexistent_vp_lut.bin").string(), kVocabFull, loaded_bin));

    std::error_code ec;
    fs::remove(tok_file, ec);
    fs::remove(bin_ok, ec);
    fs::remove(bin_bad1, ec);
    fs::remove(bin_bad2, ec);
    fs::remove(bin_bad3, ec);
}

void verify_cyclic_plan_world(int W, const std::vector<int32_t>& sorted_lut, int dyn_cap) {
    std::vector<CyclicShardPlan> plans(static_cast<size_t>(W));
    for (int r = 0; r < W; ++r) {
        const ds41::tp::Range rg = ds41::tp::vocab_range(r, W);
        const int v_shard = static_cast<int>(ds41::tp::vocab_range(0, W).size());
        REQUIRE(build_cyclic_shard_plan(
            sorted_lut, r, W, kVocabFull, v_shard,
            static_cast<int>(rg.begin()), static_cast<int>(rg.size()),
            dyn_cap, plans[static_cast<size_t>(r)]));
    }

    const int expected_v_static = round_up_16((static_cast<int>(sorted_lut.size()) + W - 1) / W);
    std::vector<int32_t> union_gids;
    union_gids.reserve(sorted_lut.size());

    for (int r = 0; r < W; ++r) {
        const auto& p = plans[static_cast<size_t>(r)];
        REQUIRE(p.v_static_loc == expected_v_static);
        REQUIRE(p.v_loc == expected_v_static + dyn_cap);
        REQUIRE(shape_valid(p.v_loc, kHidden));
        REQUIRE(static_cast<int>(p.local_to_global.size()) == p.v_loc);
        REQUIRE(static_cast<int>(p.global_to_prune.size()) == kVocabFull);

        // Static slots populated, padding + dyn slots are -1
        for (int i = 0; i < p.n_local_static; ++i) {
            const int32_t gid = p.local_to_global[static_cast<size_t>(i)];
            REQUIRE(gid >= 0 && gid < kVocabFull);
            REQUIRE(p.global_to_prune[static_cast<size_t>(gid)] == i);
            union_gids.push_back(gid);
        }
        for (int i = p.n_local_static; i < p.v_loc; ++i) {
            REQUIRE(p.local_to_global[static_cast<size_t>(i)] == -1);
        }

        // Verify simulated boot AllGather across all owners reconstructs EXACT local_to_global!
        std::vector<int32_t> reconstructed(static_cast<size_t>(p.v_loc), -1);
        size_t max_owner_len = 0u;
        for (int ow = 0; ow < W; ++ow) {
            REQUIRE(p.src_by_owner[static_cast<size_t>(ow)].size() ==
                    p.dst_by_owner[static_cast<size_t>(ow)].size());
            // Every rank MUST see identical src_by_owner[ow] so all ranks run identical chunk rounds!
            REQUIRE(p.src_by_owner[static_cast<size_t>(ow)] ==
                    plans[0].src_by_owner[static_cast<size_t>(ow)]);
            max_owner_len = std::max(max_owner_len, p.src_by_owner[static_cast<size_t>(ow)].size());
        }
        for (size_t off = 0u; off < max_owner_len; off += static_cast<size_t>(kBootChunkCap)) {
            const size_t chunk = std::min<size_t>(static_cast<size_t>(kBootChunkCap), max_owner_len - off);
            for (int ow = 0; ow < W; ++ow) {
                const ds41::tp::Range ow_rg = ds41::tp::vocab_range(ow, W);
                const auto& ow_src = p.src_by_owner[static_cast<size_t>(ow)];
                const auto& ow_dst = p.dst_by_owner[static_cast<size_t>(ow)];
                const size_t ow_n = (off < ow_src.size()) ? std::min<size_t>(chunk, ow_src.size() - off) : 0u;
                for (size_t j = 0u; j < ow_n; ++j) {
                    const int32_t src_row = ow_src[off + j];
                    const int32_t dst_row = ow_dst[off + j];
                    REQUIRE(src_row >= 0 && src_row < static_cast<int32_t>(ow_rg.size()));
                    if (dst_row >= 0) {
                        REQUIRE(dst_row < p.n_local_static);
                        REQUIRE(reconstructed[static_cast<size_t>(dst_row)] == -1);
                        reconstructed[static_cast<size_t>(dst_row)] =
                            static_cast<int32_t>(ow_rg.begin()) + src_row;
                    }
                }
            }
        }
        REQUIRE(reconstructed == p.local_to_global);
    }

    // Disjoint union across all ranks == exact sorted_lut
    REQUIRE(union_gids.size() == sorted_lut.size());
    std::sort(union_gids.begin(), union_gids.end());
    REQUIRE(union_gids == sorted_lut);

    // Every rank marks remote static tokens as kRemoteStaticSentinel and non-LUT as -1
    std::vector<uint8_t> in_lut(static_cast<size_t>(kVocabFull), 0u);
    for (int32_t g : sorted_lut) in_lut[static_cast<size_t>(g)] = 1u;
    for (int r = 0; r < W; ++r) {
        const auto& p = plans[static_cast<size_t>(r)];
        int local_cnt = 0;
        int remote_cnt = 0;
        int oov_cnt = 0;
        for (int g = 0; g < kVocabFull; ++g) {
            const int32_t m = p.global_to_prune[static_cast<size_t>(g)];
            if (!in_lut[static_cast<size_t>(g)]) {
                REQUIRE(m == -1);
                ++oov_cnt;
            } else if (m == kRemoteStaticSentinel) {
                ++remote_cnt;
            } else {
                REQUIRE(m >= 0 && m < p.n_local_static);
                REQUIRE(p.local_to_global[static_cast<size_t>(m)] == g);
                ++local_cnt;
            }
        }
        REQUIRE(local_cnt == p.n_local_static);
        REQUIRE(local_cnt + remote_cnt == static_cast<int>(sorted_lut.size()));
        REQUIRE(oov_cnt == kVocabFull - static_cast<int>(sorted_lut.size()));
    }
}

void test_cyclic_shard_plan_tp4_and_tp3() {
    // Non-contiguous realistic 49,152-token LUT spanning all 4 shards (including added tokens >= 128000)
    std::vector<int32_t> lut;
    lut.reserve(kDefaultStaticGlobal);
    for (int i = 0; i < 40000; ++i) lut.push_back(i);
    for (int i = 0; i < 9000; ++i) lut.push_back(40000 + i * 9); // spans up to 120,991
    for (int i = 0; i < 152; ++i) lut.push_back(128000 + i);
    REQUIRE(static_cast<int>(lut.size()) == kDefaultStaticGlobal);

    // TP4: 12,288 static + 512 dyn = 12,800 per rank
    verify_cyclic_plan_world(4, lut, 512);

    // TP3: 16,384 static + 688 dyn = 17,072 per rank (uneven TP3 shard boundaries!)
    verify_cyclic_plan_world(3, lut, 688);

    // TP1: 49,152 static + 2,048 dyn = 51,200
    verify_cyclic_plan_world(1, lut, 2048);

    // Non-multiple-of-16 local static count (4100 / 4 = 1025 -> rounded up to 1040, 15 pad rows = -1)
    std::vector<int32_t> lut_odd(4100);
    for (int i = 0; i < 4100; ++i) lut_odd[static_cast<size_t>(i)] = i * 31;
    verify_cyclic_plan_world(4, lut_odd, 128);
}

void test_dyn_oov_ring_determinism_and_10x1m_flood() {
    // Build TP4 rank 2 plan (shard [64640, 96960), static = 0..49151 -> entire rank 2 shard is OOV!)
    std::vector<int32_t> lut;
    REQUIRE(build_static_lut_prefix_fallback(kDefaultStaticGlobal, kVocabFull, lut));
    const ds41::tp::Range rg2 = ds41::tp::vocab_range(2, 4);
    CyclicShardPlan plan2{};
    REQUIRE(build_cyclic_shard_plan(
        lut, 2, 4, kVocabFull, static_cast<int>(ds41::tp::vocab_range(0, 4).size()),
        static_cast<int>(rg2.begin()), static_cast<int>(rg2.size()), 512, plan2));

    DynOovRing ring_a, ring_b;
    REQUIRE(ring_a.init(plan2));
    REQUIRE(ring_b.init(plan2));
    const size_t cap_before = ring_a.pending().capacity();
    REQUIRE(cap_before >= 512u);

    // 1. Static tokens (both local and remote) MUST be skipped
    REQUIRE(!ring_a.stage_one(0));     // remote static (rank 0 cyclic slot)
    REQUIRE(!ring_a.stage_one(2));     // local static (rank 2 cyclic slot)
    REQUIRE(!ring_a.stage_one(49150)); // local static
    REQUIRE(ring_a.pending_count() == 0u);
    REQUIRE(ring_a.dyn_used() == 0);

    // 2. Remote-shard OOV tokens MUST be skipped (zero RDMA)
    REQUIRE(!ring_a.stage_one(50000)); // rank 1 OOV
    REQUIRE(!ring_a.stage_one(96960)); // rank 3 OOV
    REQUIRE(!ring_a.stage_one(-1));
    REQUIRE(!ring_a.stage_one(kVocabFull));
    REQUIRE(ring_a.pending_count() == 0u);

    // 3. Fill all 512 local-shard OOV slots
    const int32_t base_r2 = static_cast<int32_t>(rg2.begin()); // 64640
    for (int s = 0; s < 512; ++s) {
        const int32_t gid = base_r2 + s;
        REQUIRE(ring_a.stage_one(gid));
        REQUIRE(!ring_a.stage_one(gid)); // duplicate skipped
        REQUIRE(ring_a.global_to_prune()[static_cast<size_t>(gid)] == plan2.v_static_loc + s);
        REQUIRE(ring_a.slot_to_global()[static_cast<size_t>(s)] == gid);
    }
    REQUIRE(ring_a.dyn_used() == 512);
    REQUIRE(ring_a.pending_count() == 512u);
    REQUIRE(ring_a.total_evicted() == 0u);

    // 4. FIFO eviction + in-place pending coalescing (pending_count MUST stay 512, NOT 513!)
    const int32_t evict_new = base_r2 + 512;
    REQUIRE(ring_a.stage_one(evict_new));
    REQUIRE(ring_a.total_evicted() == 1u);
    REQUIRE(ring_a.global_to_prune()[static_cast<size_t>(base_r2 + 0)] == -1);
    REQUIRE(ring_a.global_to_prune()[static_cast<size_t>(evict_new)] == plan2.v_static_loc + 0);
    REQUIRE(ring_a.slot_to_global()[0] == evict_new);
    REQUIRE(ring_a.pending_count() == 512u);
    REQUIRE(ring_a.pending()[0].dst_row == plan2.v_static_loc + 0);
    REQUIRE(ring_a.pending()[0].src_row == 512);
    REQUIRE(ring_a.pending()[0].gid == evict_new);

    // Partial drain + full drain verification
    std::vector<int32_t> out_dst(512), out_src(512), out_gid(512);
    REQUIRE(ring_a.take_pending(out_dst.data(), out_src.data(), out_gid.data(), 100) == 100);
    REQUIRE(ring_a.pending_count() == 412u);
    REQUIRE(ring_a.take_pending(out_dst.data(), out_src.data(), out_gid.data(), 512) == 412);
    REQUIRE(ring_a.pending_count() == 0u);

    // Re-init both rings for identical 10x1M flood/evict stress & determinism test
    REQUIRE(ring_a.init(plan2));
    REQUIRE(ring_b.init(plan2));
    const size_t init_cap_a = ring_a.pending().capacity();
    const size_t init_cap_b = ring_b.pending().capacity();

    constexpr int kRounds = 10;
    constexpr int kPerRound = 1000000;
    std::vector<int32_t> chunk(4096);
    uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
    auto next_tok = [&]() noexcept -> int32_t {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        const uint64_t r = rng_state * 2685821657736338717ULL;
        return static_cast<int32_t>(r % static_cast<uint64_t>(kVocabFull));
    };

    for (int round = 0; round < kRounds; ++round) {
        int remaining = kPerRound;
        while (remaining > 0) {
            const int n = std::min<int>(remaining, static_cast<int>(chunk.size()));
            for (int i = 0; i < n; ++i) chunk[static_cast<size_t>(i)] = next_tok();
            (void)ring_a.stage_tokens(chunk.data(), n);
            (void)ring_b.stage_tokens(chunk.data(), n);
            REQUIRE(ring_a.pending_count() <= static_cast<size_t>(ring_a.dyn_cap()));
            REQUIRE(ring_a.pending().capacity() == init_cap_a); // ZERO heap reallocs!
            REQUIRE(ring_b.pending().capacity() == init_cap_b);
            remaining -= n;
        }

        // Drain pending and verify exact bijection between slot_to_global and global_to_prune
        const int taken_a = ring_a.take_pending(out_dst.data(), out_src.data(), out_gid.data(), 512);
        const int taken_b = ring_b.take_pending(out_dst.data(), out_src.data(), out_gid.data(), 512);
        REQUIRE(taken_a == taken_b);
        REQUIRE(taken_a <= 512);
        REQUIRE(ring_a.pending_count() == 0u);
        REQUIRE(ring_b.pending_count() == 0u);
    }

    // Strict determinism across identical 10,000,000-token streams
    REQUIRE(ring_a.total_injected() == ring_b.total_injected());
    REQUIRE(ring_a.total_evicted() == ring_b.total_evicted());
    REQUIRE(ring_a.total_injected() > 1000000u);
    REQUIRE(ring_a.total_evicted() + 512u == ring_a.total_injected());
    REQUIRE(ring_a.slot_to_global() == ring_b.slot_to_global());
    REQUIRE(ring_a.global_to_prune() == ring_b.global_to_prune());

    // Exact bijection check over entire vocabulary
    int dyn_entries_in_g2p = 0;
    for (int g = 0; g < kVocabFull; ++g) {
        const int32_t m = ring_a.global_to_prune()[static_cast<size_t>(g)];
        if (m >= plan2.v_static_loc && m < plan2.v_loc) {
            const int slot = m - plan2.v_static_loc;
            REQUIRE(ring_a.slot_to_global()[static_cast<size_t>(slot)] == g);
            ++dyn_entries_in_g2p;
        }
    }
    REQUIRE(dyn_entries_in_g2p == 512);
}

void test_bf16sc_layout_and_quant_dequant() {
    // 1. Exact byte math for TP4 canonical pruned shape [12800, 5120] + Markov [12800, 256]
    REQUIRE(shape_valid(12800, 5120));
    REQUIRE(!shape_valid(0, 5120));
    REQUIRE(!shape_valid(12808, 5120)); // not multiple of 16
    REQUIRE(!shape_valid(12800, 512));  // K not multiple of 1024

    REQUIRE(weight_bytes(12800, 5120) == 32768000u);     // 31.25 MiB
    REQUIRE(scale_bf16_bytes(12800, 5120) == 4096000u);  //  3.91 MiB
    REQUIRE(mk_i8_bytes(12800, 256) == 3276800u);        //  3.125 MiB

    // 2. Bijective coverage of tiled_w4_byte_offset & tiled_s_bf16_u16_offset
    constexpr int N = 32;
    constexpr int K = 1024;
    std::vector<int> w_hits(weight_bytes(N, K), 0);
    std::vector<int> s_hits(scale_bf16_bytes(N, K) / sizeof(uint16_t), 0);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const size_t wo = tiled_w4_byte_offset(n, k, K);
            const size_t so = tiled_s_bf16_u16_offset(n, k, K);
            REQUIRE(wo < w_hits.size());
            REQUIRE(so < s_hits.size());
            ++w_hits[wo];
            ++s_hits[so];
        }
    }
    for (int h : w_hits) REQUIRE(h == 2);
    for (int h : s_hits) REQUIRE(h == 32);

    // 3. Exact E2M1 grid roundtrip (including zero row, +-0.5 subnormals, tiny scale, and clamp > 63.5)
    static constexpr float kGrid[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    std::vector<float> src(static_cast<size_t>(N) * K, 0.0f);
    // Row 0: all zeros
    // Rows 1..15: exact E2M1 grid at BF16-representable scale 0.03125f (2^-5)
    for (int n = 1; n < 16; ++n) {
        const float sc = (n == 15) ? (1.0f / 65536.0f) : (1.0f / 32.0f); // includes tiny 2^-16 scale
        for (int k = 0; k < K; ++k) {
            src[static_cast<size_t>(n) * K + k] = kGrid[(n * 7 + k) & 15] * sc;
        }
    }
    // Rows 16..30: Gaussian LM-head-like distribution (sigma = 0.05)
    std::mt19937 rng(12345u);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    for (int n = 16; n < 31; ++n) {
        for (int k = 0; k < K; ++k) {
            src[static_cast<size_t>(n) * K + k] = dist(rng);
        }
    }
    // Row 31: huge outlier magnitudes (> 6 * 63.5 = 381) to verify scale clamping <= 63.5 without Inf/NaN
    for (int k = 0; k < K; ++k) {
        src[static_cast<size_t>(31) * K + k] = (k % 2 == 0) ? 500.0f : -500.0f;
    }

    std::vector<uint8_t> w4;
    std::vector<uint16_t> s16;
    REQUIRE(pack_bf16sc_host(src.data(), N, K, w4, s16));
    REQUIRE(w4.size() == weight_bytes(N, K));
    REQUIRE(s16.size() == scale_bf16_bytes(N, K) / sizeof(uint16_t));

    // Verify all stored BF16 scales are finite and <= kBf16MaxBestScale * kBf16ScaleBias
    for (uint16_t h : s16) {
        const float v = bf16_u16_to_f32(h);
        REQUIRE(std::isfinite(v));
        REQUIRE(v >= 0.0f);
        REQUIRE(v * kBf16InvScaleBias <= kBf16MaxBestScale * 1.01f);
    }

    std::vector<float> rec;
    dequant_bf16sc_host(w4.data(), s16.data(), N, K, rec);
    REQUIRE(rec.size() == src.size());

    // Row 0: exact zero
    for (int k = 0; k < K; ++k) REQUIRE(rec[static_cast<size_t>(k)] == 0.0f);
    // Rows 1..15: exact E2M1 grid recovered to < 1e-6 (including subnormal +-0.5 and 2^-16 tiny scale!)
    for (int n = 1; n < 16; ++n) {
        for (int k = 0; k < K; ++k) {
            const float diff = std::fabs(rec[static_cast<size_t>(n) * K + k] -
                                         src[static_cast<size_t>(n) * K + k]);
            REQUIRE(diff < 1e-6f);
        }
    }
    // Rows 16..30: Gaussian weights achieve high cosine similarity (> 0.990)
    double dot = 0.0, n_src = 0.0, n_rec = 0.0;
    for (int n = 16; n < 31; ++n) {
        for (int k = 0; k < K; ++k) {
            const double a = src[static_cast<size_t>(n) * K + k];
            const double b = rec[static_cast<size_t>(n) * K + k];
            REQUIRE(std::isfinite(b));
            dot += a * b;
            n_src += a * a;
            n_rec += b * b;
        }
    }
    const double cos_sim = dot / std::sqrt(n_src * n_rec);
    REQUIRE(cos_sim > 0.990);

    // Row 31: clamped cleanly to +-6 * 63.5 = +-381.0f, strictly finite
    for (int k = 0; k < K; ++k) {
        const float v = rec[static_cast<size_t>(31) * K + k];
        REQUIRE(std::isfinite(v));
        const float expected = (k % 2 == 0) ? 381.0f : -381.0f;
        REQUIRE(std::fabs(v - expected) <= 4.0f);
    }

    // 4. Non-finite rejection (NaN, +Inf, -Inf)
    std::vector<float> bad_nan = src;
    bad_nan[7 * K + 311] = std::numeric_limits<float>::quiet_NaN();
    REQUIRE(!pack_bf16sc_host(bad_nan.data(), N, K, w4, s16));
    REQUIRE(w4.empty() && s16.empty());

    std::vector<float> bad_pinf = src;
    bad_pinf[3 * K + 19] = std::numeric_limits<float>::infinity();
    REQUIRE(!pack_bf16sc_host(bad_pinf.data(), N, K, w4, s16));
    REQUIRE(w4.empty() && s16.empty());

    std::vector<float> bad_ninf = src;
    bad_ninf[31 * K + K - 1] = -std::numeric_limits<float>::infinity();
    REQUIRE(!pack_bf16sc_host(bad_ninf.data(), N, K, w4, s16));
    REQUIRE(w4.empty() && s16.empty());
}

void test_graph_key_isolation() {
    ds41::runtime::DsparkFullGraphKey k0{}, k1{};
    k0.B = k1.B = 1;
    k0.K = k1.K = 5;
    k0.blk = k1.blk = 5;
    k0.use_vocab_prune = 0u;
    k1.use_vocab_prune = 1u;

    REQUIRE(!(k0 == k1));
    ds41::runtime::DsparkFullGraphKeyHash hasher{};
    REQUIRE(hasher(k0) != hasher(k1));

    // Flipping back restores exact equality & hash
    k1.use_vocab_prune = 0u;
    REQUIRE(k0 == k1);
    REQUIRE(hasher(k0) == hasher(k1));
}

} // namespace

int main() {
    test_config_strict_opt_in_and_digest();
    test_static_lut_builders();
    test_cyclic_shard_plan_tp4_and_tp3();
    test_dyn_oov_ring_determinism_and_10x1m_flood();
    test_bf16sc_layout_and_quant_dequant();
    test_graph_key_isolation();
    std::puts("PASS: test_dspark_vocab_prune_host");
    return 0;
}
