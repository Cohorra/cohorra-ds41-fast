// SPDX-License-Identifier: Apache-2.0
#pragma once

// ============================================================================
// include/ds41_dspark_vocab_prune.hpp — Draft-Only Cyclic-Sharded Lossless
//   Vocab Pruning Policy, Deterministic Static LUT Builders, Zero-RDMA
//   DynOOV FIFO Ring Buffer, BF16-Scale MXFP4 Layout & Host Reference Math
//
// Modified by Cohorra (2026): cyclic-sharded TP1-TP4 draft vocab pruning,
// deterministic tokenizer LUT builder, and zero-RDMA dynamic OOV ring buffer
// (see THIRD_PARTY_LICENSES/Apache-2.0-Aldrise.txt and CREDITS.md).
//
// Strictly draft-only (target LM head weights and verification are untouched;
// speculative verification guarantees TVD = 0.0 / BINV = 1):
//   - Opt-in via `DS41_DSPARK_VOCAB_PRUNE=1` (strict literal "1", default 0).
//   - When disabled:
//       * `Config::digest_u64(...) == 0ULL` (zero change to startup agreement)
//       * 0 B heap allocation, 0 B GPU VRAM, 0 runtime overhead
//   - Optional tuning envs (active only when `DS41_DSPARK_VOCAB_PRUNE=1`):
//       * `DS41_DSPARK_VOCAB_LUT=<path>` — optional raw LE uint32_t[] static
//         LUT binary; when unset, built deterministically on all ranks from
//         `tokenizer.json` (fallback: prefix `0..49151`).
//       * `DS41_DSPARK_VOCAB_DYN_OOV=<N>` — global dynamic OOV ring budget
//         clamped to [512, 8192] (default 2048 -> 512 slots/rank on TP4).
//
// Attribution:
//   - Per-block-32 BF16-scaled MXFP4 draft head concept and scaled-bias
//     widening (`2^122` BF16 bias + `16.0f` post-scale, 32-step MSE search)
//     adapted from `Aldrise/aldrise-dsv41-spark-quant` (Apache-2.0):
//       Copyright 2026 Aldridge Research in Intelligent Systems Engineering (ALDRISE)
//   - Tiled E2M1 register-widening layout (`[N/8][K/128][512 B]`) and split-K
//     BF16 Tensor-Core GEMV structure adapted from MiaAI-Lab's MIT-licensed
//     `gemv_fp4.cu` (`Copyright (c) 2026 Andy Shu`).
//
// Zero CUDA dependencies so host unit tests and Clang ASan/UBSan verify
// directly.
// ============================================================================

#include "ds41_fp4_e2m1.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace ds41::dspark_vocab_prune {

inline constexpr int      kDefaultStaticGlobal  = 49152;
inline constexpr int      kDefaultDynGlobal     = 2048;
inline constexpr int      kMinStaticGlobal      = 4096;
inline constexpr int      kMaxStaticGlobal      = 65536;
inline constexpr int      kMinDynGlobal         = 512;
inline constexpr int      kMaxDynGlobal         = 8192;
inline constexpr int      kVocabFull            = 129280;
inline constexpr int      kHidden               = 5120;
inline constexpr int      kMarkovDim            = 256;
inline constexpr int      kBootChunkCap         = 256;
inline constexpr int      kSymmetricKLocal      = 12;
inline constexpr uint64_t kStartupMagic         = 0x4453565030303031ULL; // "DSVP0001"
inline constexpr float    kBf16ScaleBias        = 5.3169119831396635e36f; // 2^122
inline constexpr float    kBf16InvScaleBias     = 1.0f / kBf16ScaleBias;  // 2^-122
inline constexpr float    kBf16PostScale        = 16.0f;                  // 2^4
inline constexpr float    kBf16MaxBestScale     = 63.5f;
inline constexpr int      kAsciiBpeQuota        = 47104;
inline constexpr int      kBpeIdLimit           = 128000;
inline constexpr int32_t  kRemoteStaticSentinel = 2147483647;             // INT32_MAX
inline constexpr size_t   kMaxTokJsonBytes      = 64u * 1024u * 1024u;

inline constexpr int round_up_16(int v) noexcept {
    return (v <= 0) ? 0 : ((v + 15) & ~15);
}

// ============================================================================
// 1. Strict Opt-In Config & Startup Agreement Folding
// ============================================================================

struct Config {
    bool        enabled      = false; // DS41_DSPARK_VOCAB_PRUNE (literal "1" only; default 0)
    std::string lut_path{};           // optional DS41_DSPARK_VOCAB_LUT
    int         dyn_oov_glob = kDefaultDynGlobal; // DS41_DSPARK_VOCAB_DYN_OOV clamped [512, 8192]

    static bool parse_strict_opt_in_val(const char* v) noexcept {
        return (v != nullptr) && (v[0] == '1') && (v[1] == '\0');
    }

    static int parse_dyn_oov_val(const char* v) noexcept {
        if (!v || !*v) return kDefaultDynGlobal;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || (end != nullptr && *end != '\0')) return kDefaultDynGlobal;
        if (parsed < kMinDynGlobal) return kMinDynGlobal;
        if (parsed > kMaxDynGlobal) return kMaxDynGlobal;
        return static_cast<int>(parsed);
    }

    static bool env_enabled() noexcept {
        return parse_strict_opt_in_val(std::getenv("DS41_DSPARK_VOCAB_PRUNE"));
    }

    static Config from_env() {
        Config cfg{};
        cfg.enabled = env_enabled();
        if (const char* lp = std::getenv("DS41_DSPARK_VOCAB_LUT"); lp && *lp) {
            cfg.lut_path = lp;
        }
        cfg.dyn_oov_glob = parse_dyn_oov_val(std::getenv("DS41_DSPARK_VOCAB_DYN_OOV"));
        return cfg;
    }

    int dyn_per_rank(int world_size) const noexcept {
        const int w = (world_size > 0) ? world_size : 1;
        const int per = round_up_16(dyn_oov_glob / w);
        return (per < 128) ? 128 : per;
    }

    // MUST return 0ULL when disabled so default startup agreement is bit-identical.
    uint64_t digest_u64(uint64_t lut_digest) const noexcept {
        if (!enabled) return 0ULL;
        uint64_t h = 14695981039346656037ULL;
        auto mix_u64 = [&](uint64_t v) noexcept {
            for (int i = 0; i < 8; ++i) {
                h ^= (v >> (8 * i)) & 0xFFULL;
                h *= 1099511628211ULL;
            }
        };
        mix_u64(kStartupMagic);
        mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(dyn_oov_glob)));
        mix_u64(lut_digest);
        return (h == 0ULL) ? kStartupMagic : h;
    }
};

// Exact no-op when tag == 0ULL.
inline uint64_t fold_startup_agreement(uint64_t binary_digest_u64, uint64_t tag) noexcept {
    if (tag == 0ULL) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (const char ch : {'D', 'S', 'V', 'P'}) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(ch));
        h *= 1099511628211ULL;
    }
    for (int i = 0; i < 8; ++i) {
        h ^= (tag >> (8 * i)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// 2. Deterministic Static LUT Builders & Digest
// ============================================================================

inline uint64_t static_lut_digest_u64(const std::vector<int32_t>& sorted_lut) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix_byte = [&](uint8_t b) noexcept {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    };
    const uint64_t n = static_cast<uint64_t>(sorted_lut.size());
    for (int i = 0; i < 8; ++i) mix_byte(static_cast<uint8_t>((n >> (8 * i)) & 0xFFULL));
    for (int32_t id : sorted_lut) {
        const uint32_t u = static_cast<uint32_t>(id);
        mix_byte(static_cast<uint8_t>(u & 0xFFu));
        mix_byte(static_cast<uint8_t>((u >> 8) & 0xFFu));
        mix_byte(static_cast<uint8_t>((u >> 16) & 0xFFu));
        mix_byte(static_cast<uint8_t>((u >> 24) & 0xFFu));
    }
    return h;
}

inline bool build_static_lut_prefix_fallback(
    int target_count,
    int vocab_size,
    std::vector<int32_t>& out
) {
    out.clear();
    if (target_count <= 0 || vocab_size <= 0 || target_count > vocab_size) return false;
    out.resize(static_cast<size_t>(target_count));
    for (int i = 0; i < target_count; ++i) {
        out[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }
    return true;
}

// Loads a raw little-endian uint32_t[] static LUT binary, validates count/range/uniqueness,
// and sorts ascending. Requires count in [kMinStaticGlobal, kMaxStaticGlobal] and % 64 == 0.
inline bool load_static_lut_bin(
    const std::string& path,
    int vocab_size,
    std::vector<int32_t>& out
) {
    out.clear();
    if (path.empty() || vocab_size <= 0) return false;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    const size_t count = static_cast<size_t>(sz / 4);
    if (count < static_cast<size_t>(kMinStaticGlobal) ||
        count > static_cast<size_t>(kMaxStaticGlobal) ||
        (count % 64u) != 0u ||
        count > static_cast<size_t>(vocab_size)) {
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) return false;

    out.resize(count);
    for (size_t i = 0u; i < count; ++i) {
        const size_t o = i * 4u;
        const uint32_t v = static_cast<uint32_t>(raw[o]) |
                           (static_cast<uint32_t>(raw[o + 1u]) << 8) |
                           (static_cast<uint32_t>(raw[o + 2u]) << 16) |
                           (static_cast<uint32_t>(raw[o + 3u]) << 24);
        if (v >= static_cast<uint32_t>(vocab_size)) {
            out.clear();
            return false;
        }
        out[i] = static_cast<int32_t>(v);
    }
    std::sort(out.begin(), out.end());
    if (std::adjacent_find(out.begin(), out.end()) != out.end()) {
        out.clear();
        return false;
    }
    return true;
}

namespace detail {

inline bool contains_ascii_icase(const std::string& haystack, const char* needle) noexcept {
    if (!needle || !*needle) return false;
    const size_t nlen = std::strlen(needle);
    if (haystack.size() < nlen) return false;
    for (size_t i = 0u; i + nlen <= haystack.size(); ++i) {
        bool match = true;
        for (size_t j = 0u; j < nlen; ++j) {
            const unsigned char a = static_cast<unsigned char>(haystack[i + j]);
            const unsigned char b = static_cast<unsigned char>(needle[j]);
            if (std::tolower(a) != std::tolower(b)) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

// Byte-level BPE reverse map (unicode codepoint -> raw byte in [0..255], or -1).
inline int bpe_codepoint_to_byte(uint32_t cp) noexcept {
    if ((cp >= 33u && cp <= 126u) ||
        (cp >= 161u && cp <= 172u) ||
        (cp >= 174u && cp <= 255u)) {
        return static_cast<int>(cp);
    }
    if (cp >= 256u && cp <= 288u) return static_cast<int>(cp - 256u);        // 0..32
    if (cp >= 289u && cp <= 322u) return static_cast<int>(cp - 289u + 127u); // 127..160
    if (cp == 323u) return 173;
    // Allow literal whitespace ASCII control/space in minimal synthetic tokenizers.
    if (cp == 9u || cp == 10u || cp == 13u || cp == 32u) return static_cast<int>(cp);
    return -1;
}

inline bool is_printable_ascii_byte(int b) noexcept {
    return b == 9 || b == 10 || b == 13 || (b >= 32 && b <= 126);
}

// Decodes a UTF-8 byte-level BPE token string and checks that every decoded raw byte
// belongs to printable ASCII + whitespace {9, 10, 13, 32..126}.
inline bool is_bpe_printable_ascii_token(const std::string& tok) noexcept {
    if (tok.empty()) return false;
    const size_t n = tok.size();
    size_t i = 0u;
    while (i < n) {
        const unsigned char c0 = static_cast<unsigned char>(tok[i]);
        uint32_t cp = 0u;
        if (c0 < 0x80u) {
            cp = c0;
            i += 1u;
        } else if ((c0 & 0xE0u) == 0xC0u) {
            if (i + 1u >= n) return false;
            const unsigned char c1 = static_cast<unsigned char>(tok[i + 1u]);
            if ((c1 & 0xC0u) != 0x80u) return false;
            cp = (static_cast<uint32_t>(c0 & 0x1Fu) << 6) | static_cast<uint32_t>(c1 & 0x3Fu);
            if (cp < 0x80u) return false;
            i += 2u;
        } else if ((c0 & 0xF0u) == 0xE0u) {
            if (i + 2u >= n) return false;
            const unsigned char c1 = static_cast<unsigned char>(tok[i + 1u]);
            const unsigned char c2 = static_cast<unsigned char>(tok[i + 2u]);
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            cp = (static_cast<uint32_t>(c0 & 0x0Fu) << 12) |
                 (static_cast<uint32_t>(c1 & 0x3Fu) << 6) |
                 static_cast<uint32_t>(c2 & 0x3Fu);
            if (cp < 0x800u) return false;
            i += 3u;
        } else if ((c0 & 0xF8u) == 0xF0u) {
            if (i + 3u >= n) return false;
            const unsigned char c1 = static_cast<unsigned char>(tok[i + 1u]);
            const unsigned char c2 = static_cast<unsigned char>(tok[i + 2u]);
            const unsigned char c3 = static_cast<unsigned char>(tok[i + 3u]);
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
            cp = (static_cast<uint32_t>(c0 & 0x07u) << 18) |
                 (static_cast<uint32_t>(c1 & 0x3Fu) << 12) |
                 (static_cast<uint32_t>(c2 & 0x3Fu) << 6) |
                 static_cast<uint32_t>(c3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            i += 4u;
        } else {
            return false;
        }
        const int b = bpe_codepoint_to_byte(cp);
        if (b < 0 || !is_printable_ascii_byte(b)) return false;
    }
    return true;
}

inline void json_skip_ws(const char* d, size_t n, size_t& cur) noexcept {
    while (cur < n) {
        const unsigned char c = static_cast<unsigned char>(d[cur]);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ++cur;
        } else {
            break;
        }
    }
}

inline bool json_read_hex4(const char* d, size_t n, size_t& cur, uint32_t& out) noexcept {
    if (cur + 4u > n) return false;
    uint32_t v = 0u;
    for (int i = 0; i < 4; ++i) {
        const unsigned char c = static_cast<unsigned char>(d[cur + static_cast<size_t>(i)]);
        uint32_t nib = 0u;
        if (c >= '0' && c <= '9') nib = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') nib = 10u + static_cast<uint32_t>(c - 'a');
        else if (c >= 'A' && c <= 'F') nib = 10u + static_cast<uint32_t>(c - 'A');
        else return false;
        v = (v << 4) | nib;
    }
    cur += 4u;
    out = v;
    return true;
}

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline bool json_read_string(const char* d, size_t n, size_t& cur, std::string& out) {
    out.clear();
    if (cur >= n || d[cur] != '"') return false;
    ++cur;
    while (cur < n) {
        const char c = d[cur++];
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (cur >= n) return false;
        const char esc = d[cur++];
        switch (esc) {
            case '"': case '\\': case '/': out.push_back(esc); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0u;
                if (!json_read_hex4(d, n, cur, cp)) return false;
                if (cp >= 0xD800u && cp <= 0xDBFFu &&
                    cur + 2u <= n && d[cur] == '\\' && d[cur + 1u] == 'u') {
                    size_t save = cur;
                    cur += 2u;
                    uint32_t lo = 0u;
                    if (json_read_hex4(d, n, cur, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else {
                        cur = save;
                    }
                }
                append_utf8(out, cp);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

inline bool json_skip_string(const char* d, size_t n, size_t& cur) noexcept {
    if (cur >= n || d[cur] != '"') return false;
    ++cur;
    while (cur < n) {
        const char c = d[cur++];
        if (c == '"') return true;
        if (c == '\\') {
            if (cur >= n) return false;
            ++cur;
        }
    }
    return false;
}

inline bool json_read_i32(const char* d, size_t n, size_t& cur, int32_t& out) noexcept {
    if (cur >= n) return false;
    bool neg = false;
    if (d[cur] == '-') {
        neg = true;
        ++cur;
    }
    if (cur >= n || d[cur] < '0' || d[cur] > '9') return false;
    int64_t val = 0;
    while (cur < n && d[cur] >= '0' && d[cur] <= '9') {
        val = val * 10 + static_cast<int64_t>(d[cur] - '0');
        if (val > 2000000000LL) return false;
        ++cur;
    }
    out = static_cast<int32_t>(neg ? -val : val);
    return true;
}

// Iterative JSON value skipper (bounded, zero recursion stack risk on deep files).
inline bool json_skip_value(const char* d, size_t n, size_t& cur) noexcept {
    json_skip_ws(d, n, cur);
    if (cur >= n) return false;
    const char c0 = d[cur];
    if (c0 == '"') return json_skip_string(d, n, cur);
    if (c0 != '{' && c0 != '[') {
        while (cur < n) {
            const char c = d[cur];
            if (c == ',' || c == '}' || c == ']' ||
                c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                break;
            }
            ++cur;
        }
        return true;
    }
    int depth = 0;
    while (cur < n) {
        const char c = d[cur];
        if (c == '"') {
            if (!json_skip_string(d, n, cur)) return false;
            continue;
        }
        if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            --depth;
            if (depth == 0) {
                ++cur;
                return true;
            }
            if (depth < 0) return false;
        }
        ++cur;
    }
    return false;
}

inline bool json_parse_vocab_object(
    const char* d,
    size_t n,
    size_t& cur,
    int vocab_size,
    std::vector<uint8_t>& in_vocab,
    std::vector<uint8_t>& is_ascii
) {
    json_skip_ws(d, n, cur);
    if (cur >= n || d[cur] != '{') return false;
    ++cur;
    std::string key;
    key.reserve(64u);
    while (cur < n) {
        json_skip_ws(d, n, cur);
        if (cur >= n) return false;
        if (d[cur] == '}') {
            ++cur;
            return true;
        }
        if (d[cur] == ',') {
            ++cur;
            continue;
        }
        if (!json_read_string(d, n, cur, key)) return false;
        json_skip_ws(d, n, cur);
        if (cur >= n || d[cur] != ':') return false;
        ++cur;
        json_skip_ws(d, n, cur);
        int32_t id = -1;
        if (!json_read_i32(d, n, cur, id)) return false;
        if (id >= 0 && id < vocab_size) {
            in_vocab[static_cast<size_t>(id)] = 1u;
            if (is_bpe_printable_ascii_token(key)) {
                is_ascii[static_cast<size_t>(id)] = 1u;
            }
        }
    }
    return false;
}

inline bool json_parse_added_tokens_array(
    const char* d,
    size_t n,
    size_t& cur,
    int vocab_size,
    std::vector<int32_t>& non_placeholder_ids
) {
    json_skip_ws(d, n, cur);
    if (cur >= n || d[cur] != '[') return false;
    ++cur;
    std::string key;
    std::string content;
    while (cur < n) {
        json_skip_ws(d, n, cur);
        if (cur >= n) return false;
        if (d[cur] == ']') {
            ++cur;
            return true;
        }
        if (d[cur] == ',') {
            ++cur;
            continue;
        }
        if (d[cur] != '{') return false;
        ++cur;
        int32_t id = -1;
        bool has_id = false;
        bool has_content = false;
        content.clear();
        while (cur < n) {
            json_skip_ws(d, n, cur);
            if (cur >= n) return false;
            if (d[cur] == '}') {
                ++cur;
                break;
            }
            if (d[cur] == ',') {
                ++cur;
                continue;
            }
            if (!json_read_string(d, n, cur, key)) return false;
            json_skip_ws(d, n, cur);
            if (cur >= n || d[cur] != ':') return false;
            ++cur;
            json_skip_ws(d, n, cur);
            if (key == "id") {
                if (!json_read_i32(d, n, cur, id)) return false;
                has_id = true;
            } else if (key == "content") {
                if (!json_read_string(d, n, cur, content)) return false;
                has_content = true;
            } else {
                if (!json_skip_value(d, n, cur)) return false;
            }
        }
        if (has_id && id >= 0 && id < vocab_size) {
            const bool is_placeholder =
                has_content &&
                (contains_ascii_icase(content, "place") ||
                 contains_ascii_icase(content, "unused"));
            if (!is_placeholder) {
                non_placeholder_ids.push_back(id);
            }
        }
    }
    return false;
}

} // namespace detail

// Deterministic 4-stage static LUT builder from HuggingFace `tokenizer.json` bytes:
//   1. All non-placeholder `added_tokens` (skips content containing "place" or "unused").
//   2. All 256 byte-level base tokens (id in 3..258).
//   3. First 47,104 printable-ASCII BPE tokens (byte-level BPE decoded bytes in {9,10,13,32..126})
//      in ascending BPE ID order (0..127999).
//   4. Fill remaining slots up to `target_count` with lowest-ID non-ASCII tokens (id < 128000,
//      then any remaining id < vocab_size if needed).
//   5. Deduplicate + sort ascending; verify exact count == target_count.
inline bool build_static_lut_from_tokenizer_json_bytes(
    const char* data,
    size_t len,
    int target_count,
    int vocab_size,
    std::vector<int32_t>& out
) {
    out.clear();
    if (!data || len == 0u || len > kMaxTokJsonBytes ||
        vocab_size <= 0 || target_count <= 0 || target_count > vocab_size) {
        return false;
    }

    size_t cur = 0u;
    detail::json_skip_ws(data, len, cur);
    if (cur >= len || data[cur] != '{') return false;
    ++cur;

    std::vector<int32_t> added_ids;
    std::vector<uint8_t> in_vocab(static_cast<size_t>(vocab_size), 0u);
    std::vector<uint8_t> is_ascii(static_cast<size_t>(vocab_size), 0u);
    bool parsed_vocab = false;

    std::string key;
    std::string subkey;
    while (cur < len) {
        detail::json_skip_ws(data, len, cur);
        if (cur >= len) return false;
        if (data[cur] == '}') {
            ++cur;
            break;
        }
        if (data[cur] == ',') {
            ++cur;
            continue;
        }
        if (!detail::json_read_string(data, len, cur, key)) return false;
        detail::json_skip_ws(data, len, cur);
        if (cur >= len || data[cur] != ':') return false;
        ++cur;
        detail::json_skip_ws(data, len, cur);

        if (key == "added_tokens") {
            if (!detail::json_parse_added_tokens_array(data, len, cur, vocab_size, added_ids)) {
                return false;
            }
        } else if (key == "vocab") {
            if (!detail::json_parse_vocab_object(data, len, cur, vocab_size, in_vocab, is_ascii)) {
                return false;
            }
            parsed_vocab = true;
        } else if (key == "model") {
            if (cur >= len || data[cur] != '{') return false;
            ++cur;
            while (cur < len) {
                detail::json_skip_ws(data, len, cur);
                if (cur >= len) return false;
                if (data[cur] == '}') {
                    ++cur;
                    break;
                }
                if (data[cur] == ',') {
                    ++cur;
                    continue;
                }
                if (!detail::json_read_string(data, len, cur, subkey)) return false;
                detail::json_skip_ws(data, len, cur);
                if (cur >= len || data[cur] != ':') return false;
                ++cur;
                detail::json_skip_ws(data, len, cur);
                if (subkey == "vocab") {
                    if (!detail::json_parse_vocab_object(data, len, cur, vocab_size, in_vocab, is_ascii)) {
                        return false;
                    }
                    parsed_vocab = true;
                } else {
                    if (!detail::json_skip_value(data, len, cur)) return false;
                }
            }
        } else {
            if (!detail::json_skip_value(data, len, cur)) return false;
        }
    }

    if (!parsed_vocab) return false;

    std::vector<uint8_t> selected(static_cast<size_t>(vocab_size), 0u);
    out.reserve(static_cast<size_t>(target_count));

    auto try_add = [&](int32_t id) -> bool {
        if (static_cast<int>(out.size()) >= target_count) return false;
        if (id < 0 || id >= vocab_size) return false;
        uint8_t& flag = selected[static_cast<size_t>(id)];
        if (flag) return false;
        flag = 1u;
        out.push_back(id);
        return true;
    };

    // 1. All non-placeholder added_tokens (deterministic ascending ID order).
    std::sort(added_ids.begin(), added_ids.end());
    for (int32_t id : added_ids) {
        (void)try_add(id);
    }

    // 2. All 256 byte-level base tokens (id in 3..258).
    for (int32_t id = 3; id <= 258 && id < vocab_size; ++id) {
        (void)try_add(id);
    }

    // 3. First kAsciiBpeQuota (47,104) printable-ASCII BPE tokens in ascending BPE ID (0..127999).
    const int bpe_lim = std::min(kBpeIdLimit, vocab_size);
    int ascii_added = 0;
    for (int32_t id = 0; id < bpe_lim && static_cast<int>(out.size()) < target_count; ++id) {
        if (ascii_added >= kAsciiBpeQuota) break;
        if (is_ascii[static_cast<size_t>(id)]) {
            if (try_add(id)) {
                ++ascii_added;
            }
        }
    }

    // 4. Fill remaining slots up to target_count with lowest-ID non-ASCII tokens (< 128000),
    //    then any remaining vocab IDs if a smaller synthetic vocab needs fill.
    for (int32_t id = 0; id < bpe_lim && static_cast<int>(out.size()) < target_count; ++id) {
        if (in_vocab[static_cast<size_t>(id)] && !is_ascii[static_cast<size_t>(id)]) {
            (void)try_add(id);
        }
    }
    for (int32_t id = 0; id < bpe_lim && static_cast<int>(out.size()) < target_count; ++id) {
        (void)try_add(id);
    }
    for (int32_t id = bpe_lim; id < vocab_size && static_cast<int>(out.size()) < target_count; ++id) {
        (void)try_add(id);
    }

    // 5. Deduplicate + sort ascending; verify exact count.
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (static_cast<int>(out.size()) != target_count) {
        out.clear();
        return false;
    }
    return true;
}

inline bool build_static_lut_from_tokenizer_json(
    const std::string& path,
    int target_count,
    int vocab_size,
    std::vector<int32_t>& out
) {
    out.clear();
    if (path.empty()) return false;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff sz = f.tellg();
    if (sz <= 0 || static_cast<size_t>(sz) > kMaxTokJsonBytes) return false;
    std::string raw(static_cast<size_t>(sz), '\0');
    f.seekg(0, std::ios::beg);
    if (!f.read(raw.data(), sz)) return false;
    return build_static_lut_from_tokenizer_json_bytes(
        raw.data(), raw.size(), target_count, vocab_size, out);
}

// ============================================================================
// 3. Cyclic Shard Plan (TP1..TP4, exact TP3 + TP4 shard geometry)
// ============================================================================

struct CyclicShardPlan {
    int rank             = 0;
    int world_size       = 1;
    int vocab_size       = 0;
    int vocab_shard      = 0;
    int vocab_offset     = 0;
    int valid_rows_shard = 0;
    int n_local_static   = 0;
    int v_static_loc     = 0; // round_up_16(max_local_static across ranks)
    int dyn_cap          = 0;
    int v_loc            = 0; // v_static_loc + dyn_cap

    std::vector<int32_t> local_to_global; // [v_loc], -1 for padding & empty dyn slots
    std::vector<int32_t> global_to_prune; // [vocab_size]: >=0 local static, INT32_MAX remote static, -1 OOV
    std::array<std::vector<int32_t>, ds41::tp::kMaxWorld> src_by_owner; // local row in owner's head.weight
    std::array<std::vector<int32_t>, ds41::tp::kMaxWorld> dst_by_owner; // local pruned dst idx on THIS rank, or -1
};

inline bool build_cyclic_shard_plan(
    const std::vector<int32_t>& sorted_lut,
    int rank,
    int world_size,
    int vocab_size,
    int vocab_shard,
    int vocab_offset,
    int valid_rows_shard,
    int dyn_cap_per_rank,
    CyclicShardPlan& out
) {
    out = CyclicShardPlan{};
    if (sorted_lut.empty() ||
        world_size < 1 || world_size > ds41::tp::kMaxWorld ||
        rank < 0 || rank >= world_size ||
        vocab_size <= 0 || vocab_shard <= 0 ||
        vocab_offset < 0 || valid_rows_shard <= 0 ||
        vocab_offset + valid_rows_shard > vocab_size ||
        dyn_cap_per_rank <= 0 || (dyn_cap_per_rank % 16) != 0) {
        return false;
    }

    // Validate strictly ascending sorted_lut inside [0, vocab_size).
    for (size_t i = 0u; i < sorted_lut.size(); ++i) {
        if (sorted_lut[i] < 0 || sorted_lut[i] >= vocab_size) return false;
        if (i > 0u && sorted_lut[i] <= sorted_lut[i - 1u]) return false;
    }

    // Determine owner ranges for all ranks:
    //   - Canonical kVocabFull packs use ds41::tp::vocab_range (handles uneven TP3 + uniform TP4).
    //   - Smaller synthetic test vocabs use uniform [r * vocab_shard, min(vocab_size, (r+1)*vocab_shard)).
    std::array<int, ds41::tp::kMaxWorld> owner_beg{};
    std::array<int, ds41::tp::kMaxWorld> owner_end{};
    const ds41::tp::Range canonical_self = ds41::tp::vocab_range(rank, world_size);
    const bool use_canonical_tp =
        (vocab_size == kVocabFull) &&
        (vocab_offset == static_cast<int>(canonical_self.begin())) &&
        (valid_rows_shard == static_cast<int>(canonical_self.size()));

    if (use_canonical_tp) {
        for (int r = 0; r < world_size; ++r) {
            const ds41::tp::Range rg = ds41::tp::vocab_range(r, world_size);
            owner_beg[static_cast<size_t>(r)] = static_cast<int>(rg.begin());
            owner_end[static_cast<size_t>(r)] = static_cast<int>(rg.end());
        }
    } else {
        if (vocab_offset != rank * vocab_shard) return false;
        for (int r = 0; r < world_size; ++r) {
            const int beg = r * vocab_shard;
            const int end = std::min(vocab_size, beg + vocab_shard);
            if (beg > vocab_size) return false;
            owner_beg[static_cast<size_t>(r)] = beg;
            owner_end[static_cast<size_t>(r)] = end;
        }
        if (owner_end[static_cast<size_t>(rank)] - owner_beg[static_cast<size_t>(rank)] != valid_rows_shard) {
            return false;
        }
        if (owner_end[static_cast<size_t>(world_size - 1)] < vocab_size) return false;
    }

    auto find_owner = [&](int32_t gid, int& out_owner, int32_t& out_local_row) -> bool {
        for (int r = 0; r < world_size; ++r) {
            const int beg = owner_beg[static_cast<size_t>(r)];
            const int end = owner_end[static_cast<size_t>(r)];
            if (gid >= beg && gid < end) {
                out_owner = r;
                out_local_row = gid - beg;
                return true;
            }
        }
        return false;
    };

    const int n_static_total   = static_cast<int>(sorted_lut.size());
    const int max_local_static = (n_static_total + world_size - 1) / world_size;
    const int v_static_loc     = round_up_16(max_local_static);
    const int v_loc            = v_static_loc + dyn_cap_per_rank;

    out.rank             = rank;
    out.world_size       = world_size;
    out.vocab_size       = vocab_size;
    out.vocab_shard      = vocab_shard;
    out.vocab_offset     = vocab_offset;
    out.valid_rows_shard = valid_rows_shard;
    out.v_static_loc     = v_static_loc;
    out.dyn_cap          = dyn_cap_per_rank;
    out.v_loc            = v_loc;
    out.local_to_global.assign(static_cast<size_t>(v_loc), -1);
    out.global_to_prune.assign(static_cast<size_t>(vocab_size), -1);

    int local_cnt = 0;
    for (int i = 0; i < n_static_total; ++i) {
        const int32_t gid       = sorted_lut[static_cast<size_t>(i)];
        const int     dest_rank = i % world_size;
        const int32_t dest_idx  = static_cast<int32_t>(i / world_size);

        int owner = -1;
        int32_t owner_row = -1;
        if (!find_owner(gid, owner, owner_row)) {
            out = CyclicShardPlan{};
            return false;
        }
        out.src_by_owner[static_cast<size_t>(owner)].push_back(owner_row);

        if (dest_rank == rank) {
            out.local_to_global[static_cast<size_t>(dest_idx)] = gid;
            out.global_to_prune[static_cast<size_t>(gid)]      = dest_idx;
            out.dst_by_owner[static_cast<size_t>(owner)].push_back(dest_idx);
            ++local_cnt;
        } else {
            out.global_to_prune[static_cast<size_t>(gid)] = kRemoteStaticSentinel;
            out.dst_by_owner[static_cast<size_t>(owner)].push_back(-1);
        }
    }
    out.n_local_static = local_cnt;
    return true;
}

// ============================================================================
// 4. Zero-RDMA Local-Shard DynOOV FIFO Ring Buffer (In-Place Coalescing)
// ============================================================================

struct PendingDynInject {
    int32_t dst_row = -1;
    int32_t src_row = -1;
    int32_t gid     = -1;
};

class DynOovRing {
public:
    void clear() noexcept {
        vocab_size_       = 0;
        vocab_offset_     = 0;
        valid_rows_shard_ = 0;
        v_static_loc_     = 0;
        dyn_cap_          = 0;
        write_cursor_     = 0;
        dyn_used_         = 0;
        total_injected_   = 0u;
        total_evicted_    = 0u;
        global_to_prune_.clear();
        slot_to_global_.clear();
        pending_.clear();
        pending_slot_pos_.clear();
    }

    bool init(const CyclicShardPlan& plan) {
        clear();
        if (plan.vocab_size <= 0 || plan.dyn_cap <= 0 || plan.v_static_loc <= 0 ||
            static_cast<int>(plan.global_to_prune.size()) != plan.vocab_size) {
            return false;
        }
        vocab_size_       = plan.vocab_size;
        vocab_offset_     = plan.vocab_offset;
        valid_rows_shard_ = plan.valid_rows_shard;
        v_static_loc_     = plan.v_static_loc;
        dyn_cap_          = plan.dyn_cap;
        global_to_prune_  = plan.global_to_prune;
        slot_to_global_.assign(static_cast<size_t>(dyn_cap_), -1);
        pending_slot_pos_.assign(static_cast<size_t>(dyn_cap_), -1);
        pending_.reserve(static_cast<size_t>(dyn_cap_));
        return true;
    }

    bool initialized() const noexcept { return dyn_cap_ > 0; }
    int  dyn_cap() const noexcept { return dyn_cap_; }
    int  dyn_used() const noexcept { return dyn_used_; }
    int  v_static_loc() const noexcept { return v_static_loc_; }
    size_t pending_count() const noexcept { return pending_.size(); }
    uint64_t total_injected() const noexcept { return total_injected_; }
    uint64_t total_evicted() const noexcept { return total_evicted_; }

    const std::vector<int32_t>& global_to_prune() const noexcept { return global_to_prune_; }
    const std::vector<int32_t>& slot_to_global() const noexcept { return slot_to_global_; }
    const std::vector<PendingDynInject>& pending() const noexcept { return pending_; }

    // Stages token IDs deterministically with ZERO heap allocations after init().
    // Skips static tokens (local or remote) and tokens belonging to remote shards.
    // Returns number of new dynamic injections performed.
    int stage_tokens(const int32_t* tok_ids, int count) noexcept {
        if (!tok_ids || count <= 0 || dyn_cap_ <= 0) return 0;
        int injected = 0;
        for (int i = 0; i < count; ++i) {
            if (stage_one(tok_ids[i])) ++injected;
        }
        return injected;
    }

    bool stage_one(int32_t gid) noexcept {
        if (dyn_cap_ <= 0 || gid < 0 || gid >= vocab_size_) return false;
        // Skip static (local >= 0 or remote INT32_MAX) and already-present dynamic tokens.
        if (global_to_prune_[static_cast<size_t>(gid)] != -1) return false;
        // Skip OOV tokens owned by remote ranks (zero RDMA: each rank handles its own shard).
        if (gid < vocab_offset_ || gid >= vocab_offset_ + valid_rows_shard_) return false;

        const int s = write_cursor_;
        write_cursor_ = (s + 1 == dyn_cap_) ? 0 : (s + 1);

        const int32_t old_gid = slot_to_global_[static_cast<size_t>(s)];
        if (old_gid >= 0) {
            global_to_prune_[static_cast<size_t>(old_gid)] = -1;
            ++total_evicted_;
        } else {
            ++dyn_used_;
        }

        const int32_t dst_row = static_cast<int32_t>(v_static_loc_ + s);
        const int32_t src_row = static_cast<int32_t>(gid - vocab_offset_);
        slot_to_global_[static_cast<size_t>(s)]   = gid;
        global_to_prune_[static_cast<size_t>(gid)] = dst_row;
        ++total_injected_;

        // In-place coalescing guarantees pending_.size() <= dyn_cap_ ALWAYS.
        const int32_t pos = pending_slot_pos_[static_cast<size_t>(s)];
        if (pos >= 0) {
            pending_[static_cast<size_t>(pos)] = PendingDynInject{dst_row, src_row, gid};
        } else {
            pending_slot_pos_[static_cast<size_t>(s)] = static_cast<int32_t>(pending_.size());
            pending_.push_back(PendingDynInject{dst_row, src_row, gid});
        }
        return true;
    }

    // Drains up to `cap` pending injections into caller-provided buffers (typically pinned host).
    int take_pending(int32_t* out_dst, int32_t* out_src, int32_t* out_gid, int cap) noexcept {
        if (pending_.empty() || cap <= 0 || !out_dst || !out_src || !out_gid) return 0;
        const size_t total = pending_.size();
        const size_t take  = std::min<size_t>(total, static_cast<size_t>(cap));
        for (size_t i = 0u; i < take; ++i) {
            const PendingDynInject& p = pending_[i];
            out_dst[i] = p.dst_row;
            out_src[i] = p.src_row;
            out_gid[i] = p.gid;
            const int slot = p.dst_row - v_static_loc_;
            if (slot >= 0 && slot < dyn_cap_) {
                pending_slot_pos_[static_cast<size_t>(slot)] = -1;
            }
        }
        if (take == total) {
            pending_.clear();
        } else {
            pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(take));
            for (size_t i = 0u; i < pending_.size(); ++i) {
                const int slot = pending_[i].dst_row - v_static_loc_;
                if (slot >= 0 && slot < dyn_cap_) {
                    pending_slot_pos_[static_cast<size_t>(slot)] = static_cast<int32_t>(i);
                }
            }
        }
        return static_cast<int>(take);
    }

private:
    int                           vocab_size_       = 0;
    int                           vocab_offset_     = 0;
    int                           valid_rows_shard_ = 0;
    int                           v_static_loc_     = 0;
    int                           dyn_cap_          = 0;
    int                           write_cursor_     = 0;
    int                           dyn_used_         = 0;
    uint64_t                      total_injected_   = 0u;
    uint64_t                      total_evicted_    = 0u;
    std::vector<int32_t>          global_to_prune_;
    std::vector<int32_t>          slot_to_global_;
    std::vector<PendingDynInject> pending_;
    std::vector<int32_t>          pending_slot_pos_;
};

// ============================================================================
// 5. BF16-Scale MXFP4 Tiled Layout, Exact Byte Math, DeviceView & Host Ref
// ============================================================================

inline constexpr bool shape_valid(int n, int k) noexcept {
    return n > 0 && (n % 16) == 0 && k > 0 && (k % 1024) == 0;
}

inline constexpr size_t weight_bytes(int n, int k) noexcept {
    return shape_valid(n, k) ? (static_cast<size_t>(n) * static_cast<size_t>(k >> 1)) : 0u;
}

inline constexpr size_t scale_bf16_bytes(int n, int k) noexcept {
    return shape_valid(n, k) ? (static_cast<size_t>(n) * static_cast<size_t>(k >> 5) * sizeof(uint16_t)) : 0u;
}

inline constexpr size_t mk_i8_bytes(int n, int d_mk) noexcept {
    return (n > 0 && d_mk > 0 && (d_mk % 8) == 0)
               ? (static_cast<size_t>(n) * static_cast<size_t>(d_mk))
               : 0u;
}

inline constexpr size_t tiled_w4_byte_offset(int n, int k, int K) noexcept {
    const size_t J    = static_cast<size_t>(K >> 7);
    const size_t tile = static_cast<size_t>(n >> 3) * J + static_cast<size_t>(k >> 7);
    const int    g    = n & 7;
    const int    kk   = k & 127;
    const int    h    = kk >> 6;
    const int    t    = (kk & 63) >> 4;
    const int    b    = (kk & 15) >> 1;
    return tile * 512u + static_cast<size_t>(g) * 64u +
           static_cast<size_t>(t) * 16u + static_cast<size_t>(h) * 8u + static_cast<size_t>(b);
}

inline constexpr size_t tiled_s_bf16_u16_offset(int n, int k, int K) noexcept {
    const size_t J    = static_cast<size_t>(K >> 7);
    const size_t tile = static_cast<size_t>(n >> 3) * J + static_cast<size_t>(k >> 7);
    const int    g    = n & 7;
    const int    sub  = (k & 127) >> 5;
    return tile * 32u + static_cast<size_t>(g) * 4u + static_cast<size_t>(sub);
}

struct DeviceView {
    const uint8_t*  w4         = nullptr; // [N/8][K/128][512 B] tiled E2M1
    const uint16_t* s_bf16     = nullptr; // [N/8][K/128][32 u16] tiled BF16(best_s * 2^122)
    const int8_t*   mk_i8_w    = nullptr; // [N, D_mk] symmetric INT8 Markov head
    const float*    mk_i8_sc   = nullptr; // [N] per-row Markov INT8 scales
    const int32_t*  to_global  = nullptr; // [N] local pruned row -> global token ID (-1 = empty)
    int             v_static   = 0;
    int             v_loc      = 0;       // N = v_static + dyn_cap
    int             dyn_cap    = 0;
    int             hidden     = 0;       // K
    int             d_mk       = 0;

    bool valid() const noexcept {
        return w4 != nullptr && s_bf16 != nullptr && to_global != nullptr &&
               shape_valid(v_loc, hidden) && v_static > 0 && v_static <= v_loc;
    }
};

// Host IEEE-754 float -> BF16 round-to-nearest-even (matches CUDA __float2bfloat16_rn).
inline uint16_t f32_to_bf16_rn_u16(float x) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

inline float bf16_u16_to_f32(uint16_t h) noexcept {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Host reference 32-step MSE BF16-scale MXFP4 packer (bit-exact with GPU warp quantizer).
// Rejects non-finite inputs and returns false.
inline bool pack_bf16sc_host(
    const float* w_f32,
    int N,
    int K,
    std::vector<uint8_t>& out_w4,
    std::vector<uint16_t>& out_s_bf16
) {
    out_w4.clear();
    out_s_bf16.clear();
    if (!w_f32 || !shape_valid(N, K)) return false;

    out_w4.assign(weight_bytes(N, K), 0u);
    out_s_bf16.assign(scale_bf16_bytes(N, K) / sizeof(uint16_t), 0u);

    const int k_blks = K >> 5;
    for (int n = 0; n < N; ++n) {
        const float* row = w_f32 + static_cast<size_t>(n) * K;
        for (int kb = 0; kb < k_blks; ++kb) {
            const float* blk = row + kb * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                if (!std::isfinite(blk[i])) {
                    out_w4.clear();
                    out_s_bf16.clear();
                    return false;
                }
                const float a = std::fabs(blk[i]);
                if (a > amax) amax = a;
            }

            uint16_t best_s16 = 0u;
            float best_inv = 0.0f;
            if (amax > 0.0f) {
                float s_max = amax * (1.0f / 6.0f);
                if (s_max > kBf16MaxBestScale) s_max = kBf16MaxBestScale;
                float best_err = std::numeric_limits<float>::max();
                for (int step = 0; step < 32; ++step) {
                    const float frac = 1.0f - (0.5f / 31.0f) * static_cast<float>(step);
                    float cand_s = s_max * frac;
                    if (cand_s > kBf16MaxBestScale) cand_s = kBf16MaxBestScale;
                    const uint16_t cand_s16 = f32_to_bf16_rn_u16(cand_s * kBf16ScaleBias);
                    const float s_eff = bf16_u16_to_f32(cand_s16) * kBf16InvScaleBias;
                    if (!(s_eff > 0.0f)) continue;
                    const float inv_s = 1.0f / s_eff;
                    float err = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const float q = ds41::quant_fp4_e2m1_scalar(blk[i] * inv_s) * s_eff;
                        const float d = blk[i] - q;
                        err += d * d;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_s16 = cand_s16;
                        best_inv = inv_s;
                    }
                }
            }

            const int k0 = kb * 32;
            out_s_bf16[tiled_s_bf16_u16_offset(n, k0, K)] = best_s16;
            for (int i = 0; i < 16; ++i) {
                const uint8_t lo = (best_inv > 0.0f)
                                       ? ds41::encode_fp4_e2m1_nibble(blk[2 * i + 0] * best_inv)
                                       : 0u;
                const uint8_t hi = (best_inv > 0.0f)
                                       ? ds41::encode_fp4_e2m1_nibble(blk[2 * i + 1] * best_inv)
                                       : 0u;
                out_w4[tiled_w4_byte_offset(n, k0 + 2 * i, K)] =
                    static_cast<uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4));
            }
        }
    }
    return true;
}

// Host reference dequantizer replicating the exact hardware BF16 widen + post-scale path:
//   bf16_widen(nib) * bf16(best_s * 2^122) * kBf16PostScale (16.0f).
inline void dequant_bf16sc_host(
    const uint8_t* w4,
    const uint16_t* s_bf16,
    int N,
    int K,
    std::vector<float>& out_f32
) {
    out_f32.assign(static_cast<size_t>(N) * K, 0.0f);
    if (!w4 || !s_bf16 || !shape_valid(N, K)) return;

    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const uint8_t byte = w4[tiled_w4_byte_offset(n, k, K)];
            const uint8_t nib  = (k & 1) ? static_cast<uint8_t>((byte >> 4) & 0xFu)
                                         : static_cast<uint8_t>(byte & 0xFu);
            const uint16_t s16 = s_bf16[tiled_s_bf16_u16_offset(n, k, K)];
            // Hardware widening exact emulation:
            //   b = ((nib & 8) << 12) | ((nib & 7) << 6)  == e2m1(nib) * 2^-126
            //   w_bf16 = bf16_rn(f32(b) * f32(s16))       == e2m1(nib) * s_eff * 2^-4
            //   out    = f32(w_bf16) * kBf16PostScale     == e2m1(nib) * s_eff
            const uint16_t b16 = static_cast<uint16_t>(
                ((static_cast<uint32_t>(nib) & 8u) << 12) |
                ((static_cast<uint32_t>(nib) & 7u) << 6));
            const float prod = bf16_u16_to_f32(b16) * bf16_u16_to_f32(s16);
            const uint16_t prod_bf16 = f32_to_bf16_rn_u16(prod);
            out_f32[static_cast<size_t>(n) * K + k] =
                bf16_u16_to_f32(prod_bf16) * kBf16PostScale;
        }
    }
}

} // namespace ds41::dspark_vocab_prune
