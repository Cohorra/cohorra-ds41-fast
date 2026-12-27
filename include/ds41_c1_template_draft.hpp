#pragma once
// ============================================================================
// include/ds41_c1_template_draft.hpp — Strictly B == 1 Structural Template &
//   Linear Numeric-Delta Suffix Drafter (0-ULP / TVD=0 / BINV=1 Safe)
//
// Opt-in via DS41_C1_TEMPLATE_DRAFT=1 (strict "1", default 0).
// When disabled:
//   - digest_u64() == 0ULL (ZERO change to cluster startup agreement digest)
//   - 0 B heap allocation, 0 B GPU VRAM, 0 CPU overhead on C1..C64!
//
// When enabled, strictly gated to B == 1 via `c1_wide15_step` (NEVER runs on
// B >= 2 / C4 / C8 / exact BlockVerify):
//   - Solves verbatim PromptLookup misses on incrementing JSON/CSV/numbered
//     records ("id": 1 -> "id": 2 -> "id": 3, "row_01" -> "row_02", 101->102).
//   - Uses ONLY per-request committed history (+ current slot's neural draft
//     for post-DSpark tail extension) -> 100% BINV=1 isolated, 0 B GPU VRAM.
//   - Two ~0.01-0.02 ms allocation-free CPU matchers over recent <=4096 tokens:
//       (a) Stride P in [4..64] structural record template + linear integer
//           extrapolation (single-token integers 0..9999, zero-padded 00..0999,
//           and 2..4-token single-digit carry runs; |delta| <= 16).
//       (b) Bounded <=2048-token gapped [t[-2], *, t[0]] / [t[-3], t[-2], *, t[0]]
//           template fallback with two-occurrence continuation agreement and
//           aligned linear integer delta substitution.
//
// Zero CUDA dependencies so host unit tests & Clang ASan/UBSan verify directly.
// ============================================================================

#include "ds41_prompt_lookup.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace ds41::c1_template {

inline constexpr int    kMinStride       = 4;
inline constexpr int    kMaxStride       = 64;
inline constexpr int    kMaxDelta        = 16;
inline constexpr size_t kMaxHistoryScan  = 4096u;
inline constexpr size_t kMaxGappedScan   = 2048u;
inline constexpr int    kMaxDraft        = pld::PldResult::kMaxDraft; // 15
inline constexpr int    kMaxVocab        = 131072;
inline constexpr int    kMaxBareNum      = 9999;
inline constexpr int    kMaxSpaceBareNum = 999;
inline constexpr size_t kMaxTokJsonBytes = 64u * 1024u * 1024u;

struct TemplateDraftConfig {
    bool enabled = false; // DS41_C1_TEMPLATE_DRAFT (default 0; active ONLY on literal "1")

    static bool parse_strict_opt_in_val(const char* v) noexcept {
        return (v != nullptr) && (v[0] == '1') && (v[1] == '\0');
    }

    static TemplateDraftConfig from_env() noexcept {
        TemplateDraftConfig cfg{};
        cfg.enabled = parse_strict_opt_in_val(std::getenv("DS41_C1_TEMPLATE_DRAFT"));
        return cfg;
    }

    // Returns 0ULL when disabled so default startup agreement is bit-identical.
    uint64_t digest_u64() const noexcept {
        if (!enabled) return 0ULL;
        return 0x4331544D504C3031ULL; // "C1TMPL01"
    }
};

// Startup agreement digest fold helper. Leaves binary_digest_u64 untouched when tag == 0ULL.
inline uint64_t fold_startup_agreement(uint64_t binary_digest_u64, uint64_t tmpl_tag) noexcept {
    if (tmpl_tag == 0ULL) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (const char ch : {'T', 'M', 'P', 'L'}) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(ch));
        h *= 1099511628211ULL;
    }
    for (int i = 0; i < 8; ++i) {
        h ^= (tmpl_tag >> (8 * i)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

// Strict B == 1 eligibility gate: piggybacks on c1_wide15_step (which already enforces
// live_request_count == 1 && pre_partition_elig_count == 1 && pld_sampler_eligible && !use_block_verify).
inline constexpr bool is_template_draft_eligible(
    const TemplateDraftConfig& cfg,
    bool c1_wide15_step
) noexcept {
    return cfg.enabled && c1_wide15_step;
}

// Compact per-token numeric metadata (4 bytes/token).
struct TokenNumMeta {
    static constexpr uint8_t kFlagValid        = 1u << 0;
    static constexpr uint8_t kFlagLeadingSpace = 1u << 1;

    int16_t val       = -1; // 0..9999
    uint8_t pad_width = 0u; // 0 = unpadded ("0".."9999"); 2/3/4 = zero-padded ("01", "001", "0001")
    uint8_t flags     = 0u;

    bool valid() const noexcept { return (flags & kFlagValid) != 0u; }
    bool leading_space() const noexcept { return (flags & kFlagLeadingSpace) != 0u; }
    bool is_bare_single_digit() const noexcept {
        return valid() && !leading_space() && pad_width == 0u && val >= 0 && val <= 9;
    }
};

// Once-at-init numeric token vocabulary map (0 B heap allocated until populated).
class NumericTokenMap {
public:
    struct ReverseTables {
        std::array<int32_t, kMaxBareNum + 1>      bare_tok;
        std::array<int32_t, 10>                   digit_tok;
        std::array<int32_t, 10>                   pad2_tok;       // "00".."09"
        std::array<int32_t, 100>                  pad3_tok;       // "000".."099"
        std::array<int32_t, 1000>                 pad4_tok;       // "0000".."0999"
        std::array<int32_t, kMaxSpaceBareNum + 1> space_bare_tok; // " 0".." 999" / "Ġ0".."Ġ999"
        std::array<int32_t, 10>                   space_pad2_tok; // " 00".." 09"

        ReverseTables() noexcept {
            bare_tok.fill(-1);
            digit_tok.fill(-1);
            pad2_tok.fill(-1);
            pad3_tok.fill(-1);
            pad4_tok.fill(-1);
            space_bare_tok.fill(-1);
            space_pad2_tok.fill(-1);
        }
    };

    void clear() noexcept {
        by_id_.clear();
        rev_.reset();
        num_registered_ = 0u;
    }

    bool loaded() const noexcept { return num_registered_ > 0u && rev_ != nullptr; }
    size_t num_registered() const noexcept { return num_registered_; }

    // Registers a single vocab entry if it is a pure ASCII decimal integer (1..4 digits),
    // optionally preceded by a single ASCII space or UTF-8 byte-level BPE space marker ('\xC4\xA0').
    bool register_token(int32_t tok_id, const char* s, size_t len) {
        if (tok_id < 0 || tok_id >= kMaxVocab || !s || len == 0u) return false;

        bool leading_space = false;
        size_t off = 0u;
        if (s[0] == ' ') {
            leading_space = true;
            off = 1u;
        } else if (len >= 2u &&
                   static_cast<unsigned char>(s[0]) == 0xC4u &&
                   static_cast<unsigned char>(s[1]) == 0xA0u) {
            leading_space = true;
            off = 2u;
        }

        const size_t dlen = len - off;
        if (dlen < 1u || dlen > 4u) return false;

        int32_t val = 0;
        for (size_t i = 0u; i < dlen; ++i) {
            const unsigned char ch = static_cast<unsigned char>(s[off + i]);
            if (ch < '0' || ch > '9') return false;
            val = val * 10 + static_cast<int32_t>(ch - '0');
        }

        const bool has_leading_zero = (dlen > 1u) && (s[off] == '0');
        const uint8_t pad_w = has_leading_zero ? static_cast<uint8_t>(dlen) : 0u;
        if (leading_space) {
            if (!has_leading_zero && val > kMaxSpaceBareNum) return false;
            if (has_leading_zero && (pad_w != 2u || val > 9)) return false;
        } else {
            if (val > kMaxBareNum) return false;
        }

        ensure_tables(static_cast<size_t>(tok_id) + 1u);
        TokenNumMeta& meta = by_id_[static_cast<size_t>(tok_id)];
        if (!meta.valid()) {
            ++num_registered_;
        }
        meta.val       = static_cast<int16_t>(val);
        meta.pad_width = pad_w;
        meta.flags     = TokenNumMeta::kFlagValid |
                         (leading_space ? TokenNumMeta::kFlagLeadingSpace : 0u);

        if (!leading_space) {
            if (!has_leading_zero) {
                if (rev_->bare_tok[static_cast<size_t>(val)] < 0) {
                    rev_->bare_tok[static_cast<size_t>(val)] = tok_id;
                }
                if (dlen == 1u && rev_->digit_tok[static_cast<size_t>(val)] < 0) {
                    rev_->digit_tok[static_cast<size_t>(val)] = tok_id;
                }
            } else if (pad_w == 2u && val < 10) {
                if (rev_->pad2_tok[static_cast<size_t>(val)] < 0) {
                    rev_->pad2_tok[static_cast<size_t>(val)] = tok_id;
                }
            } else if (pad_w == 3u && val < 100) {
                if (rev_->pad3_tok[static_cast<size_t>(val)] < 0) {
                    rev_->pad3_tok[static_cast<size_t>(val)] = tok_id;
                }
            } else if (pad_w == 4u && val < 1000) {
                if (rev_->pad4_tok[static_cast<size_t>(val)] < 0) {
                    rev_->pad4_tok[static_cast<size_t>(val)] = tok_id;
                }
            }
        } else {
            if (!has_leading_zero) {
                if (rev_->space_bare_tok[static_cast<size_t>(val)] < 0) {
                    rev_->space_bare_tok[static_cast<size_t>(val)] = tok_id;
                }
            } else if (pad_w == 2u && val < 10) {
                if (rev_->space_pad2_tok[static_cast<size_t>(val)] < 0) {
                    rev_->space_pad2_tok[static_cast<size_t>(val)] = tok_id;
                }
            }
        }
        return true;
    }

    // Minimal, bounds-checked HuggingFace tokenizer.json `"vocab"` scanner (runs once at boot).
    bool load_from_tokenizer_json(const std::string& path) {
        clear();
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const std::streamoff sz = f.tellg();
        if (sz <= 0 || static_cast<size_t>(sz) > kMaxTokJsonBytes) return false;
        std::string raw(static_cast<size_t>(sz), '\0');
        f.seekg(0, std::ios::beg);
        if (!f.read(raw.data(), sz)) return false;
        return load_from_tokenizer_json_bytes(raw.data(), raw.size());
    }

    bool load_from_tokenizer_json_bytes(const char* data, size_t n) {
        clear();
        if (!data || n == 0u || n > kMaxTokJsonBytes) return false;

        // Locate `"vocab"` followed by optional whitespace, `:`, optional whitespace, `{`.
        size_t pos = 0u;
        size_t obj_start = n;
        while (pos + 7u <= n) {
            const void* found = std::memchr(data + pos, '"', n - pos);
            if (!found) break;
            const size_t q = static_cast<size_t>(static_cast<const char*>(found) - data);
            if (q + 7u <= n && std::memcmp(data + q, "\"vocab\"", 7u) == 0) {
                size_t cur = q + 7u;
                skip_ws(data, n, cur);
                if (cur < n && data[cur] == ':') {
                    ++cur;
                    skip_ws(data, n, cur);
                    if (cur < n && data[cur] == '{') {
                        obj_start = cur + 1u;
                        break;
                    }
                }
            }
            pos = q + 1u;
        }
        if (obj_start >= n) return false;

        size_t cur = obj_start;
        std::string key;
        key.reserve(32u);
        while (cur < n) {
            skip_ws(data, n, cur);
            if (cur >= n || data[cur] == '}') break;
            if (data[cur] == ',') {
                ++cur;
                continue;
            }
            if (!read_json_string(data, n, cur, key)) return false;
            skip_ws(data, n, cur);
            if (cur >= n || data[cur] != ':') return false;
            ++cur;
            skip_ws(data, n, cur);
            int32_t id = -1;
            if (!read_json_i32(data, n, cur, id)) return false;
            (void)register_token(id, key.data(), key.size());
        }
        return loaded();
    }

    bool decode(int32_t tok_id, TokenNumMeta* out) const noexcept {
        if (!out || tok_id < 0 || static_cast<size_t>(tok_id) >= by_id_.size()) return false;
        const TokenNumMeta& m = by_id_[static_cast<size_t>(tok_id)];
        if (!m.valid()) return false;
        *out = m;
        return true;
    }

    int32_t encode(int32_t val, uint8_t pad_width, bool leading_space) const noexcept {
        if (!rev_ || val < 0) return -1;
        if (leading_space) {
            if (pad_width == 2u && val < 10) return rev_->space_pad2_tok[static_cast<size_t>(val)];
            if (val <= kMaxSpaceBareNum) return rev_->space_bare_tok[static_cast<size_t>(val)];
            return -1;
        }
        if (pad_width == 2u && val < 10) return rev_->pad2_tok[static_cast<size_t>(val)];
        if (pad_width == 3u && val < 100) return rev_->pad3_tok[static_cast<size_t>(val)];
        if (pad_width == 4u && val < 1000) return rev_->pad4_tok[static_cast<size_t>(val)];
        if (val <= kMaxBareNum) return rev_->bare_tok[static_cast<size_t>(val)];
        return -1;
    }

    int32_t digit_token(int d) const noexcept {
        if (!rev_ || d < 0 || d > 9) return -1;
        return rev_->digit_tok[static_cast<size_t>(d)];
    }

private:
    void ensure_tables(size_t need_size) {
        if (!rev_) rev_ = std::make_unique<ReverseTables>();
        if (by_id_.size() < need_size) {
            const size_t next_sz = std::min<size_t>(
                static_cast<size_t>(kMaxVocab),
                std::max<size_t>(need_size, by_id_.empty() ? 4096u : by_id_.size() * 2u));
            by_id_.resize(next_sz);
        }
    }

    static void skip_ws(const char* d, size_t n, size_t& cur) noexcept {
        while (cur < n) {
            const unsigned char c = static_cast<unsigned char>(d[cur]);
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++cur;
            } else {
                break;
            }
        }
    }

    static bool read_hex4(const char* d, size_t n, size_t& cur, uint32_t& out) noexcept {
        if (cur + 4u > n) return false;
        uint32_t v = 0u;
        for (int i = 0; i < 4; ++i) {
            const unsigned char c = static_cast<unsigned char>(d[cur + static_cast<size_t>(i)]);
            uint32_t nibble = 0u;
            if (c >= '0' && c <= '9') nibble = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') nibble = 10u + static_cast<uint32_t>(c - 'a');
            else if (c >= 'A' && c <= 'F') nibble = 10u + static_cast<uint32_t>(c - 'A');
            else return false;
            v = (v << 4) | nibble;
        }
        cur += 4u;
        out = v;
        return true;
    }

    static bool read_json_string(const char* d, size_t n, size_t& cur, std::string& out) {
        out.clear();
        if (cur >= n || d[cur] != '"') return false;
        ++cur;
        while (cur < n) {
            const char c = d[cur++];
            if (c == '"') return true;
            if (c != '\\') {
                if (out.size() < 32u) out.push_back(c);
                continue;
            }
            if (cur >= n) return false;
            const char esc = d[cur++];
            switch (esc) {
                case '"':  case '\\': case '/': if (out.size() < 32u) out.push_back(esc); break;
                case 'b':  if (out.size() < 32u) out.push_back('\b'); break;
                case 'f':  if (out.size() < 32u) out.push_back('\f'); break;
                case 'n':  if (out.size() < 32u) out.push_back('\n'); break;
                case 'r':  if (out.size() < 32u) out.push_back('\r'); break;
                case 't':  if (out.size() < 32u) out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!read_hex4(d, n, cur, cp)) return false;
                    // Append minimal UTF-8 for BMP codepoints (handles \u0120 = 'Ġ' cleanly).
                    if (out.size() < 28u) {
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                    }
                    break;
                }
                default:
                    return false;
            }
        }
        return false;
    }

    static bool read_json_i32(const char* d, size_t n, size_t& cur, int32_t& out) noexcept {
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

    std::vector<TokenNumMeta>      by_id_;
    std::unique_ptr<ReverseTables> rev_;
    size_t                         num_registered_ = 0u;
};

struct TemplateResult {
    static constexpr uint8_t kKindNone   = 0u;
    static constexpr uint8_t kKindStride = 1u;
    static constexpr uint8_t kKindGapped = 2u;

    pld::PldResult pld{};
    bool           has_numeric_delta = false;
    uint8_t        matcher_kind      = kKindNone;
};

// Allocation-free per-request structural template + numeric-delta suffix drafter.
class TemplateDrafter {
public:
    NumericTokenMap& num_map() noexcept { return num_map_; }
    const NumericTokenMap& num_map() const noexcept { return num_map_; }

    bool load_tokenizer_json(const std::string& path) {
        return num_map_.load_from_tokenizer_json(path);
    }

    // Pre-DSpark lookup over a request's committed PromptLookup ring buffer.
    TemplateResult propose(const pld::PromptLookup& pld, int cap) const noexcept {
        if (cap <= 0 || pld.end < static_cast<uint32_t>(kMinStride)) return {};
        const uint32_t avail = std::min<uint32_t>(pld.end, pld::PromptLookup::W);
        const uint32_t take  = std::min<uint32_t>(avail, static_cast<uint32_t>(kMaxHistoryScan));
        const uint32_t start = pld.end - take;
        HistoryView view{&pld, start, static_cast<size_t>(take), nullptr, 0u};
        return propose_view(view, cap);
    }

    // Post-DSpark tail lookup over committed PromptLookup + neural draft tokens [0..k_neural-1].
    TemplateResult propose_for_tail(
        const pld::PromptLookup& pld,
        const int32_t* draft_toks,
        int k_neural,
        int cap
    ) const noexcept {
        if (cap <= 0 || !draft_toks || k_neural <= 0 || pld.end == 0u) return {};
        const size_t extra_n = static_cast<size_t>(k_neural);
        const uint32_t avail = std::min<uint32_t>(pld.end, pld::PromptLookup::W);
        const size_t comm_cap = (kMaxHistoryScan > extra_n) ? (kMaxHistoryScan - extra_n) : 0u;
        const uint32_t take = std::min<uint32_t>(avail, static_cast<uint32_t>(comm_cap));
        const uint32_t start = pld.end - take;
        HistoryView view{&pld, start, static_cast<size_t>(take), draft_toks, extra_n};
        return propose_view(view, cap);
    }

    // Contiguous-array overload (for direct host tests and unit benchmarks).
    TemplateResult propose_tokens(const int32_t* hist, size_t hist_len, int cap) const noexcept {
        if (!hist || hist_len < static_cast<size_t>(kMinStride) || cap <= 0) return {};
        const size_t take = std::min<size_t>(hist_len, kMaxHistoryScan);
        const int32_t* ptr = hist + (hist_len - take);
        HistoryView view{nullptr, 0u, 0u, ptr, take};
        return propose_view(view, cap);
    }

private:
    struct HistoryView {
        const pld::PromptLookup* pld       = nullptr;
        uint32_t                 pld_start = 0u;
        size_t                   pld_len   = 0u;
        const int32_t*           extra     = nullptr;
        size_t                   extra_len = 0u;

        size_t size() const noexcept { return pld_len + extra_len; }

        int32_t at(size_t idx) const noexcept {
            if (idx < pld_len) {
                return pld->tokens[(pld_start + static_cast<uint32_t>(idx)) & pld::PromptLookup::kMask];
            }
            return extra[idx - pld_len];
        }
    };

    enum class SlotKind : uint8_t {
        Fixed     = 0u,
        NumSingle = 1u,
        NumSpan   = 2u,
        Var       = 3u,
    };

    struct PeriodSlot {
        SlotKind kind          = SlotKind::Var;
        int32_t  token         = -1; // Fixed token
        int32_t  base_val      = 0;  // Value in record r-1
        int16_t  delta         = 0;  // Linear delta (r-1) - (r-2)
        uint8_t  pad_width     = 0u;
        uint8_t  leading_space = 0u;
        uint8_t  span_len      = 1u; // NumSpan: total digits (2..4)
        uint8_t  span_pos      = 0u; // NumSpan: index within span (0..span_len-1)
    };

    static int32_t pow10_small(int digits) noexcept {
        static constexpr int32_t kPow10[5] = {1, 10, 100, 1000, 10000};
        return (digits >= 0 && digits <= 4) ? kPow10[digits] : 10000;
    }

    static bool is_valid_delta(int32_t d) noexcept {
        return d != 0 && d >= -kMaxDelta && d <= kMaxDelta;
    }

    TemplateResult propose_view(const HistoryView& view, int cap) const noexcept {
        const int eff_cap = std::min(cap, kMaxDraft);
        if (eff_cap <= 0 || view.size() < static_cast<size_t>(kMinStride)) return {};

        bool next_is_known_var = false;
        TemplateResult best = propose_stride(view, eff_cap, &next_is_known_var);
        if (best.pld.count >= 4u) return best;
        if (best.pld.count == 0u && next_is_known_var) return best;

        const TemplateResult gapped = propose_gapped(view, eff_cap);
        if (gapped.pld.count > best.pld.count) return gapped;
        return best;
    }

    // Matcher (a): Stride-P in [4..64] structural record template + linear numeric extrapolation.
    TemplateResult propose_stride(const HistoryView& view, int eff_cap, bool* next_is_known_var) const noexcept {
        TemplateResult best{};
        if (next_is_known_var) *next_is_known_var = false;
        const size_t N = view.size();
        if (N < static_cast<size_t>(2 * kMinStride)) return best;

        const int p_hi = std::min<int>(kMaxStride, static_cast<int>(N / 2u));
        const int32_t last0 = view.at(N - 1u);
        const int32_t last1 = view.at(N - 2u);
        const int32_t last2 = view.at(N - 3u);
        const bool has_num_map = num_map_.loaded();
        PeriodSlot slots[kMaxStride];

        for (int P = kMinStride; P <= p_hi; ++P) {
            const size_t p_sz = static_cast<size_t>(P);
            // Fast tail-anchor filter: at least one of the last three tokens must match at stride P
            // (handles 1-token and 2-digit carry endings while skipping >98% of prose periods).
            const bool tail_hit = (last0 == view.at(N - 1u - p_sz)) ||
                                  (last1 == view.at(N - 2u - p_sz)) ||
                                  (last2 == view.at(N - 3u - p_sz));
            if (!tail_hit) continue;

            int fixed_cnt = 0;
            int num_cnt   = 0;
            int var_cnt   = 0;
            const int max_var = (P >= 8) ? 2 : 1;
            const size_t r1_base = N - p_sz;
            const size_t r2_base = N - 2u * p_sz;
            const bool has_r3    = (N >= 3u * p_sz);
            const size_t r3_base = has_r3 ? (N - 3u * p_sz) : 0u;

            bool bail = false;
            for (int off = 0; off < P; ) {
                const int32_t t1 = view.at(r1_base + static_cast<size_t>(off));
                const int32_t t2 = view.at(r2_base + static_cast<size_t>(off));

                // Check multi-token contiguous 1-digit bare run (e.g. "1","9" -> "2","0") when present.
                if (has_num_map) {
                    TokenNumMeta m1{}, m2{};
                    if (num_map_.decode(t1, &m1) && m1.is_bare_single_digit() &&
                        num_map_.decode(t2, &m2) && m2.is_bare_single_digit()) {
                        int span = 1;
                        bool any_diff = (t1 != t2);
                        while (off + span < P && span < 4) {
                            TokenNumMeta ma{}, mb{};
                            const int32_t ta = view.at(r1_base + static_cast<size_t>(off + span));
                            const int32_t tb = view.at(r2_base + static_cast<size_t>(off + span));
                            if (!num_map_.decode(ta, &ma) || !ma.is_bare_single_digit() ||
                                !num_map_.decode(tb, &mb) || !mb.is_bare_single_digit()) {
                                break;
                            }
                            if (ta != tb) any_diff = true;
                            ++span;
                        }
                        if (span >= 2 && any_diff) {
                            int32_t v1 = 0, v2 = 0;
                            for (int k = 0; k < span; ++k) {
                                TokenNumMeta ma{}, mb{};
                                (void)num_map_.decode(view.at(r1_base + static_cast<size_t>(off + k)), &ma);
                                (void)num_map_.decode(view.at(r2_base + static_cast<size_t>(off + k)), &mb);
                                v1 = v1 * 10 + static_cast<int32_t>(ma.val);
                                v2 = v2 * 10 + static_cast<int32_t>(mb.val);
                            }
                            const int32_t d = v1 - v2;
                            bool linear_ok = is_valid_delta(d);
                            if (linear_ok && has_r3) {
                                int32_t v3 = 0;
                                bool r3_digits = true;
                                for (int k = 0; k < span; ++k) {
                                    TokenNumMeta mc{};
                                    if (!num_map_.decode(view.at(r3_base + static_cast<size_t>(off + k)), &mc) ||
                                        !mc.is_bare_single_digit()) {
                                        r3_digits = false;
                                        break;
                                    }
                                    v3 = v3 * 10 + static_cast<int32_t>(mc.val);
                                }
                                if (r3_digits && (v2 - v3) != d) linear_ok = false;
                            }
                            if (linear_ok) {
                                for (int k = 0; k < span; ++k) {
                                    PeriodSlot& sl = slots[off + k];
                                    sl.kind      = SlotKind::NumSpan;
                                    sl.base_val  = v1;
                                    sl.delta     = static_cast<int16_t>(d);
                                    sl.span_len  = static_cast<uint8_t>(span);
                                    sl.span_pos  = static_cast<uint8_t>(k);
                                }
                                num_cnt += span;
                                off += span;
                                continue;
                            }
                        }
                    }
                }

                if (t1 == t2) {
                    PeriodSlot& sl = slots[off];
                    sl.kind  = SlotKind::Fixed;
                    sl.token = t1;
                    ++fixed_cnt;
                    ++off;
                    continue;
                }

                // Single-token linear numeric delta (e.g. "1" -> "2", "01" -> "02", "101" -> "102").
                bool matched_num = false;
                if (has_num_map) {
                    TokenNumMeta m1{}, m2{};
                    if (num_map_.decode(t1, &m1) && num_map_.decode(t2, &m2) &&
                        m1.leading_space() == m2.leading_space()) {
                        const int32_t d = static_cast<int32_t>(m1.val) - static_cast<int32_t>(m2.val);
                        if (is_valid_delta(d)) {
                            bool linear_ok = true;
                            if (has_r3) {
                                TokenNumMeta m3{};
                                const int32_t t3 = view.at(r3_base + static_cast<size_t>(off));
                                if (num_map_.decode(t3, &m3) && m3.leading_space() == m1.leading_space()) {
                                    if ((static_cast<int32_t>(m2.val) - static_cast<int32_t>(m3.val)) != d) {
                                        linear_ok = false;
                                    }
                                }
                            }
                            if (linear_ok) {
                                PeriodSlot& sl = slots[off];
                                sl.kind          = SlotKind::NumSingle;
                                sl.base_val      = static_cast<int32_t>(m1.val);
                                sl.delta         = static_cast<int16_t>(d);
                                sl.pad_width     = (m1.pad_width != 0u) ? m1.pad_width : m2.pad_width;
                                sl.leading_space = m1.leading_space() ? 1u : 0u;
                                ++num_cnt;
                                matched_num = true;
                            }
                        }
                    }
                }
                if (!matched_num) {
                    slots[off].kind = SlotKind::Var;
                    ++var_cnt;
                    if (var_cnt > max_var) {
                        bail = true;
                        break;
                    }
                }
                ++off;
            }
            if (bail) continue;

            // Structural template quality gate (rejects random prose while passing JSON/CSV/lists).
            const int min_fixed = (P <= 5) ? 2 : std::max(3, P / 2);
            if (fixed_cnt < min_fixed) continue;
            if (P <= 5 && var_cnt > 0) continue;
            if ((fixed_cnt + num_cnt) * 4 < P * 3) continue;
            // Reject phase-shifted periods where the generation frontier itself is mismatched alongside
            // another varying slot (lets the gapped matcher handle variable-length record fields).
            if (slots[P - 1].kind == SlotKind::Var && var_cnt > 1) continue;
            if (slots[0].kind == SlotKind::Var) {
                if (next_is_known_var) *next_is_known_var = true;
                continue;
            }

            // Project up to eff_cap tokens forward, incrementing numeric slots by +step*delta
            // and stopping immediately at any varying non-numeric slot or out-of-range integer.
            TemplateResult cand{};
            cand.matcher_kind = TemplateResult::kKindStride;
            cand.pld.distance = static_cast<uint32_t>(P);

            int out_n = 0;
            bool used_delta = false;
            for (int j = 0; j < eff_cap; ++j) {
                const int off  = j % P;
                const int step = (j / P) + 1;
                const PeriodSlot& sl = slots[off];
                if (sl.kind == SlotKind::Fixed) {
                    cand.pld.tokens[out_n++] = sl.token;
                } else if (sl.kind == SlotKind::NumSingle) {
                    const int32_t v_next = sl.base_val + step * static_cast<int32_t>(sl.delta);
                    const int32_t tok_next = num_map_.encode(v_next, sl.pad_width, sl.leading_space != 0u);
                    if (tok_next < 0) break;
                    cand.pld.tokens[out_n++] = tok_next;
                    used_delta = true;
                } else if (sl.kind == SlotKind::NumSpan) {
                    const int32_t v_next = sl.base_val + step * static_cast<int32_t>(sl.delta);
                    const int32_t limit  = pow10_small(static_cast<int>(sl.span_len));
                    if (v_next < 0 || v_next >= limit) break;
                    const int div = pow10_small(static_cast<int>(sl.span_len - 1u - sl.span_pos));
                    const int digit = (v_next / div) % 10;
                    const int32_t tok_next = num_map_.digit_token(digit);
                    if (tok_next < 0) break;
                    cand.pld.tokens[out_n++] = tok_next;
                    used_delta = true;
                } else {
                    break;
                }
            }
            if (out_n <= 0) continue;

            // Measure honest structural match length backward from N - 1 at stride P (capped at 64).
            const int max_back = std::min<int>(pld::PromptLookup::kMaxBackward, static_cast<int>(N - p_sz));
            int span_len = 0;
            for (int u = 0; u < max_back; ++u) {
                const size_t pos = N - 1u - static_cast<size_t>(u);
                const int off = (P - 1 - (u % P));
                const PeriodSlot& sl = slots[off];
                const int32_t cur_tok  = view.at(pos);
                const int32_t prev_tok = view.at(pos - p_sz);
                if (cur_tok == prev_tok) {
                    ++span_len;
                } else if (sl.kind == SlotKind::NumSingle) {
                    TokenNumMeta mc{}, mp{};
                    if (num_map_.decode(cur_tok, &mc) && num_map_.decode(prev_tok, &mp) &&
                        mc.leading_space() == mp.leading_space() &&
                        (static_cast<int32_t>(mc.val) - static_cast<int32_t>(mp.val)) == static_cast<int32_t>(sl.delta)) {
                        ++span_len;
                    } else {
                        break;
                    }
                } else if (sl.kind == SlotKind::NumSpan) {
                    TokenNumMeta mc{}, mp{};
                    if (num_map_.decode(cur_tok, &mc) && mc.is_bare_single_digit() &&
                        num_map_.decode(prev_tok, &mp) && mp.is_bare_single_digit()) {
                        ++span_len;
                    } else {
                        break;
                    }
                } else if (sl.kind == SlotKind::Var && u < P) {
                    // Allow a single known variable field inside the verified first period without inflating span.
                    continue;
                } else {
                    break;
                }
            }
            if (span_len < static_cast<int>(pld::PromptLookup::kGram)) continue;

            cand.pld.count        = static_cast<uint8_t>(out_n);
            cand.pld.match_len    = static_cast<uint8_t>(std::min(span_len, pld::PromptLookup::kMaxBackward));
            cand.has_numeric_delta = used_delta || (num_cnt > 0);

            const bool better =
                (cand.pld.count > best.pld.count) ||
                (cand.pld.count == best.pld.count && cand.has_numeric_delta && !best.has_numeric_delta) ||
                (cand.pld.count == best.pld.count && cand.has_numeric_delta == best.has_numeric_delta &&
                 cand.pld.match_len > best.pld.match_len);
            if (better) {
                best = cand;
            }
        }
        return best;
    }

    // Matcher (b): Bounded <=2048-token gapped [t[-2], *, t[0]] / [t[-3], t[-2], *, t[0]] fallback.
    TemplateResult propose_gapped(const HistoryView& view, int eff_cap) const noexcept {
        TemplateResult out{};
        const size_t N = view.size();
        if (N < 6u) return out;

        const size_t scan_lo = (N > kMaxGappedScan) ? (N - kMaxGappedScan) : 0u;
        const int32_t t0 = view.at(N - 1u);
        const int32_t t1 = view.at(N - 2u); // varying gap token '*'
        const int32_t t2 = view.at(N - 3u);
        const int32_t t3 = view.at(N - 4u);
        const bool has_num_map = num_map_.loaded();

        // Collect up to 2 newest occurrences for:
        //   - 4-token gapped anchor [t3, t2, *{1..3}, t0] (handles variable-token-length field values!)
        //   - 3-token gapped anchor [t2, *, t0]
        size_t pos4[2]{0u, 0u};
        int    gap4[2]{1, 1};
        int    n4 = 0;
        size_t pos3[2]{0u, 0u};
        int    n3 = 0;

        for (size_t p = N - 2u; p >= scan_lo + 2u; --p) {
            if (view.at(p) == t0) {
                if (view.at(p - 2u) == t2 && view.at(p - 1u) != t1) {
                    if (n3 < 2) pos3[n3++] = p;
                }
                if (n4 < 2) {
                    for (int g = 1; g <= 3; ++g) {
                        const size_t need = static_cast<size_t>(g + 2);
                        if (p < scan_lo + need) break;
                        if (view.at(p - static_cast<size_t>(g + 1)) == t2 &&
                            view.at(p - static_cast<size_t>(g + 2)) == t3) {
                            if (g == 1 && view.at(p - 1u) == t1) break; // verbatim match, not gapped
                            pos4[n4] = p;
                            gap4[n4] = g;
                            ++n4;
                            break;
                        }
                    }
                    if (n4 == 2) break;
                }
            }
            if (p == scan_lo + 2u) break;
        }

        // Helper: project shared continuation across two occurrences (pos1 > pos2) with optional numeric delta.
        auto build_two_occ = [&](size_t p1, int g1, size_t p2, int anchor_fixed, int min_cont) -> TemplateResult {
            TemplateResult res{};
            if (p1 <= p2 || p1 + 1u >= N) return res;
            const size_t max_j1 = (N - 1u) - p1;
            const size_t max_j2 = (p1 - p2); // never overlap into p1's prefix
            const int lim = static_cast<int>(std::min<size_t>({static_cast<size_t>(eff_cap), max_j1, max_j2}));
            if (lim < min_cont) return res;

            int cnt = 0;
            bool used_delta = false;
            for (int j = 0; j < lim; ++j) {
                const int32_t c1 = view.at(p1 + 1u + static_cast<size_t>(j));
                const int32_t c2 = view.at(p2 + 1u + static_cast<size_t>(j));
                if (c1 == c2) {
                    res.pld.tokens[cnt++] = c1;
                } else if (has_num_map) {
                    TokenNumMeta m1{}, m2{};
                    if (num_map_.decode(c1, &m1) && num_map_.decode(c2, &m2) &&
                        m1.leading_space() == m2.leading_space()) {
                        const int32_t d = static_cast<int32_t>(m1.val) - static_cast<int32_t>(m2.val);
                        if (is_valid_delta(d)) {
                            const uint8_t pw = (m1.pad_width != 0u) ? m1.pad_width : m2.pad_width;
                            const int32_t tok_next = num_map_.encode(
                                static_cast<int32_t>(m1.val) + d, pw, m1.leading_space());
                            if (tok_next >= 0) {
                                res.pld.tokens[cnt++] = tok_next;
                                used_delta = true;
                                continue;
                            }
                        }
                    }
                    break;
                } else {
                    break;
                }
            }
            if (cnt < min_cont) return {};

            // Extend backward past the gap on p1 to measure honest structural match length.
            int back_match = anchor_fixed;
            const size_t p1_pre = p1 - static_cast<size_t>(g1 + 1);
            const size_t n_pre  = N - 3u;
            const int max_b = std::min<int>(
                pld::PromptLookup::kMaxBackward,
                static_cast<int>(std::min(p1_pre - scan_lo, n_pre)));
            for (int u = anchor_fixed - 1; u <= max_b; ++u) {
                if (view.at(p1_pre - static_cast<size_t>(u)) == view.at(n_pre - static_cast<size_t>(u))) {
                    ++back_match;
                } else {
                    break;
                }
            }
            const int mlen = std::min(pld::PromptLookup::kMaxBackward, std::max(back_match, 4));
            res.pld.count         = static_cast<uint8_t>(cnt);
            res.pld.match_len     = static_cast<uint8_t>(mlen);
            res.pld.distance      = static_cast<uint32_t>((N - 1u) - p1);
            res.has_numeric_delta = used_delta;
            res.matcher_kind      = TemplateResult::kKindGapped;
            return res;
        };

        // Priority 1: Two occurrences of 4-token gapped anchor [t3, t2, *{1..3}, t0].
        if (n4 == 2) {
            TemplateResult r = build_two_occ(pos4[0], gap4[0], pos4[1], 3, 2);
            if (r.pld.count > 0u) return r;
        }
        // Priority 2: Two occurrences of 3-token gapped anchor [t2, *, t0] sharing >= 4 continuation tokens.
        if (n3 == 2) {
            TemplateResult r = build_two_occ(pos3[0], 1, pos3[1], 2, 4);
            if (r.pld.count > 0u) return r;
        }
        // Priority 3: Single strong 4-token gapped anchor [t3, t2, *, t0] where either the gap is a
        // linear numeric delta (|d| <= 16) OR >= 4 exact tokens surround the gap ([t4, t3, t2, *, t0]).
        if (n4 == 1 && gap4[0] == 1) {
            const size_t p1 = pos4[0];
            bool gap_is_num_delta = false;
            if (has_num_map) {
                TokenNumMeta mc{}, mp{};
                if (num_map_.decode(t1, &mc) && num_map_.decode(view.at(p1 - 1u), &mp) &&
                    mc.leading_space() == mp.leading_space()) {
                    const int32_t d = static_cast<int32_t>(mc.val) - static_cast<int32_t>(mp.val);
                    gap_is_num_delta = is_valid_delta(d);
                }
            }
            int back_exact = 3; // t0, t2, t3 already matched
            const int max_b = std::min<int>(pld::PromptLookup::kMaxBackward, static_cast<int>(p1 - scan_lo));
            for (int u = 4; u < max_b; ++u) {
                if (view.at(p1 - static_cast<size_t>(u)) == view.at(N - 1u - static_cast<size_t>(u))) {
                    ++back_exact;
                } else {
                    break;
                }
            }
            if (gap_is_num_delta || back_exact >= 4) {
                // Stop before running into the current record's prefix [N - 4 .. N - 1].
                const size_t stop_pos = (N > 4u) ? (N - 4u) : p1;
                if (p1 + 1u < stop_pos) {
                    const int take = std::min<int>(eff_cap, static_cast<int>(stop_pos - (p1 + 1u)));
                    if (take >= 2) {
                        for (int j = 0; j < take; ++j) {
                            out.pld.tokens[j] = view.at(p1 + 1u + static_cast<size_t>(j));
                        }
                        out.pld.count        = static_cast<uint8_t>(take);
                        out.pld.match_len    = static_cast<uint8_t>(
                            std::min(pld::PromptLookup::kMaxBackward, std::max(back_exact, 4)));
                        out.pld.distance     = static_cast<uint32_t>((N - 1u) - p1);
                        out.has_numeric_delta = gap_is_num_delta;
                        out.matcher_kind     = TemplateResult::kKindGapped;
                    }
                }
            }
        }
        return out;
    }

    NumericTokenMap num_map_{};
};

} // namespace ds41::c1_template
