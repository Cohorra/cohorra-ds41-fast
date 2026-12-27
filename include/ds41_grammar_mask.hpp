#pragma once

#include "ds41_config.h"
#include "ds41_fast.h"
#include "ds41_numeric_guard.hpp"
#include "ds41_sampler.hpp"
#include "ds41_spec_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__)
#define DS41_GM_HD __host__ __device__ __forceinline__
#else
#define DS41_GM_HD inline
#endif

namespace ds41::grammar {

inline constexpr int32_t kAdvanceContinue = 0;
inline constexpr int32_t kAdvanceComplete = 1;
inline constexpr int32_t kAdvanceDeadEnd  = -1;

// Number of uint32_t bitmask words required for `vocab_size` tokens.
DS41_GM_HD uint32_t vocab_words(int32_t vocab_size) noexcept {
    if (vocab_size <= 0) return 0u;
    const uint32_t v = static_cast<uint32_t>(vocab_size);
    return (v >> 5) + ((v & 31u) != 0u ? 1u : 0u);
}

// True iff global token ID `gid` has its bit set in `row_mask[0..words-1]`.
DS41_GM_HD bool bit_allowed(const uint32_t* row_mask, uint32_t words, int32_t gid) noexcept {
    if (!row_mask) return true;
    if (gid < 0) return false;
    const uint32_t u = static_cast<uint32_t>(gid);
    const uint32_t w = u >> 5;
    if (w >= words) return false;
    return ((row_mask[w] >> (u & 31u)) & 1u) != 0u;
}

// Count set bits within `[0, vocab_size)` and return the unique forced token ID if exactly one
// token is allowed, or -1 if 0 or >= 2 tokens are allowed.
inline int32_t find_single_forced_token(const uint32_t* row_mask, int32_t vocab_size) noexcept {
    if (!row_mask || vocab_size <= 0) return -1;
    const uint32_t words = vocab_words(vocab_size);
    int32_t forced = -1;
    for (uint32_t w = 0u; w < words; ++w) {
        uint32_t bits = row_mask[w];
        const uint32_t rem = static_cast<uint32_t>(vocab_size) - (w << 5);
        if (rem < 32u) {
            bits &= ((1u << rem) - 1u);
        }
        if (bits == 0u) continue;
        // More than one bit set in this word?
        if ((bits & (bits - 1u)) != 0u) return -1;
        // Already found a bit in an earlier word?
        if (forced >= 0) return -1;
        uint32_t tz = 0u;
        while (((bits >> tz) & 1u) == 0u) ++tz;
        forced = static_cast<int32_t>((w << 5) + tz);
    }
    return forced;
}

// Convenience wrapper connecting per-row bitmasks to CED forced-token half-depth eligibility
// (`include/ds41_spec_oracle.hpp`).
inline bool row_pair_ced_half_depth_eligible(
    const uint32_t* cur_mask,
    const uint32_t* next_mask,
    int32_t vocab_size,
    bool needs_full_logits,
    int32_t* out_cur_forced = nullptr,
    int32_t* out_next_forced = nullptr
) noexcept {
    const int32_t cur_tok  = cur_mask ? find_single_forced_token(cur_mask, vocab_size) : -1;
    const int32_t next_tok = next_mask ? find_single_forced_token(next_mask, vocab_size) : -1;
    if (out_cur_forced) *out_cur_forced = cur_tok;
    if (out_next_forced) *out_next_forced = next_tok;
    return ds41::ced_forced_token_half_depth_eligible(
        cur_mask != nullptr && next_mask != nullptr,
        cur_tok >= 0,
        next_tok >= 0,
        needs_full_logits
    );
}

// Move-only RAII owner for a request's `ds41_grammar_hooks_t` callbacks.
class GrammarController {
public:
    GrammarController() = default;
    ~GrammarController() { reset(); }

    GrammarController(const GrammarController&) = delete;
    GrammarController& operator=(const GrammarController&) = delete;

    GrammarController(GrammarController&& other) noexcept : hooks_(other.hooks_) {
        other.hooks_ = ds41_grammar_hooks_t{};
    }

    GrammarController& operator=(GrammarController&& other) noexcept {
        if (this != &other) {
            reset();
            hooks_ = other.hooks_;
            other.hooks_ = ds41_grammar_hooks_t{};
        }
        return *this;
    }

    bool active() const noexcept {
        return hooks_.build_verify_masks != nullptr && hooks_.advance_committed != nullptr;
    }

    void reset() noexcept {
        const ds41_grammar_hooks_t old = hooks_;
        hooks_ = ds41_grammar_hooks_t{};
        if (old.destroy != nullptr) {
            try {
                old.destroy(old.user_ctx);
            } catch (...) {
                // Contain foreign C++ exceptions across the C ABI boundary.
            }
        }
    }

    // Takes ownership of `hooks`. Validates operational callbacks, requires `destroy != nullptr`
    // whenever `user_ctx != nullptr`, and rejects self-reinstallation of an already-owned context.
    bool install(const ds41_grammar_hooks_t* hooks) noexcept {
        if (hooks == nullptr) {
            reset();
            return true;
        }
        if (hooks->build_verify_masks == nullptr || hooks->advance_committed == nullptr) {
            return false;
        }
        if (hooks->user_ctx != nullptr && hooks->destroy == nullptr) {
            return false;
        }
        if (hooks->user_ctx != nullptr && hooks->user_ctx == hooks_.user_ctx) {
            return false;
        }
        reset();
        hooks_ = *hooks;
        return true;
    }

    bool build_verify_masks(
        const int32_t* draft_tokens,
        size_t num_drafts,
        uint32_t words,
        uint32_t* out_masks,
        uint8_t* out_row_active
    ) const noexcept {
        if (!active() || !out_masks || !out_row_active || words == 0u) return false;
        if (num_drafts > 0u && !draft_tokens) return false;
        try {
            return hooks_.build_verify_masks(
                       hooks_.user_ctx, draft_tokens, num_drafts, words, out_masks, out_row_active) == 0;
        } catch (...) {
            return false;
        }
    }

    int32_t advance_committed(const int32_t* tokens, size_t num_tokens) const noexcept {
        if (!active()) return kAdvanceContinue;
        if (num_tokens == 0u) return kAdvanceContinue;
        if (!tokens) return kAdvanceDeadEnd;
        try {
            const int32_t rc = hooks_.advance_committed(hooks_.user_ctx, tokens, num_tokens);
            // Accept ONLY explicit continue (0) or complete (1); any other code fails closed!
            return (rc == kAdvanceContinue || rc == kAdvanceComplete) ? rc : kAdvanceDeadEnd;
        } catch (...) {
            return kAdvanceDeadEnd;
        }
    }

    // Strictly read-only deterministic forced-chain extraction.
    // Starting from the request's committed grammar state (never mutating it), walks up to
    // `max_k` lookahead positions and records every consecutive position whose DFA bitmask
    // permits exactly one token (`|Allowed| == 1 => P_target(f_j | mask_j) == 1.0` identically
    // at both T=0 and T>0 -> 100% lossless, 0-ULP, TVD=0!).
    int extract_forced_chain(
        int32_t* out_toks,
        int max_k,
        int32_t vocab_size = ds41::kVocabSize
    ) const noexcept {
        if (!active() || !out_toks || max_k <= 0 || vocab_size <= 0) return 0;
        const uint32_t words = vocab_words(vocab_size);
        if (words == 0u) return 0;
        try {
            std::vector<uint32_t> scratch_masks(
                static_cast<size_t>(max_k + 1) * static_cast<size_t>(words), 0u);
            std::vector<uint8_t> scratch_active(static_cast<size_t>(max_k + 1), 0u);
            int count = 0;
            for (int j = 0; j < max_k; ++j) {
                if (!build_verify_masks(
                        count > 0 ? out_toks : nullptr,
                        static_cast<size_t>(count),
                        words,
                        scratch_masks.data(),
                        scratch_active.data())) {
                    break;
                }
                if (scratch_active[static_cast<size_t>(j)] == 0u) break;
                const uint32_t* row_j = scratch_masks.data() + static_cast<size_t>(j) * static_cast<size_t>(words);
                const int32_t forced = find_single_forced_token(row_j, vocab_size);
                if (forced < 0) break;
                out_toks[count++] = forced;
            }
            return count;
        } catch (...) {
            return 0;
        }
    }

    // Strictly read-only post-DSpark grammar snap, illegal-token
    // truncation, and trailing forced-chain fast-forward (`0-ULP`, `TVD=0`).
    //   - Walks `j = 0 .. k_in - 1` against exact per-row grammar bitmasks:
    //     * If row `j` has a unique forced token `f_j >= 0` and `draft_toks[j] != f_j`,
    //       overwrites `draft_toks[j] = f_j` and extends any immediately consecutive forced
    //       tokens up to `max_k` (replacing stale downstream drafts conditioned on the wrong token).
    //     * If row `j` marks `draft_toks[j]` illegal (`P_target == 0`), truncates at `j` so zero
    //       verify rows are wasted on guaranteed rejections.
    //   - If all `0 .. k_in - 1` are legal and unchanged, greedily appends any trailing forced
    //     tokens at `k_in .. max_k - 1`.
    // Returns the updated draft length in `[0 .. max_k]`.
    int snap_and_extend_draft_chain(
        int32_t* draft_toks,
        int k_in,
        int max_k,
        int32_t vocab_size = ds41::kVocabSize
    ) const noexcept {
        if (!active() || !draft_toks || max_k <= 0 || vocab_size <= 0) return std::max(0, std::min(k_in, max_k));
        const int k_cur = std::max(0, std::min(k_in, max_k));
        const uint32_t words = vocab_words(vocab_size);
        if (words == 0u) return k_cur;
        try {
            std::vector<uint32_t> scratch_masks(
                static_cast<size_t>(max_k + 1) * static_cast<size_t>(words), 0u);
            std::vector<uint8_t> scratch_active(static_cast<size_t>(max_k + 1), 0u);
            if (!build_verify_masks(
                    k_cur > 0 ? draft_toks : nullptr,
                    static_cast<size_t>(k_cur),
                    words,
                    scratch_masks.data(),
                    scratch_active.data())) {
                return k_cur;
            }
            int out_len = k_cur;
            bool snapped = false;
            for (int j = 0; j < k_cur; ++j) {
                if (scratch_active[static_cast<size_t>(j)] == 0u) continue;
                const uint32_t* row_j = scratch_masks.data() + static_cast<size_t>(j) * static_cast<size_t>(words);
                const int32_t forced = find_single_forced_token(row_j, vocab_size);
                if (forced >= 0) {
                    if (draft_toks[j] != forced) {
                        draft_toks[j] = forced;
                        out_len = j + 1;
                        snapped = true;
                        break;
                    }
                    continue;
                }
                if (!bit_allowed(row_j, words, draft_toks[j])) {
                    return j;
                }
            }
            // Append consecutive forced tokens from `out_len` up to `max_k`.
            if (!snapped && out_len < max_k && scratch_active[static_cast<size_t>(out_len)] != 0u) {
                const uint32_t* row_end = scratch_masks.data() + static_cast<size_t>(out_len) * static_cast<size_t>(words);
                const int32_t f = find_single_forced_token(row_end, vocab_size);
                if (f >= 0) {
                    draft_toks[out_len++] = f;
                    snapped = true; // enter continuation loop below
                }
            }
            if (snapped) {
                while (out_len < max_k) {
                    if (!build_verify_masks(
                            draft_toks,
                            static_cast<size_t>(out_len),
                            words,
                            scratch_masks.data(),
                            scratch_active.data())) {
                        break;
                    }
                    if (scratch_active[static_cast<size_t>(out_len)] == 0u) break;
                    const uint32_t* row_n = scratch_masks.data() + static_cast<size_t>(out_len) * static_cast<size_t>(words);
                    const int32_t f = find_single_forced_token(row_n, vocab_size);
                    if (f < 0) break;
                    draft_toks[out_len++] = f;
                }
            }
            return out_len;
        } catch (...) {
            return k_cur;
        }
    }

private:
    ds41_grammar_hooks_t hooks_{};
};

// Flat host-staged per-row bitmask batch `[num_rows x vocab_words]` with compact TP4 wire packing
// (only rows with `row_active[r] != 0` are serialized on the wire).
struct StagedGrammarMasks {
    int32_t               num_rows    = 0;
    uint32_t              v_words     = 0u;
    std::vector<uint8_t>  row_active;
    std::vector<uint32_t> masks;

    void clear() noexcept {
        num_rows = 0;
        v_words  = 0u;
        row_active.clear();
        masks.clear();
    }

    void reset(int32_t rows, uint32_t words) {
        num_rows = rows;
        v_words  = words;
        row_active.assign(static_cast<size_t>(std::max(0, rows)), 0u);
        masks.assign(static_cast<size_t>(std::max(0, rows)) * static_cast<size_t>(words), 0u);
    }

    bool any_active() const noexcept {
        for (uint8_t f : row_active) {
            if (f != 0u) return true;
        }
        return false;
    }

    int32_t active_row_count() const noexcept {
        int32_t cnt = 0;
        for (uint8_t f : row_active) {
            if (f != 0u) ++cnt;
        }
        return cnt;
    }

    uint32_t* row_ptr(int32_t row) noexcept {
        return masks.data() + static_cast<size_t>(row) * static_cast<size_t>(v_words);
    }

    const uint32_t* row_ptr(int32_t row) const noexcept {
        return masks.data() + static_cast<size_t>(row) * static_cast<size_t>(v_words);
    }

    // Wire layout for CMD_GRAMMAR_MASK:
    //   [row_active: num_rows bytes]
    //   [active_row_masks: active_row_count() * v_words * sizeof(uint32_t) bytes]
    // Header (`StepCmdHeader`) carries `count = num_rows`, `flags = v_words`.
    size_t packed_wire_bytes() const noexcept {
        return static_cast<size_t>(num_rows) +
               static_cast<size_t>(active_row_count()) * static_cast<size_t>(v_words) * sizeof(uint32_t);
    }

    void pack_wire_payload(uint8_t* dst) const noexcept {
        if (num_rows <= 0) return;
        std::memcpy(dst, row_active.data(), static_cast<size_t>(num_rows));
        dst += static_cast<size_t>(num_rows);
        const size_t row_bytes = static_cast<size_t>(v_words) * sizeof(uint32_t);
        for (int32_t r = 0; r < num_rows; ++r) {
            if (row_active[static_cast<size_t>(r)] != 0u) {
                std::memcpy(dst, row_ptr(r), row_bytes);
                dst += row_bytes;
            }
        }
    }

    bool unpack_wire_payload(int32_t rows, uint32_t words, const uint8_t* src, size_t len) {
        if (rows <= 0 || words == 0u || !src) return false;
        if (len < static_cast<size_t>(rows)) return false;
        reset(rows, words);
        std::memcpy(row_active.data(), src, static_cast<size_t>(rows));
        size_t off = static_cast<size_t>(rows);
        const size_t row_bytes = static_cast<size_t>(words) * sizeof(uint32_t);
        for (int32_t r = 0; r < rows; ++r) {
            if (row_active[static_cast<size_t>(r)] != 0u) {
                if (off + row_bytes > len) return false;
                std::memcpy(row_ptr(r), src + off, row_bytes);
                off += row_bytes;
            }
        }
        return off == len;
    }
};

// Restricts `staged` row `row_idx` to singleton token `tok_id` for one-shot rank-0 thinking
// reserve closure (`</think>`).
// Returns `true` if the row was masked to singleton `tok_id`, or `false` if an existing active
// grammar row already forbade `tok_id` (e.g. grammar already armed in JSON schema) so the
// existing grammar mask is left untouched and no empty mask is ever created.
inline bool apply_singleton_token_mask_row(
    StagedGrammarMasks& staged,
    size_t row_idx,
    uint32_t vocab_words_cnt,
    int32_t tok_id,
    bool has_existing_grammar_row
) noexcept {
    if (tok_id < 0 || vocab_words_cnt == 0u ||
        row_idx >= staged.row_active.size() ||
        staged.v_words != vocab_words_cnt ||
        staged.masks.size() < (row_idx + 1u) * static_cast<size_t>(vocab_words_cnt)) {
        return false;
    }
    const uint32_t word = static_cast<uint32_t>(tok_id) >> 5u;
    const uint32_t bit  = 1u << (static_cast<uint32_t>(tok_id) & 31u);
    if (word >= vocab_words_cnt) {
        return false;
    }
    uint32_t* const row_ptr = staged.row_ptr(static_cast<int32_t>(row_idx));
    if (has_existing_grammar_row && staged.row_active[row_idx] != 0u) {
        if ((row_ptr[word] & bit) == 0u) {
            return false;
        }
    }
    std::memset(row_ptr, 0, static_cast<size_t>(vocab_words_cnt) * sizeof(uint32_t));
    row_ptr[word] = bit;
    staged.row_active[row_idx] = 1u;
    return true;
}

// Exact host FP64 Philox4x32 Gumbel-Max / greedy sampler matching `rt_lm_head_local_argmax_kernel`
// bit-for-bit across both single-rank (W=1) and vocab-sharded TP4 (W=4) reductions.
struct MaskedArgmaxResult {
    double  score      = -1e300;
    int32_t token_id   = 0;
    bool    has_valid  = false;
    bool    faulted    = false;
};

inline MaskedArgmaxResult sample_masked_shard_exact(
    const float* local_logits,
    int32_t v_local,
    int32_t vocab_offset,
    uint64_t seq_pos,
    const ds41::SampleParams& params,
    const uint32_t* row_mask,
    uint32_t words
) noexcept {
    MaskedArgmaxResult res{};
    res.score    = -1e300;
    res.token_id = vocab_offset;
    if (!local_logits || v_local <= 0) return res;

    const bool greedy = (!std::isfinite(params.temperature) || params.temperature <= 0.0f);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(params.temperature));
    bool bad = false;

    for (int32_t v = 0; v < v_local; ++v) {
        const float lv = local_logits[v];
        if (!std::isfinite(lv)) {
            bad = true;
            continue;
        }
        const int32_t gid = vocab_offset + v;
        if (!bit_allowed(row_mask, words, gid)) continue;
        const double l = static_cast<double>(lv);
        const double sc = greedy
            ? l
            : std::fma(l, inv_t, ds41::Philox4x32::gumbel_f64(params.seed, seq_pos, static_cast<uint32_t>(gid)));
        if (!res.has_valid || sc > res.score || (sc == res.score && gid < res.token_id)) {
            res.score     = sc;
            res.token_id  = gid;
            res.has_valid = true;
        }
    }
    if (bad) {
        res.score   = ds41::numeric_guard::fault_score();
        res.faulted = true;
    }
    return res;
}

inline MaskedArgmaxResult reduce_masked_shards_exact(
    const MaskedArgmaxResult* shards,
    int world_size
) noexcept {
    if (!shards || world_size <= 0) return MaskedArgmaxResult{};
    MaskedArgmaxResult best = shards[0];
    for (int r = 1; r < world_size; ++r) {
        const auto& cand = shards[r];
        if (cand.score > best.score || (cand.score == best.score && cand.token_id < best.token_id)) {
            best = cand;
        }
        best.has_valid = best.has_valid || cand.has_valid;
        best.faulted   = best.faulted || cand.faulted;
    }
    if (ds41::numeric_guard::score_faulted(best.score)) {
        best.faulted = true;
    }
    return best;
}

inline MaskedArgmaxResult sample_masked_token_exact(
    const float* logits,
    int32_t vocab_size,
    uint64_t seq_pos,
    const ds41::SampleParams& params,
    const uint32_t* row_mask,
    uint32_t words,
    int world_size = 1
) noexcept {
    if (world_size <= 1 || world_size > ds41::kWorldSize || vocab_size < world_size || (vocab_size % world_size) != 0) {
        auto r = sample_masked_shard_exact(logits, vocab_size, 0, seq_pos, params, row_mask, words);
        if (ds41::numeric_guard::score_faulted(r.score)) r.faulted = true;
        return r;
    }
    const int32_t v_local = vocab_size / world_size;
    MaskedArgmaxResult shards[ds41::kWorldSize]{};
    for (int r = 0; r < world_size; ++r) {
        const int32_t off = r * v_local;
        shards[r] = sample_masked_shard_exact(
            logits + off, v_local, off, seq_pos, params, row_mask, words);
    }
    return reduce_masked_shards_exact(shards, world_size);
}

// Reference speculative verify step with per-row grammar masks + exact rollback on rejection.
// Given a logits oracle `logits_fn(history_prefix, out_logits)` that computes exact target logits
// for any prefix (so row i evaluates `prefix + [drafts[0..i-1]]`), compares:
//   - Row 0..K masked target tokens against `drafts[0..K-1]`,
//   - Emits `drafts[0..a-1]` plus bonus/correction token `target[a]`,
//   - Advances `grammar` ONLY on actually emitted tokens (stopping immediately on completion/EOS/max_tokens),
//   - Never advances `grammar` on rejected drafts or trailing tokens past completion.
struct SpecVerifyStepOutcome {
    std::vector<int32_t> emitted;
    int32_t              accepted_drafts = 0;
    bool                 finished        = false;
    uint8_t              finish_reason   = 0u; // 0=none, 1=eos/complete, 2=length, 4=fault
};

template <typename LogitsFn>
inline SpecVerifyStepOutcome run_spec_verify_step_reference(
    const GrammarController& grammar,
    const std::vector<int32_t>& committed_prefix,
    const std::vector<int32_t>& drafts,
    int32_t vocab_size,
    const ds41::SampleParams& sp,
    int32_t remaining_budget,
    int32_t eos_token_id,
    int world_size,
    LogitsFn&& logits_fn
) {
    SpecVerifyStepOutcome out{};
    if (remaining_budget <= 0) {
        out.finished = true;
        out.finish_reason = 2u;
        return out;
    }
    const int32_t k = static_cast<int32_t>(drafts.size());
    const int32_t m = k + 1;
    const uint32_t words = vocab_words(vocab_size);

    StagedGrammarMasks staged;
    staged.reset(m, words);
    if (grammar.active()) {
        if (!grammar.build_verify_masks(
                k > 0 ? drafts.data() : nullptr, static_cast<size_t>(k), words,
                staged.masks.data(), staged.row_active.data())) {
            out.finished = true;
            out.finish_reason = ds41::numeric_guard::kFinishReasonFault;
            return out;
        }
    }

    std::vector<int32_t> target_toks(static_cast<size_t>(m), eos_token_id);
    std::vector<bool>    row_faulted(static_cast<size_t>(m), false);
    std::vector<float>   row_logits(static_cast<size_t>(vocab_size), 0.0f);
    std::vector<int32_t> seq = committed_prefix;
    // Production `forward_tokens` samples row `r` at anchor position `committed_prefix.size() - 1 + r`.
    const uint64_t base_pos = committed_prefix.empty()
        ? 0ULL
        : static_cast<uint64_t>(committed_prefix.size() - 1u);

    for (int32_t r = 0; r < m; ++r) {
        if (r > 0) seq.push_back(drafts[static_cast<size_t>(r - 1)]);
        logits_fn(seq, row_logits);
        const uint32_t* mask_ptr = (staged.row_active[static_cast<size_t>(r)] != 0u) ? staged.row_ptr(r) : nullptr;
        const auto sampled = sample_masked_token_exact(
            row_logits.data(), vocab_size, base_pos + static_cast<uint64_t>(r), sp, mask_ptr, words, world_size);
        target_toks[static_cast<size_t>(r)] = sampled.token_id;
        row_faulted[static_cast<size_t>(r)] = sampled.faulted;
    }

    int32_t a = 0;
    while (a < k && !row_faulted[static_cast<size_t>(a)] && target_toks[static_cast<size_t>(a)] == drafts[static_cast<size_t>(a)]) {
        ++a;
    }

    int32_t emitted_cnt = 0;
    for (int32_t j = 0; j <= a; ++j) {
        if (row_faulted[static_cast<size_t>(j)]) {
            out.finished = true;
            out.finish_reason = ds41::numeric_guard::kFinishReasonFault;
            break;
        }
        const int32_t tok = target_toks[static_cast<size_t>(j)];
        int32_t g_rc = kAdvanceContinue;
        if (grammar.active()) {
            g_rc = grammar.advance_committed(&tok, 1u);
        }
        if (g_rc == kAdvanceDeadEnd) {
            out.finished = true;
            out.finish_reason = ds41::numeric_guard::kFinishReasonFault;
            break;
        }
        out.emitted.push_back(tok);
        ++emitted_cnt;
        if (j < a) out.accepted_drafts++;
        if (tok == eos_token_id || g_rc == kAdvanceComplete) {
            out.finished = true;
            out.finish_reason = 1u;
            break;
        }
        if (emitted_cnt >= remaining_budget) {
            out.finished = true;
            out.finish_reason = 2u;
            break;
        }
    }
    return out;
}

} // namespace ds41::grammar
