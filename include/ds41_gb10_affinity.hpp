#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#if defined(__linux__)
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace ds41::gb10 {

// The L1 and (optionally) L14 prefetchers poll the draft mailbox while
// the ring proxy waits for RSAG helpers. Never pin a helper to either CPU.
inline constexpr int engram_prefetch_cpu(int layer_index) noexcept {
    return 7 + layer_index;
}

inline constexpr int default_proxy_cpu(int step_cpu) noexcept {
    return step_cpu == 6 ? 5 : 6;
}

// Keep the caller's affinity mask. A missing entry means the requested
// pool cannot be isolated, so the proxy should reduce the quarter itself.
template <class Allowed>
inline std::array<int, 3> rsag_helper_cpus(std::size_t step_cpu, int proxy_cpu,
                                           Allowed allowed) noexcept {
    std::array<int, 3> cpus{-1, -1, -1};
    std::size_t found = 0;
    for (int cpu : {5, 6, 7, 8, 9, 15, 16, 17, 18, 19}) {
        if (cpu == engram_prefetch_cpu(0) || cpu == engram_prefetch_cpu(1) ||
            cpu == proxy_cpu || static_cast<std::size_t>(cpu) == step_cpu || !allowed(cpu)) continue;
        cpus[found++] = cpu;
        if (found == cpus.size()) break;
    }
    return cpus;
}

// Pin minimum scheduler utilization (uclamp_min) on Grace ARMv9 (EAS + schedutil)
// without changing SCHED_OTHER/SCHED_FIFO policy. Fail-open if unsupported/EPERM.
inline int apply_thread_uclamp_min() noexcept {
#if defined(__linux__) && defined(SYS_sched_setattr)
    static const uint32_t util_min = []() noexcept -> uint32_t {
        const char* e = std::getenv("DS41_UCLAMP_MIN");
        if (!e || !*e) return 0u;
        const long v = std::strtol(e, nullptr, 10);
        if (v <= 0) return 0u;
        return static_cast<uint32_t>(v > 1024 ? 1024 : v);
    }();
    if (util_min == 0u) return 0;
    struct SchedAttr {
        uint32_t size;
        uint32_t sched_policy;
        uint64_t sched_flags;
        int32_t  sched_nice;
        uint32_t sched_priority;
        uint64_t sched_runtime;
        uint64_t sched_deadline;
        uint64_t sched_period;
        uint32_t sched_util_min;
        uint32_t sched_util_max;
    };
    static_assert(sizeof(SchedAttr) == 56, "Linux sched_attr ABI size must be 56 bytes");
    SchedAttr attr{};
    attr.size = static_cast<uint32_t>(sizeof(SchedAttr));
    // SCHED_FLAG_KEEP_POLICY (0x08) | SCHED_FLAG_KEEP_PARAMS (0x10) | SCHED_FLAG_UTIL_CLAMP_MIN (0x20)
    attr.sched_flags = 0x08ull | 0x10ull | 0x20ull;
    attr.sched_util_min = util_min;
    return (::syscall(SYS_sched_setattr, static_cast<pid_t>(0), &attr, 0u) == 0) ? 0 : -1;
#else
    return 0;
#endif
}

// Reset uclamp_min=0 on child bulk worker threads so they do not inherit uclamp_min=1024
// from the latency-critical step thread and herd onto X925 P-cores.
inline int reset_thread_uclamp_min() noexcept {
#if defined(__linux__) && defined(SYS_sched_setattr)
    struct SchedAttr {
        uint32_t size;
        uint32_t sched_policy;
        uint64_t sched_flags;
        int32_t  sched_nice;
        uint32_t sched_priority;
        uint64_t sched_runtime;
        uint64_t sched_deadline;
        uint64_t sched_period;
        uint32_t sched_util_min;
        uint32_t sched_util_max;
    };
    static_assert(sizeof(SchedAttr) == 56, "Linux sched_attr ABI size must be 56 bytes");
    SchedAttr attr{};
    attr.size = static_cast<uint32_t>(sizeof(SchedAttr));
    attr.sched_flags = 0x08ull | 0x10ull | 0x20ull;
    attr.sched_util_min = 0u;
    return (::syscall(SYS_sched_setattr, static_cast<pid_t>(0), &attr, 0u) == 0) ? 0 : -1;
#else
    return 0;
#endif
}

// Eliminate default 50us Linux timer slack on latency-critical RT/collective threads.
inline void apply_thread_timerslack_1ns() noexcept {
#if defined(__linux__) && defined(PR_SET_TIMERSLACK)
    (void)::prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
#endif
}

} // namespace ds41::gb10
