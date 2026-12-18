/* Optional speculative work, evaluated on the host's monotonic tick grid. */
#ifndef NEXUS_SCHEDULERS_BRANCH_ADMISSION_H
#define NEXUS_SCHEDULERS_BRANCH_ADMISSION_H

#include <cstdint>

namespace nexus {

/* Use a nonzero session ID. Change generation whenever the parent state
 * or candidate prefix changes. Never reuse a pair while samples can arrive. */
struct BranchRequest {
    uint64_t session_id = 0;
    uint64_t generation = 0;
    uint64_t max_age_ticks = 0;  /* zero accepts the current tick only */
    uint64_t min_prefix_tokens = 1;
    uint64_t required_blocks = 0;  /* incremental cost after reuse */
    uint64_t reserve_blocks = 0;   /* keep available for the main path */
};

struct BranchResidency {
    uint64_t session_id = 0;
    uint64_t generation = 0;
    uint64_t sampled_tick = 0;
    uint64_t matched_tokens = 0;  /* producer-verified resident prefix */
    uint64_t free_blocks = 0;
    /* Additional blocks exclusively held for this handoff that the
     * producer can release before allocation. Exclude all free blocks. */
    uint64_t handoff_blocks = 0;
};

enum class BranchDecision {
    kInvalid,
    kWrongBranch,
    kStale,
    kPrefixMiss,
    kInsufficientCapacity,
    kAdmit,
};

/* Advisory only. The producer still revalidates and acquires the actual
 * state before use. This check neither reserves blocks nor starts work. */
[[nodiscard]] constexpr BranchDecision admit_branch(
        const BranchRequest& request, const BranchResidency& sample,
        uint64_t now_tick) noexcept {
    if (!request.session_id || !request.min_prefix_tokens ||
        sample.free_blocks > UINT64_MAX - sample.handoff_blocks)
        return BranchDecision::kInvalid;
    if (request.session_id != sample.session_id ||
        request.generation != sample.generation)
        return BranchDecision::kWrongBranch;
    if (sample.sampled_tick > now_tick ||
        now_tick - sample.sampled_tick > request.max_age_ticks)
        return BranchDecision::kStale;
    if (sample.matched_tokens < request.min_prefix_tokens)
        return BranchDecision::kPrefixMiss;
    const uint64_t available = sample.free_blocks + sample.handoff_blocks;
    if (available < request.reserve_blocks ||
        available - request.reserve_blocks < request.required_blocks)
        return BranchDecision::kInsufficientCapacity;
    return BranchDecision::kAdmit;
}

}  // namespace nexus

#endif  /* NEXUS_SCHEDULERS_BRANCH_ADMISSION_H */
