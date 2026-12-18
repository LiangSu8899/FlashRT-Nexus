// Private bridge for the LIBERO scenario. No changes to the capsule ABI.
#include <cstdint>
#include "nexus/schedulers/branch_admission.h"

extern "C" int rua_admit(uint64_t session, uint64_t generation,
                         uint64_t observed_session, uint64_t observed_generation,
                         uint64_t now_ms, uint64_t sampled_ms,
                         uint64_t hit, uint64_t free, uint64_t refundable,
                         uint64_t required) noexcept {
    const nexus::BranchRequest request{session, generation, 6999, 7600, required, 2};
    const nexus::BranchResidency sample{observed_session, observed_generation,
                                        sampled_ms, hit, free, refundable};
    return nexus::admit_branch(request, sample, now_ms) == nexus::BranchDecision::kAdmit;
}
