#include "nexus/schedulers/branch_admission.h"
#include "nexus/schedulers/stage_dag.h"
#include "stub_backend.h"

#include <cstdio>

using nexus::BranchDecision;
using nexus::BranchRequest;
using nexus::BranchResidency;
using nexus::admit_branch;

/* A two-tick-old sample, an exact prefix match and an exact capacity fit. */
static constexpr BranchRequest request{1, 7, 2, 32, 5, 2};
static constexpr BranchResidency sample{1, 7, 8, 32, 6, 1};

static_assert(admit_branch(request, sample, 10) == BranchDecision::kAdmit);
static_assert(admit_branch({}, {}, 0) == BranchDecision::kInvalid);
static_assert(admit_branch(request, {2, 7, 8, 32, 7}, 10) == BranchDecision::kWrongBranch);
static_assert(admit_branch(request, {1, 6, 8, 32, 7}, 10) == BranchDecision::kWrongBranch);
static_assert(admit_branch(request, sample, 7) == BranchDecision::kStale);
static_assert(admit_branch(request, sample, 11) == BranchDecision::kStale);
static_assert(admit_branch({1, 7}, sample, 8) == BranchDecision::kAdmit);
static_assert(admit_branch({1, 7}, sample, 9) == BranchDecision::kStale);
static_assert(admit_branch(request, {1, 7, 8, 31, 7}, 10) == BranchDecision::kPrefixMiss);
static_assert(admit_branch({1, 7, 2, 0}, sample, 10) == BranchDecision::kInvalid);
static_assert(admit_branch(request, {1, 7, 8, 32, 6}, 10) ==
              BranchDecision::kInsufficientCapacity);
static_assert(admit_branch(request, {1, 7, 8, 32, 1}, 10) ==
              BranchDecision::kInsufficientCapacity);
static_assert(admit_branch(request, {1, 7, 8, 32, UINT64_MAX, 1}, 10) ==
              BranchDecision::kInvalid);
static_assert(admit_branch({1, 7, 2, 1, UINT64_MAX, 1}, sample, 10) ==
              BranchDecision::kInsufficientCapacity);

static void increment(void* user) {
    ++*static_cast<int*>(user);
}

int main() {
    cap_backend backend{};
    stub_backend_init(&backend, 1);
    cap_ctx ctx = cap_ctx_create(&backend);
    int main_runs = 0, branch_runs = 0;
    cap_model_stage stages[2]{};
    stages[0].graph = stub_graph_make(increment, &main_runs);
    stages[1].graph = stub_graph_make(increment, &branch_runs);
    cap_stage schedule[] = {
        {stages[0].graph, 0, 0, 0, 1, 1, CAP_EVERY},
        {stages[1].graph, 0, 0, 0, 1, 1, CAP_EVERY},
    };
    cap_model_runtime model{};
    model.backend = &backend;
    model.stages = stages;
    model.n_stages = 2;
    model.schedule = {schedule, 2, nullptr, 0};

    bool ok;
    {
        nexus::StageDagRunner runner(ctx, &model);
        /* The stub holds both stages for this entire scope. Only stage 1
         * is optional. A stale sample must never skip or repeat stage 0. */
        auto tick = [&](const BranchResidency& hint, uint64_t now) {
            const bool allow = admit_branch(request, hint, now) == BranchDecision::kAdmit;
            return runner.run_mask(allow ? 0b11 : 0b01) == CAP_OK;
        };
        ok = runner.ok() &&
             tick({1, 7, 8, 0, 7}, 8) && main_runs == 1 && branch_runs == 0 &&
             tick(sample, 10) && main_runs == 2 && branch_runs == 1 &&
             tick(sample, 11) && main_runs == 3 && branch_runs == 1;
    }
    stub_graph_free(stages[1].graph);
    stub_graph_free(stages[0].graph);
    cap_ctx_destroy(ctx);
    stub_backend_fini(&backend);
    if (!ok) std::fprintf(stderr, "Unexpected main or speculative stage dispatch\n");
    return ok ? 0 : 1;
}
