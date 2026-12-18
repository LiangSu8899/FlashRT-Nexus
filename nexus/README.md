# nexus/ — L2: the framework (scenario-free machinery)

Reusable machinery above the model-runtime face. Nothing in here knows
a model name, a modality beyond its configured ports, or a deployment
scenario — that knowledge belongs in `scenarios/` (assemblies) or in
producers.

- `schedulers/` — stage-DAG runners and scheduling primitives
  (fire/query/sync, masks, period/phase tables).
- `state/` — policy stores over backend mechanisms (graph-cache
  budget, capsule stores).
- `modes/` — interaction state machines between a scheduler and an
  application; one directory per mode. Contract:
  `docs/modes.md`; index: `modes/README.md`.

## Optional branch admission

[`admit_branch`](schedulers/branch_admission.h) lets a C++ host skip optional
work when a producer reports too little resident prefix or too few blocks.
Use a fresh generation for each parent state or candidate change. Sample and
check on the same monotonic tick grid. The age limit is inclusive.

For example, with both stages already prepared and their state held, stage 0
always runs and stage 1 is optional.

```cpp
auto decision = nexus::admit_branch(request, sample, tick);
return runner.run_mask(decision == nexus::BranchDecision::kAdmit ? 0b11 : 0b01);
```

The producer sets the block units, verifies prefix matches and accounts
for exclusive handoff blocks separately from free space.
Report zero handoff blocks unless they can be released for this allocation.
The check acquires nothing. If state can change after sampling, the producer
must revalidate and acquire it before dispatch or skip the optional stage.
Keep acquired state alive until completion and release it on every exit path.

[The stub test](../tests/test_branch_admission.cpp) drives a real stage mask
with a miss, an exact fit and an expired sample.
