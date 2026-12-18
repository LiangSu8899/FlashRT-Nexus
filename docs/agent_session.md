# Agent sessions (resident prefix + capsules)

For agent workloads that resend the whole conversation every turn (tool calls, pictures) on models whose state
is not just a KV cache (DeltaNet / Mamba layers). Reference implementation: `flashrt_nexus/agent_session.py`;
example engine and OpenAI-compatible server: `examples/fast_rua_agent/`.

## Layers

| Layer | Knows | Does not know |
|---|---|---|
| `AgentModelPort` (implemented by the model frontend) | its state tensors, how to rewind positions | sessions, capsules |
| `CapsuleStore` | byte regions to freeze / restore, a pinned host pool | what the bytes mean |
| `PrefixSession` | token keys of the resident sequence, the capsules | kernels, graphs, chat templates |
| example agent (`FastRuaAgent`) | render -> admit -> prefill -> decode -> respond | kernel details |

The session never calls kernels; the model never decides what to keep.

## Model port

```python
class AgentModelPort(Protocol):
    def state_regions(self) -> Sequence[tuple[str, torch.Tensor]]   # everything a capsule must freeze
    def committed(self) -> int                                     # rows in the resident sequence
    def rewind(self, length: int, pos: int) -> None                # positional state after a restore
    def reset(self) -> None
```

`state_regions` returns fixed tensors (allocated once): recurrent states, convolution states, a drafter's ring.
KV caches indexed by row need no copy: a restore only rewinds the length. Regions must be multiples of 8 bytes.

## Admission

1. Longest common prefix of the request keys with the resident keys (image tokens are keyed by the image's hash,
   so a picture re-sent as another encoding of the same bytes still matches).
2. Resident sequence is a prefix of the request: append.
3. Else restore the latest capsule whose key digest matches the request's prefix of that length, free the
   capsules past it, rewind; no capsule: start fresh.

The last prompt row is always recomputed (its logits give the first token).

## Capture points

The engine passes the rows where later turns may diverge: the end of the shared system prompt (pinned: shared
across conversations), the start of each user message that holds a picture (harnesses drop old pictures) and the
prompt end. The capture at the prompt end is taken after the prefill (`at_cut`); the others are taken inside one
prefill segment: `PrefixSession.cut_sink(keys, row, pos)` hands out a staging buffer as views shaped like the state
regions, the frontend fills them in stream order while it computes (the recurrent layers commit in pieces split at
the row and copy their state out; positional KV needs nothing) and calls `sink.commit()`. Splitting the prefill at
every capture point instead reads all weights once more per split. The example agent still splits by default
(FRT_AGENT_SINGLE_SEGMENT=1 for one segment): its NVFP4 activations share one scale per GEMM call, and one segment
mixed the segments' rows under it (teacher-forced KL 0.0028 -> 0.0029, top-1 98.85% -> 98.53%).

Capture is a stream-ordered device copy into a staging slot, then an asynchronous copy to the pinned pool on a
non-blocking side stream (work on the legacy default stream would otherwise wait for it); restore is a
host-to-device copy in stream order. Nothing blocks the request.

## Adapting another model

- implement the port in the model's frontend (the four methods above) and expose `prepare` / `prefill(start,
  cuts, at_cut, cut_sink)` / `decode` / `respond` (`cut_sink` optional: without it, split at the cuts);
- keep chat rendering in the frontend: the session only sees keys, boundaries and positions;
- size the host pool (`host_slots`) for the expected number of live capsules x state bytes.

## Telemetry

`SessionStats`: requests, appended, restored, fresh, reused rows, captured, evicted. Per request the engine adds
render / vision / prefill / decode times and the admission kind.
