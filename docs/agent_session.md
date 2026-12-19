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

1. Longest common prefix of the request keys with the resident keys (image tokens are keyed by a digest of the
   image's content: a picture sent again matches; a file rewritten in place with a new picture does not).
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
every capture point instead reads all weights once more per split (FRT_AGENT_SINGLE_SEGMENT=0 restores it). Both
pass the same accuracy checks within their noise.

Capture is a stream-ordered device copy into a staging slot, then an asynchronous copy to the pinned pool on a
non-blocking side stream (work on the legacy default stream would otherwise wait for it); restore is a
host-to-device copy in stream order. Nothing blocks the request.

## Fast-RUA example

`examples/fast_rua_agent/` serves Fast-RUA-27B on one RTX 5090 with FlashRT's native path (build, checkpoints,
numerics and measurements: `docs/fast_rua_rtx_sm120.md` in FlashRT):

```bash
PYTHONPATH=<FlashRT>:<Nexus>:<Nexus>/examples PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m fast_rua_agent.server --model <checkpoint> --drafter <drafter> \
  --draft-vocab <draft_vocab.pt> --drafter-fp4 --host 127.0.0.1 --port 8000
```

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | tools, non-streaming or SSE; `usage.prompt_tokens_details.cached_tokens` = reused rows, `usage.flashrt_timing` = render / vision / prefill / decode |
| `GET /v1/models`, `GET /health` | |
| `GET /v1/session` | `SessionStats` |

| Option / variable | Default | |
|---|---|---|
| `--max-seq`, `--prefill-chunk` | 16384, 1024 | resident capacity, rows per long-row prefill step |
| `--draft-vocab`, `--drafter-fp4` | full vocabulary, FP8 | drafter options (every token is the target's greedy choice; acceptance moves the cycle boundaries, which can flip near-ties) |
| `--served-name` | `rua` | the model name the harness asks for |
| `--no-warm` | off | skip the warm-up request (graph capture then lands on the first real request) |
| `FRT_AGENT_SINGLE_SEGMENT` | 1 | 0: split the prefill at every capture point |
| `FRT_AGENT_DUMP_DIR` | unset | save every request body there before it runs (`req_00001.json`, ...) |

Requests run one at a time. `examples/fast_rua_agent/replay.py` replays saved bodies in order against any
OpenAI-compatible server and times each one with one client, so this server and the official vLLM server are
measured the same way:

```bash
python examples/fast_rua_agent/replay.py <dump-dir> <out.jsonl> --url http://127.0.0.1:8000/v1 --model rua
```

## Adapting another model

- implement the port in the model's frontend (the four methods above) and expose `prepare` / `prefill(start,
  cuts, at_cut, cut_sink)` / `decode` / `respond` (`cut_sink` optional: without it, split at the cuts);
- keep chat rendering in the frontend: the session only sees keys, boundaries and positions;
- size the host pool (`host_slots`) for the expected number of live capsules x state bytes.

## Telemetry

`SessionStats`: requests, appended, restored, fresh, reused rows, captured, evicted. Per request the engine adds
render / vision / prefill / decode times and the admission kind.
