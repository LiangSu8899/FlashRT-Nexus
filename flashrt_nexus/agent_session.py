"""Resident-prefix session for agent workloads (multi-turn chat with tools and images), reference implementation.

An agent conversation is re-sent in full every turn, but only its tail is new. A model with recurrent state
(DeltaNet / Mamba layers) cannot resume from an arbitrary prefix: its state exists only at the rows where it was
captured. The session therefore keeps the model's resident sequence and a set of capsules — the model's state
regions frozen at committed boundaries — and admits each request by

  1. the longest common prefix (LCP) of the request's keys with the resident keys;
  2. if the resident sequence itself is a prefix of the request: append (nothing to restore);
  3. else restore the latest capsule at or before the LCP and prefill from there;

and captures new capsules at the boundaries the request marks (message starts, prompt end), where later turns
may diverge (the harness drops old pictures; replies are re-rendered).

The model is reached through a narrow port (``AgentModelPort``); the session never sees kernels or graphs.
Capsules live in a two-tier store: a GPU staging copy taken in stream order (fast), then an asynchronous copy to a
pinned host pool; restores copy host -> device in stream order. Mode contract (docs/modes.md): sized at
construction, non-blocking, telemetry as counters. A C++ mode over the capsule core is the production form; this
module fixes the semantics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np
import torch


def _nonblocking_stream(dev: torch.device) -> torch.cuda.Stream:
    """A CUDA stream created with CU_STREAM_NON_BLOCKING (no implicit ordering with the legacy default stream).
    torch's pooled streams are blocking."""
    import ctypes
    with torch.cuda.device(dev):
        torch.cuda.current_stream().synchronize()   # the primary context is current on this thread
        cu = ctypes.CDLL("libcuda.so.1")
        h = ctypes.c_void_p()
        if cu.cuStreamCreate(ctypes.byref(h), ctypes.c_uint(1)) != 0:
            return torch.cuda.Stream(device=dev)
        return torch.cuda.ExternalStream(h.value, device=dev)


class AgentModelPort(Protocol):
    """What the session needs from a model with a resident sequence."""

    def state_regions(self) -> Sequence[tuple[str, torch.Tensor]]: ...   # frozen by a capsule
    def committed(self) -> int: ...                                      # rows in the resident sequence
    def rewind(self, length: int, pos: int) -> None: ...                 # positional state after a restore
    def reset(self) -> None: ...


def prefix_digest(keys: np.ndarray, length: int) -> bytes:
    import hashlib
    return hashlib.blake2b(np.ascontiguousarray(keys[:length], dtype=np.int64).tobytes(), digest_size=16).digest()


@dataclass
class Capsule:
    length: int          # committed rows when captured
    pos: int             # rotary position of the next row
    slot: int            # host pool slot
    digest: bytes        # hash of the key prefix it holds
    pinned: bool = False  # never evicted (e.g. the shared system prompt)
    ready: torch.cuda.Event | None = None


@dataclass
class SessionStats:
    requests: int = 0
    appended: int = 0       # admitted by appending to the resident sequence
    restored: int = 0       # admitted by restoring a capsule
    fresh: int = 0          # admitted from an empty state
    reused_rows: int = 0
    prefilled_rows: int = 0
    captured: int = 0
    evicted: int = 0


class CapsuleStore:
    """Two-tier store of state-region copies: GPU staging -> pinned host slots (pool sized at construction)."""

    def __init__(self, regions: Sequence[tuple[str, torch.Tensor]], host_slots: int = 24, staging: int = 3):
        self.regions = list(regions)
        for name, t in self.regions:
            if (t.numel() * t.element_size()) % 8 or not t.is_contiguous():
                raise ValueError(f"capsule region {name}: contiguous and a multiple of 8 bytes")
        self.nwords = sum(t.numel() * t.element_size() // 8 for _, t in self.regions)
        self.nbytes = self.nwords * 8
        dev = self.regions[0][1].device
        self.staging = [torch.empty(self.nwords, dtype=torch.int64, device=dev) for _ in range(staging)]
        self.staging_free = [torch.cuda.Event() for _ in range(staging)]
        for e in self.staging_free:
            e.record()
        # the pinned host pool is allocated up front: a lazy pinned allocation stalls the request that needs it
        self.host = [torch.empty(self.nwords, dtype=torch.int64, pin_memory=True) for _ in range(host_slots)]
        self.free = list(range(host_slots))
        # the host copies run on a non-blocking stream: work on the legacy default stream (the model's, unless the
        # caller picks another) would otherwise wait for every ~10 ms state transfer before it starts
        self.side = _nonblocking_stream(dev)
        self._next = 0

    def _flat(self):
        return [t.view(-1).view(torch.int64) for _, t in self.regions]

    def stage(self) -> tuple[int, dict]:
        """A staging buffer for the model to fill in stream order (a capture taken inside a computation):
        (k, {region name: view shaped like the region}). Hand it to finish(k) once filled."""
        k = self._next
        self._next = (self._next + 1) % len(self.staging)
        torch.cuda.current_stream().wait_event(self.staging_free[k])
        st, views, off = self.staging[k], {}, 0
        for name, t in self.regions:
            n = t.numel() * t.element_size() // 8
            views[name] = st[off:off + n].view(t.dtype).view(t.shape)
            off += n
        return k, views

    def finish(self, k: int) -> tuple[int, torch.cuda.Event] | None:
        """After staging buffer k is filled (stream order): a host slot and the asynchronous copy into it."""
        if not self.free:
            return None
        slot = self.free.pop(0)
        staged = torch.cuda.Event()
        staged.record(torch.cuda.current_stream())
        self.side.wait_event(staged)
        with torch.cuda.stream(self.side):
            self.host[slot].copy_(self.staging[k], non_blocking=True)
            done = torch.cuda.Event()
            done.record(self.side)
        self.staging_free[k] = done
        return slot, done

    def capture(self) -> tuple[int, torch.cuda.Event] | None:
        """Freeze the regions (stream-ordered on the current stream); returns (slot, ready event)."""
        if not self.free:
            return None
        k, views = self.stage()
        for name, t in self.regions:
            views[name].copy_(t, non_blocking=True)
        return self.finish(k)

    def restore(self, slot: int, ready: torch.cuda.Event | None):
        """Copy a capsule back into the live regions, stream-ordered on the current stream."""
        cur = torch.cuda.current_stream()
        if ready is not None:
            cur.wait_event(ready)
        src = self.host[slot]
        off = 0
        for f in self._flat():
            f.copy_(src[off:off + f.numel()], non_blocking=True)
            off += f.numel()

    def release(self, slot: int):
        self.free.append(slot)


@dataclass
class CutSink:
    """Staging views of one capture inside a computation (see PrefixSession.cut_sink)."""
    views: dict
    commit: object


@dataclass
class Admission:
    start: int            # first row to prefill
    lcp: int
    how: str              # "append" | "restore" | "fresh"


class PrefixSession:
    """Resident-prefix admission over capsules for one model port (one conversation at a time)."""

    def __init__(self, model: AgentModelPort, host_slots: int = 24, min_gap: int = 64):
        self.model = model
        self.store = CapsuleStore(model.state_regions(), host_slots=host_slots)
        self.keys = np.zeros(0, dtype=np.int64)     # resident sequence keys (committed rows)
        self.capsules: list[Capsule] = []            # ascending length
        self.min_gap = min_gap
        self.stats = SessionStats()

    def reset(self):
        """Forget the resident sequence and every capsule (pinned ones too); counters start over."""
        for c in self.capsules:
            self.store.release(c.slot)
        self.capsules = []
        self.keys = self.keys[:0]
        self.model.reset()
        self.stats = SessionStats()

    # ------------------------------------------------------------------------------------------- admission
    def admit(self, keys: np.ndarray) -> Admission:
        """Bring the model to a state that is a prefix of ``keys``; returns where to start prefilling.
        The last prompt row is always recomputed (its logits give the first token)."""
        self.stats.requests += 1
        S = len(keys)
        resident = len(self.keys)
        n = min(resident, S)
        diff = np.nonzero(self.keys[:n] != keys[:n])[0]
        lcp = int(diff[0]) if len(diff) else n
        if resident and lcp == resident and resident < S and self.model.committed() == resident:
            self.stats.appended += 1
            self.stats.reused_rows += resident
            return Admission(resident, lcp, "append")
        best = None
        for c in self.capsules:
            if c.length < S and (best is None or c.length > best.length) and c.digest == prefix_digest(keys, c.length):
                best = c
        keep = best.length if best else 0
        # capsules past the restore point hold another continuation: free them (pinned ones stay)
        for c in self.capsules:
            if c.length > keep and not c.pinned:
                self.store.release(c.slot)
                self.stats.evicted += 1
        self.capsules = [c for c in self.capsules if c.length <= keep or c.pinned]
        if best is None:
            self.model.reset()
            self.keys = self.keys[:0]
            self.stats.fresh += 1
            return Admission(0, lcp, "fresh")
        self.store.restore(best.slot, best.ready)
        self.model.rewind(best.length, best.pos)
        self.keys = np.asarray(keys[: best.length], dtype=np.int64).copy()
        self.stats.restored += 1
        self.stats.reused_rows += best.length
        return Admission(best.length, lcp, "restore")

    # ------------------------------------------------------------------------------------------- capture
    def cuts(self, start: int, boundaries: Sequence[int], end: int) -> list[int]:
        """Capture points inside (start, end]: the request's boundaries at least min_gap apart, plus end."""
        out, last = [], start
        for b in sorted(set(boundaries)):
            if start < b < end and b - last >= self.min_gap:
                out.append(b)
                last = b
        out.append(end)
        return out

    def capture(self, keys: np.ndarray, length: int, pos: int, pinned: bool = False):
        """Freeze the model's state at ``length`` committed rows of ``keys`` (call in stream order right after
        those rows are committed)."""
        dig = prefix_digest(keys, length)
        if any(c.length == length and c.digest == dig for c in self.capsules):
            return
        got = self.store.capture()
        if got is None:          # pool full: evict the oldest unpinned capsule and retry once
            victims = [c for c in self.capsules if not c.pinned]
            if not victims:
                return
            v = victims[0]
            self.store.release(v.slot)
            self.capsules.remove(v)
            self.stats.evicted += 1
            got = self.store.capture()
        slot, ready = got
        self.capsules.append(Capsule(length, pos, slot, dig, pinned, ready))
        self.capsules.sort(key=lambda c: c.length)
        self.stats.captured += 1

    def cut_sink(self, keys: np.ndarray, length: int, pos: int, pinned: bool = False) -> "CutSink | None":
        """A capture of the state at ``length`` committed rows taken inside the model's computation (the model
        fills ``sink.views`` in stream order, then calls ``sink.commit()``); None if that capsule exists."""
        dig = prefix_digest(keys, length)
        if any(c.length == length and c.digest == dig for c in self.capsules):
            return None
        k, views = self.store.stage()
        return CutSink(views, lambda: self._commit_staged(k, length, pos, pinned, dig))

    def _commit_staged(self, k: int, length: int, pos: int, pinned: bool, dig):
        got = self.store.finish(k)
        if got is None:          # pool full: evict the oldest unpinned capsule and retry once
            victims = [c for c in self.capsules if not c.pinned]
            if not victims:
                return
            v = victims[0]
            self.store.release(v.slot)
            self.capsules.remove(v)
            self.stats.evicted += 1
            got = self.store.finish(k)
        slot, ready = got
        self.capsules.append(Capsule(length, pos, slot, dig, pinned, ready))
        self.capsules.sort(key=lambda c: c.length)
        self.stats.captured += 1

    def committed(self, keys: np.ndarray):
        """After a request: the resident sequence's keys (prompt + committed generated rows)."""
        self.keys = np.asarray(keys, dtype=np.int64).copy()
