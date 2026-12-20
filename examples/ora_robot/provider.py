"""Ora as a fleet provider (docs/fleet_serving.md): the stages and sessions of FlashRT's `OraRtx`, and what a request
is in the model's terms. No protocol, no deadline, no other client: the adapter (fleet.py) and the scheduler own those.

Stages
  observe        cameras, vision tower, prefill of the observation, route (observe_rest: of a client at rest, with
                 the episode's prompt or a frame sent again; observe_ahead: of a predicted request, tower output reused)
  act            the action tokens; shared by 2..4 sessions in one call (`OraRtx.act_batch`), exact
  tail           after a shared act: the turn's last rows and the adaptive sampling state
  round          one verify round of a reasoning turn
  think_end      the end of a reasoning turn
"""
from __future__ import annotations

import time

import numpy as np

from flashrt_nexus.stage_scheduler import IDLE, TEXT


def ora_model(policy, drafter=None, camera_shapes=((450, 600),) * 3, device="cuda", **kw):
    """FlashRT's Ora program for the card: `OraRtx` on SM 12.0 (RTX 50, RTX PRO Blackwell), `OraRtxSm90` on SM 9.0
    (H100 / H200), `OraRtxSm80` on SM 8.0 (A100 / A800). The provider below only uses what they share (the program is
    one, the hardware parts differ)."""
    import torch
    cap = tuple(torch.cuda.get_device_capability(device))
    if cap == (8, 0):
        from flash_rt.models.ora.pipeline_rtx_sm80 import OraRtxSm80 as Program
    elif cap == (9, 0):
        from flash_rt.models.ora.pipeline_rtx_sm90 import OraRtxSm90 as Program
    elif cap == (12, 0):          # the hybrid library is built for sm_120a
        from flash_rt.models.ora.program_rtx import OraRtx as Program
    else:
        raise RuntimeError(
            f"no FlashRT Ora program for SM {cap[0]}.{cap[1]} in this example (SM 12.0, SM 9.0, SM 8.0)")
    return Program(policy, drafter, camera_shapes=camera_shapes, device=device, **kw)


class VisionCandidate:
    """Last encoded frames; an observation whose frames are byte-equal reuses the encoded tokens."""

    def __init__(self):
        self.frames = None
        self.hits = self.misses = 0

    def matches(self, images) -> bool:
        ok = self.frames is not None and len(images) == len(self.frames) and all(
            a.shape == b.shape and np.array_equal(a, b) for a, b in zip(images, self.frames))
        self.hits += ok
        self.misses += not ok
        return ok

    def keep(self, images):
        self.frames = [np.array(im, copy=True) for im in images]

    def clear(self):
        self.frames = None


class NotAhead(Exception):
    """A predicted request turned out not to be worth computing ahead (it reasons instead of acting)."""


class OraClient:
    """What the provider keeps per client on the host, beside the model's session."""

    def __init__(self, prompt: str):
        self.prompt = prompt
        self.clear()

    def clear(self):
        self.vision = VisionCandidate()      # the frames of the last encoded observation (tower output reuse)
        self.physical = 0                    # rows computed so far in this episode


class OraProvider:
    def __init__(self, model, sessions: int, batch: bool = True, log_text: bool = True):
        self.m, self.log_text = model, log_text
        self.batch = bool(batch and sessions > 1 and getattr(model, "batch_ok", lambda n: False)(2))

    # ------------------------------------------------------------------------------------------ the contract
    def describe(self) -> dict:
        act = {"shared": (2, 3, 4), "exact": True, "after": "observe"} if self.batch else {}
        return {"stages": {"observe": {}, "act": act, "tail": {}, "round": {}, "think_end": {}},
                "request": ("observe", "act"), "idle": ("tail",),
                # first values (RTX PRO 6000); the scheduler replaces them with what it measures
                "estimates": {"observe": 0.034, "observe_rest": 0.034, "observe_ahead": 0.024, "act": 0.017,
                              "actx2": 0.019, "actx3": 0.021, "actx4": 0.023, "round": 0.008, "think_end": 0.004,
                              "tail": 0.004}}

    def open_session(self, seed):
        return self.m.new_session(seed=0 if seed is None else seed)

    def bind(self, session):
        self.m.activate(session)

    def reset(self, session, seed):
        self.m.reset_session(seed=seed)

    def snapshot(self):
        return self.m.capsule()

    def restore(self, capsule):
        self.m.restore(capsule)

    def run_shared(self, stage: str, sessions):
        tm = {}
        rs = self.m.act_batch(sessions, timing=tm)
        return [(r, tm["action_ms"], len(sessions)) for r in rs]

    def prepare(self, sessions):
        """The model's CUDA graphs: the single-session programs, then the shared action turn of every group of
        sessions (on the worker, while no episode is open)."""
        self.m.capture_all()
        if self.batch:
            self.m.capture_action_batches(sessions)
            self.m.activate(sessions[0])       # the worker's binding stays what the scheduler believes

    def close(self):
        pass

    # ------------------------------------------------------------------------------------------ a request
    @staticmethod
    def _next_sampling(used, triggered: bool, t_base: float, horizon: int) -> tuple:
        """The sampling state act_finish() will leave (adaptive temperature, guard slot)."""
        t = np.float32(used[0])
        t = min(t + np.float32(0.1), np.float32(1.0)) if triggered else max(t - np.float32(0.1), np.float32(t_base))
        return float(t), (max(used[1] - 1, 0) if triggered else min(used[1] + 1, horizon - 1))

    def turn(self, fleet, client: OraClient, images, state, emit, text_temperature=None, action_temperature=None,
             action_top_k=None, ahead: bool = False):
        """One request as stages (the scheduler binds the model to the client's session before each). emit(kind,
        **fields) is what the client should hear:
          route     action: bool, token
          text      tokens, text                   a piece of reasoning text
          action    tokens, actions, timing         the action chunk
          debug     (sampling and context figures)  after the action: reading them waits for the device
          answered                                  the request is complete; the turn still has idle work (tail)
          done      token                           the task is done
        Returns "action", "text" or "done". ahead: a predicted request; NotAhead is raised when it does not act."""
        m, L = self.m, self.m.L
        t0 = time.perf_counter()
        if text_temperature not in (None, 0, 0.0):
            raise ValueError("native backend: text sampling at T > 0 is not implemented")
        if action_temperature is not None or action_top_k is not None:
            m.set_action_sampling(m.t_base if action_temperature is None else action_temperature, action_top_k)
        reuse = client.vision.matches(images)
        tm = {}
        route = m.observe(images, state, prompt=client.prompt if m.opening else None, timing=tm, reuse_vision=reuse)
        if not reuse:
            client.vision.keep(images)
        if ahead and not L.is_action(route):
            raise NotAhead()
        client.physical += m.turn_rows
        if L.is_action(route):
            emit("route", action=True, token=route)
            used, resident, t_base = m.sampling_state(), int(m.preserved_len), m.t_base
            t_obs = time.perf_counter()
            res = yield fleet.unit("act")
            t_act = time.perf_counter()
            if res is None:
                r, shared = m.act(timing=tm), 1
            else:                              # it ran with other clients' action turns; no session is bound here
                r, tm["action_ms"], shared = res
                tm["fsq_ms"] = 0.0
            client.physical += 7
            total = (time.perf_counter() - t0) * 1e3
            timing = dict(prepare_ms=0.0, vision_ms=tm["vision_ms"], prefill_ms=tm["prefill_ms"],
                          route_ms=tm["route_ms"], action_ms=tm["action_ms"], decode_ms=tm["fsq_ms"],
                          graph_ms=tm["vision_ms"] + tm["prefill_ms"] + tm["route_ms"] + tm["action_ms"],
                          queued_ms=(t_act - t_obs) * 1e3, shared=float(shared), vision_reused=float(reuse),
                          total_ms=total)
            emit("action", tokens=tuple(r.tokens), actions=r.actions, timing=timing)    # out before anything waits
            if res is None:
                fleet.answered()               # (the stage goes on: the reads below wait for its last rows)
            if res is None:                    # (act() left its last rows running: these reads wait for them)
                nxt, resident, t_base = m.sampling_state(), int(m.preserved_len), m.t_base
            else:
                nxt = self._next_sampling(used, r.repeat_triggered, t_base, L.horizon)
            emit("debug", total_ms=total, resident=resident, physical=int(client.physical), tokens=len(r.tokens),
                 reused=reuse, guard=used[1] + 1, next_guard=nxt[1] + 1, repeat=r.repeat_triggered, t_base=t_base,
                 temperature=used[0], next_temperature=nxt[0])
            if res is not None:                # the tail rows: idle work of this turn, before the session's next one
                emit("answered")
                yield fleet.unit("tail", IDLE)
                m.act_finish()
            return "action"
        if route == L.done:
            emit("route", action=False, token=route)
            emit("done", token=route)
            m.finish_done()
            return "done"
        emit("route", action=False, token=route)
        m.think_begin()                       # with observe(): the turn's rows are still in the model's buffers
        text_ids, shown, rounds = [], "", 0
        while not m.think_done():
            yield fleet.unit("round", TEXT)
            new = m.think_round()
            rounds += 1
            text_ids.extend(t for t in new if t != L.done)
            txt = L.tok.decode(text_ids, skip_special_tokens=False)
            if txt[len(shown):]:
                emit("text", tokens=tuple(new), text=txt[len(shown):])
                shown = txt
        yield fleet.unit("think_end", TEXT)
        r = m.think_end(timing=tm)
        client.physical += len(r.tokens)
        if self.log_text:
            print(f"TEXT_TURN tokens={len(r.tokens)} cycles={rounds} text_ms={tm.get('text_ms', 0):.1f} "
                  f"turn_ms={(time.perf_counter() - t0) * 1e3:.1f} resident={m.preserved_len}", flush=True)
        if r.route == "done":
            emit("done", token=L.done)
            return "done"
        return "text"
