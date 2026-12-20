"""pi0.5 as a fleet provider (docs/fleet_serving.md): FlashRT's `Pi05TorchFrontendRtx` behind the same contract as
Ora's provider, on another model class and another card.

The model is stateless: a session is a client's noise stream (and the prompt, one for the fleet here). A request is
one stage, `infer`, after a free `stage` step that binds the request's observation to its session; `infer` is shared:
one batched call serves several sessions. FlashRT builds one batched pipeline per width, each with its own weights,
so the provider holds the widths it is given and pads a group to the next one.
"""
from __future__ import annotations

import statistics
import time

import numpy as np


class Pi05Session:
    __hash__ = object.__hash__

    def __init__(self, index: int, seed):
        self.index, self.obs = index, None
        self.rng = np.random.default_rng(seed)


def observation(seed: int) -> dict:
    g = np.random.default_rng(seed)
    return {"image": g.integers(0, 255, (224, 224, 3), dtype=np.uint8),
            "wrist_image": g.integers(0, 255, (224, 224, 3), dtype=np.uint8), "state": g.random(8, dtype=np.float32)}


class Pi05Provider:
    def __init__(self, checkpoint: str, prompt: str, widths=(2, 4, 8), num_views: int = 2, log=print):
        from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
        import torch
        self.torch, self.widths, self.active, self.n = torch, tuple(sorted(widths)), None, 0
        probe = observation(0)
        t0 = time.perf_counter()
        self.single = Pi05TorchFrontendRtx(checkpoint, num_views=num_views)
        self.single.set_prompt(prompt)
        self.single.calibrate([probe])
        self.wide = {}
        for w in self.widths:
            fe = Pi05TorchFrontendRtx(checkpoint, num_views=num_views)
            fe.set_batched_mode(enable=True, batch_size=w)
            fe.set_prompt_batch([prompt] * w)
            fe.calibrate_batch([probe])
            self.wide[w] = fe
        self.chunk = self.single.chunk_size
        self.est = self._measure(probe)
        log(f"pi0.5 provider: widths 1 + {self.widths}, {torch.cuda.memory_allocated() / 2**30:.1f} GiB, "
            f"built in {time.perf_counter() - t0:.0f} s; per call (ms): "
            + ", ".join(f"{n}: {self.est[n] * 1e3:.1f}" for n in sorted(self.est)))

    def _noise(self, s: Pi05Session):
        return s.rng.standard_normal((self.chunk, 32), dtype=np.float32)

    def _measure(self, probe) -> dict:
        """Seconds per call for every group size (a group runs in the next width that holds it)."""
        def med(fn):
            for _ in range(4):
                fn()
            ts = []
            for _ in range(7):
                t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
            return statistics.median(ts)
        per = {1: med(lambda: self.single.infer(probe))}
        for w in self.widths:
            per[w] = med(lambda w=w: self.wide[w].infer_batch([probe] * w))
        return {n: per[1] if n == 1 else per[min(w for w in self.widths if w >= n)] for n in range(1, self.widths[-1] + 1)}

    # ------------------------------------------------------------------------------------------ the contract
    def describe(self) -> dict:
        est = {"stage": 1e-5, "infer": self.est[1]}
        est.update({f"inferx{n}": t for n, t in self.est.items() if n > 1})
        return {"stages": {"stage": {}, "infer": {"shared": tuple(range(2, self.widths[-1] + 1)), "exact": False,
                                                  "after": "stage"}},
                "request": ("stage", "infer"), "estimates": est}

    def open_session(self, seed):
        self.n += 1
        return Pi05Session(self.n - 1, seed)

    def bind(self, session):
        self.active = session                   # stateless: nothing to copy

    def reset(self, session, seed):
        session.rng, session.obs = np.random.default_rng(seed), None

    def snapshot(self):
        return self.active.rng.bit_generator.state

    def restore(self, capsule):
        self.active.rng.bit_generator.state = capsule

    def run_shared(self, stage: str, sessions):
        n = len(sessions)
        w = min(x for x in self.widths if x >= n)
        obs = [s.obs for s in sessions] + [sessions[0].obs] * (w - n)          # padded to the pipeline's width
        noise = np.stack([self._noise(s) for s in sessions] + [np.zeros((self.chunk, 32), np.float32)] * (w - n))
        out = self.wide[w].infer_batch(obs, noise=noise)
        return [np.asarray(o["actions"]) for o in out[:n]]

    def close(self):
        pass

    # ------------------------------------------------------------------------------------------ a request
    def turn(self, fleet, session: Pi05Session, obs: dict, emit):
        """One request: `stage` (the observation belongs to the session from here on), then `infer`, alone or in a
        call shared with other sessions. emit("action", actions=...)."""
        session.obs = obs
        res = yield fleet.unit("infer")
        if res is None:
            res = np.asarray(self.single.infer(obs, noise=self._noise(session))["actions"])
        emit("action", actions=res)
        return "action"
