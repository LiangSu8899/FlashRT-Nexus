"""Fast-RUA agent on FlashRT native RTX + a Nexus resident-prefix session.

FlashRT computes (FastRuaTorchFrontendRtx: rendering, prefill, speculative decode); Nexus decides which state to
keep (PrefixSession: admission by longest matching capsule, capsules at message boundaries, the system prompt's
capsule kept across episodes). One request:

    prepare -> admit (append | restore capsule | fresh) -> prefill (capsules at user-message starts and at the
    prompt end) -> decode -> commit the resident keys -> reply
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict

import torch

from flashrt_nexus.agent_session import PrefixSession


class FastRuaAgent:
    def __init__(self, ckpt_dir: str, drafter_dir: str, max_seq: int = 16384, prefill_chunk: int = 1024,
                 host_slots: int = 24, draft_vocab=None, drafter_fp4: bool = False, single_segment: bool | None = None):
        """single_segment: capsules before the prompt end are captured inside one prefill segment instead of
        splitting the prefill at them (env FRT_AGENT_SINGLE_SEGMENT=1). Off by default: one segment mixes the
        segments' rows under one NVFP4 activation scale; through the session, teacher-forced top-1 98.85% -> 98.53%
        and KL 0.0028 -> 0.0029 against BF16, one closed-loop episode lost (2026-12-18), for ~10 ms of prefill."""
        from flash_rt.frontends.torch.fast_rua_rtx import FastRuaTorchFrontendRtx, Timing
        self._Timing = Timing
        self.fe = FastRuaTorchFrontendRtx(ckpt_dir, drafter_dir, max_seq=max_seq, prefill_chunk=prefill_chunk,
                                          draft_vocab=draft_vocab, drafter_fp4=drafter_fp4)
        self.session = PrefixSession(self.fe, host_slots=host_slots)
        self.single_segment = (os.environ.get("FRT_AGENT_SINGLE_SEGMENT", "0") == "1") if single_segment is None \
            else single_segment
        self._frozen = False

    @torch.no_grad()
    def generate(self, messages: list, tools: list | None = None, max_tokens: int = 512, use_graph: bool = True):
        fe, ses = self.fe, self.session
        tm = self._Timing()
        t0 = time.perf_counter()
        prep = fe.prepare(messages, tools)
        tm.render_ms = (time.perf_counter() - t0) * 1e3
        adm = ses.admit(prep.keys)
        tm.reused_tokens = adm.start
        cuts = ses.cuts(adm.start, prep.boundaries, prep.ids.numel())

        def at_cut(row):
            ses.capture(prep.keys, row, fe.pos_at(prep, row), pinned=(row == prep.system_end))

        def cut_sink(row):   # captures before the prompt end are taken inside one prefill segment
            return ses.cut_sink(prep.keys, row, fe.pos_at(prep, row), pinned=(row == prep.system_end))
        first = fe.prefill(prep, adm.start, cuts=cuts, at_cut=at_cut, tm=tm,
                           cut_sink=cut_sink if self.single_segment else None)
        toks = fe.decode(first, max_tokens, use_graph=use_graph, tm=tm)
        ses.committed(fe.committed_keys(prep))
        out = fe.respond(prep, adm.start, toks, tools)
        out["timing"] = tm
        out["admission"] = adm.how
        if not self._frozen:
            # after the first request (graphs captured): the many long-lived Python objects out of the cyclic GC's
            # scans, whose full collections otherwise land in random requests as 20-30 ms pauses
            import gc
            gc.collect()
            gc.freeze()
            self._frozen = True
        return out

    def warm(self):
        """One small request (text + a 512 x 512 picture) before serving: captures the decode and vision graphs,
        creates the long-row GEMM plans of its shapes and freezes the GC; the session starts over afterwards."""
        import base64
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (512, 512), (90, 120, 150)).save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        msgs = [{"role": "system", "content": "You are a robot assistant."},
                {"role": "user", "content": [{"type": "text", "text": "What do you see?"},
                                             {"type": "image_url", "image_url": {"url": url}}]}]
        self.generate(msgs, None, max_tokens=8)
        self.session.reset()

    def stats(self) -> dict:
        return asdict(self.session.stats)
