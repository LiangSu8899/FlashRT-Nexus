"""Ora as a fleet provider (docs/fleet_serving.md): the stages and sessions of FlashRT's `OraRtx`, and what a request
is in the model's terms. No protocol, no deadline, no other client: the adapter (fleet.py) and the scheduler own those.

Stages
  observe        cameras, vision tower, prefill of the observation, route (observe_rest: of a client at rest, with
                 the episode's prompt or a frame sent again; observe_ahead: of a predicted request, tower output reused)
  act            the action tokens; shared by 2..4 sessions in one call (`OraRtx.act_batch`), exact
  act_own        the action tokens of a turn that asks for another top-k than the model's (never shared)
  tail           after a shared act: the turn's last rows and the adaptive sampling state
  round          one verify round of a text turn (reasoning, or an operator-chat reply)
  think_end      the end of a text turn

A request's decode options are the official backend's: its own text_* / action_* fields, else its temperature /
top_k, else the server's (`decode_options`). Text at a temperature is sampled by the program (FlashRT
`OraRtx.think_begin(temperature, top_k)`: with the drafter, speculative sampling in the verify round).
"""
from __future__ import annotations

import threading
import time

import numpy as np

from flashrt_nexus.stage_scheduler import IDLE, TEXT

if __package__:
    from .media import media_tokens
    from .targets import program_class
else:   # run as a file
    from media import media_tokens
    from targets import program_class


def ora_model(policy, drafter=None, camera_shapes=((450, 600),) * 3, device="cuda", **kw):
    """FlashRT's Ora program for the card (targets.py): `OraRtx` on SM 12.0 (RTX 50, RTX PRO Blackwell), `OraThor` on
    SM 11.0 (Jetson AGX Thor), `OraRtxSm90` on SM 9.0 (H100 / H200), `OraRtxSm80` on SM 8.0 (A100 / A800). The provider
    below only uses what they share (the program is one, the hardware parts differ)."""
    import torch
    Program = program_class(torch.cuda.get_device_capability(device))
    return Program(policy, drafter, camera_shapes=camera_shapes, device=device, **kw)


class DeviceFrame:
    """A camera frame decoded on the device (serve.py --jpeg device / nvjpeg): the HWC uint8 tensor the model reads,
    and the JPEG bytes it was decoded from. Two such frames are the same frame when their bytes are (the decoder is
    deterministic), so a re-sent frame is recognized without reading pixels back from the device.

    host() is a host copy of the pixels, read back once on first use (numpy takes the frame through it; the
    official adapter is handed host arrays: media.host_chat).

    batch: the FrameBatch of a frame whose decode was launched and not waited for (tensor None): `tensor` waits."""
    __slots__ = ("_tensor", "payload", "_shape", "batch", "_host")
    dtype = np.dtype(np.uint8)
    ndim = 3

    def __init__(self, tensor, payload, shape=None, batch=None):
        self._tensor, self.payload, self._shape, self.batch, self._host = tensor, payload, shape, batch, None

    @property
    def tensor(self):
        batch = self.batch                  # (finish() lets go of it once the pixels are there)
        if self._tensor is None and batch is not None:
            batch.finish()
        return self._tensor

    @property
    def shape(self) -> tuple:
        return tuple(self._tensor.shape if self._shape is None else self._shape)

    def host(self) -> np.ndarray:
        if self._host is None:
            self._host = self.tensor.cpu().numpy()
        return self._host

    def __array__(self, dtype=None, copy=None):
        a = self.host()
        return a if dtype is None else a.astype(dtype)


class FrameBatch:
    """The frames of one observation whose decode was launched (FlashRT's JpegRgb.begin()) and is finished by whoever
    first takes a frame's pixels: on the worker, while the server goes on. official(i): the official decoder's pixels
    of payload i on the device, for an image the decoder does not take; it raises the official error."""

    def __init__(self, decode, payloads, shapes, official):
        self.decode, self.official, self._lock = decode, official, threading.Lock()
        self.frames = tuple(DeviceFrame(None, p, sh, self) for p, sh in zip(payloads, shapes))

    def finish(self):
        with self._lock:
            if self.decode is not None:
                got = self.decode.finish()
                for i, f in enumerate(self.frames):
                    f._tensor = self.official(i) if got[i] is None else got[i]
                self.decode = self.official = None
                for f in self.frames:       # a frame and its batch no longer hold each other: the frame's buffer is
                    f.batch = None          # free when its last holder lets go, not at the interpreter's next
                    #                         collection (until then the decoder made a new buffer per frame, each a
                    #                         device allocation in the middle of serving)


def plain_header(payload, shape) -> bool:
    """A JPEG whose header is the plain baseline one of a camera of this size: start, JFIF, quantization and code
    tables, one baseline frame of three components of `shape`, its scan. The official check (PIL opens the image:
    JPEG, mode RGB, the contract's size) accepts every such header; False only says that it has to look itself."""
    if payload[:3] != b"\xff\xd8\xff":
        return False
    i, n, size = 2, len(payload), None
    while i + 4 <= n and payload[i] == 0xFF:
        m, length = payload[i + 1], payload[i + 2] << 8 | payload[i + 3]
        if i + 2 + length > n:
            return False
        if m == 0xDA:
            return size == tuple(shape)
        if m == 0xC0:
            if length != 17 or size is not None or payload[i + 4] != 8:
                return False
            size = (payload[i + 5] << 8 | payload[i + 6], payload[i + 7] << 8 | payload[i + 8], payload[i + 9])
        elif m == 0xE0:
            if length < 16 or payload[i + 4:i + 9] != b"JFIF\0":
                return False
        elif m == 0xDB:
            j, end = i + 4, i + 2 + length
            while j < end:
                j += 1 + 64 * (2 if payload[j] >> 4 else 1)
            if j != end:
                return False
        elif m != 0xC4:
            return False
        i += 2 + length
    return False


def same_frame(a, b) -> bool:
    """Byte-equal frames: host arrays by their pixels, device frames by the JPEG bytes they were decoded from."""
    if isinstance(a, DeviceFrame) or isinstance(b, DeviceFrame):
        return isinstance(a, DeviceFrame) and isinstance(b, DeviceFrame) and a.payload == b.payload
    return a.shape == b.shape and np.array_equal(a, b)


def model_frames(images) -> list:
    """What the program's observe() takes: host arrays as they are, device frames as their tensors."""
    return [im.tensor if isinstance(im, DeviceFrame) else im for im in images]


class VisionCandidate:
    """Last encoded frames; an observation whose frames are byte-equal reuses the encoded tokens."""

    def __init__(self):
        self.frames = None
        self.hits = self.misses = 0

    def holds(self, images) -> bool:
        return self.frames is not None and len(images) == len(self.frames) and all(
            same_frame(a, b) for a, b in zip(images, self.frames))

    def matches(self, images) -> bool:
        ok = self.holds(images)
        self.hits += ok
        self.misses += not ok
        return ok

    def keep(self, images):
        self.frames = [im if isinstance(im, DeviceFrame) else np.array(im, copy=True) for im in images]

    def clear(self):
        self.frames = None


def decode_options(obs) -> dict:
    """An observation's decode options as the official backend resolves them (trt_backend.py): the field of its
    kind, else the common one; None is left for the server's own setting."""
    pick = lambda own, common: own if own is not None else common
    g = lambda name: getattr(obs, name, None)
    return dict(text_temperature=pick(g("text_temperature"), g("temperature")),
                text_top_k=pick(g("text_top_k"), g("top_k")),
                action_temperature=pick(g("action_temperature"), g("temperature")),
                action_top_k=pick(g("action_top_k"), g("top_k")))


def check_text_top_k(m, limit, text_temperature, text_top_k):
    """A request's text sampling against what the program samples with: the top 1 .. limit tokens at a temperature
    (limit: the backend's text_top_k_max, the hello message's field of that name; None: nothing to check). Raised
    where the request arrives, before its turn starts: the program refuses such a value only when the next text
    turn begins, after the route was sent and action turns were served with it."""
    if limit is None:
        return
    T = getattr(m, "text_T", 0.0) if text_temperature is None else float(text_temperature)
    k = getattr(m, "text_k", 1) if text_top_k is None else int(text_top_k)
    if T > 0 and not 1 <= k <= limit:
        raise ValueError(f"text_top_k {k} at text temperature {T:g}: this server samples text from the top 1 to "
                         f"{limit} tokens (text_top_k_max in its hello message)")


def request_text_options(obs, chat=None) -> tuple:
    """(text temperature, text top-k) a request asks for: an observation's own fields, else the common ones; a chat
    without an observation carries its own."""
    if obs is None:
        return getattr(chat, "text_temperature", None), getattr(chat, "text_top_k", None)
    o = decode_options(obs)
    return o["text_temperature"], o["text_top_k"]


def model_request(obs, context=None) -> dict:
    """What the model is given for an observation: frames, the state (None with proprioception off; with the
    training noise when the observation asks for it, the official function) and the decode options."""
    if getattr(obs, "proprioception_noise", False) and getattr(obs, "proprioception_enabled", True):
        from ora.inference.streaming.proprioception import apply_training_state_noise
        obs = apply_training_state_noise(obs, context)
    state = obs.state if getattr(obs, "proprioception_enabled", True) else None
    return dict(images=obs.images, state=state, **decode_options(obs))


def same_request(a: dict, b: dict) -> bool:
    """Two requests give the model the same inputs (frames, state, decode options), byte for byte."""
    same = lambda x, y: (x is None and y is None) or (x is not None and y is not None and x.shape == y.shape
                                                      and np.array_equal(x, y))
    return (len(a["images"]) == len(b["images"]) and all(same_frame(x, y) for x, y in zip(a["images"], b["images"]))
            and same(a["state"], b["state"])
            and all(a[k] == b[k] for k in ("text_temperature", "text_top_k", "action_temperature", "action_top_k")))


class TextDisplay:
    """A text turn's tokens as the display fragments the official backend emits: the reasoning and stop tokens
    are not shown (nor what follows the stop), a fragment ends at a complete character."""

    def __init__(self, L):
        self.L, self.ids, self.sent, self.shown, self.stopped = L, [], 0, "", False
        self.hidden = {getattr(L, k, None) for k in ("think", "done")}

    def feed(self, new):
        """-> (token ids, text) of the next fragment, or None when these tokens show nothing yet."""
        for t in new:
            if self.stopped or t in self.hidden:
                continue
            if t == getattr(self.L, "im_end", None):
                self.stopped = True
                continue
            self.ids.append(t)
        decode = self.L.tok.decode
        whole = decode(self.ids, skip_special_tokens=False)
        txt = whole.rstrip("\ufffd")
        if txt == self.shown or not txt.startswith(self.shown):
            return None
        upto = len(self.ids)
        if txt != whole:     # the tail is half a character: its tokens wait for the rest, as when tokens come singly
            while upto - 1 > self.sent and decode(self.ids[:upto - 1], skip_special_tokens=False).rstrip("\ufffd") == txt:
                upto -= 1
        out = (tuple(self.ids[self.sent:upto]), txt[len(self.shown):])
        self.shown, self.sent = txt, upto
        return out

    def flush(self):
        """-> the fragment left when the turn ends on an incomplete character (the official backend sends what is
        left then, except after a turn that ended the task), or None. A fragment always has its tokens."""
        txt = self.L.tok.decode(self.ids, skip_special_tokens=False)
        if self.sent == len(self.ids) or txt == self.shown or not txt.startswith(self.shown):
            return None
        out = (tuple(self.ids[self.sent:]), txt[len(self.shown):])
        self.shown, self.sent = txt, len(self.ids)
        return out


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
        self.chat_active = False             # an operator chat is under way: its next message is text alone
        self.turns = 0                       # turns of this episode so far (the first one carries the task prompt)
        self.resident = 0                    # rows the episode keeps (the model's preserved length after its last turn)
        self.own_sampling = False            # a request of this episode named its own action sampling

    def host(self) -> tuple:
        """The host values a rolled-back turn must give back (with the model's capsule)."""
        return self.physical, self.chat_active, self.turns, self.resident

    def set_host(self, host: tuple):
        self.physical, self.chat_active, self.turns, self.resident = host


class OraProvider:
    def __init__(self, model, sessions: int, batch: bool = True, log_text: bool = True, batch_observe: bool = True):
        self.m, self.log_text = model, log_text
        self.batch = bool(batch and sessions > 1 and getattr(model, "batch_ok", lambda n: False)(2))
        # steady observations of several robots in shared weight passes: a model made with room for them
        # (OraRtx.observe_batch_ok: max_turn_rows of 2..4 turns)
        ok = getattr(model, "observe_batch_ok", lambda n: False)
        self.obs_sizes = tuple(n for n in (2, 3, 4) if self.batch and batch_observe and ok(n))
        # the tails of a shared action turn in one pass (OraRtx.act_finish_batch), next to shared observations and
        # where the program says each robot's state is its own tail's
        ok_t = getattr(model, "tail_batch_ok", lambda n: False)
        self.tail_sizes = tuple(n for n in (2, 3, 4) if self.obs_sizes and getattr(model, "tail_batch_exact", False)
                                and ok_t(n))

    # ------------------------------------------------------------------------------------------ the contract
    def describe(self) -> dict:
        act = {"shared": (2, 3, 4), "exact": True, "after": "observe"} if self.batch else {}
        # a steady observation waits at "observe" after its host-side arrival step ("arrive", no session bound):
        # the ones that wait together run it in shared weight passes (the model says whether its bits are a solo
        # turn's: OraRtx.observe_batch_exact)
        obs = ({"shared": self.obs_sizes, "exact": bool(getattr(self.m, "observe_batch_exact", False)),
                "after": "arrive"} if self.obs_sizes else {})
        est = {"observe": 0.034, "observe_rest": 0.034, "observe_ahead": 0.024, "act": 0.017, "act_own": 0.020,
               "actx2": 0.019, "actx3": 0.021, "actx4": 0.023, "round": 0.008, "think_end": 0.004, "tail": 0.004,
               "arrive": 0.0002, "think_begin": 0.004}
        tail = {"shared": self.tail_sizes, "exact": True} if self.tail_sizes else {}
        return {"stages": {"arrive": {}, "observe": obs, "act": act, "act_own": {}, "tail": tail, "round": {},
                           "think_begin": {}, "think_end": {}},
                "request": ("observe", "act"), "idle": ("tail",),
                # first values (RTX PRO 6000); the scheduler replaces them with what it measures
                "estimates": est}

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
        if stage == "observe":                 # the frames and states their arrival steps left on the sessions
            ins, info = [s.obs_in for s in sessions], []
            routes = self.m.observe_batch(sessions, [i[0] for i in ins], [i[1] for i in ins], timing=tm,
                                          reuse=[i[2] for i in ins], info=info)
            tm["shared_obs"] = float(len(sessions))
            return [(r, dict(tm), inf) for r, inf in zip(routes, info)]
        if stage == "tail":                    # the tail rows of their shared action turn, one pass for all
            self.m.act_finish_batch(sessions)
            self.m.wait()                      # (the stage's time is then the tails': what the scheduler plans with)
            return [True] * len(sessions)
        rs = self.m.act_batch(sessions, timing=tm)
        return [(r, tm["action_ms"], len(sessions)) for r in rs]

    def _own_sampling(self, action_temperature, action_top_k) -> bool:
        """The request names an action sampling other than the server's."""
        m = self.m
        return not (action_temperature in (None, m.t_base0) and action_top_k in (None, getattr(m, "k_action", None)))

    def can_share(self, client: OraClient, images, state, text_temperature=None, action_temperature=None,
                  action_top_k=None, text_top_k=None, **other) -> bool:
        """May this request's observation run with other robots' (turn(share_observe=True))? A steady robot turn
        on the program's cameras with the server's sampling: not an episode's first turn, no operator chat."""
        if not self.obs_sizes or client.turns == 0 or state is None or client.chat_active or client.own_sampling:
            return False
        if other or self._own_sampling(action_temperature, action_top_k):
            return False
        m = self.m                             # (an option that names the server's own setting changes nothing)
        if not (text_temperature in (None, m.text_T) and text_top_k in (None, m.text_k)):
            return False
        bufs = self.m.prep.frames
        return len(images) == len(bufs) and all(tuple(im.shape) == tuple(b.shape) for im, b in zip(images, bufs))

    def prepare(self, sessions):
        """The model's CUDA graphs: the single-session programs, then the shared action turn of every group of
        sessions (on the worker, while no episode is open)."""
        self.m.capture_all()
        if self.batch:
            self.m.capture_action_batches(sessions)
            if self.obs_sizes:                 # the shared observation's towers, plans and graphs, before serving
                self.m.capture_observe_batches(sessions, self.obs_sizes)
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
             action_top_k=None, ahead: bool = False, text_top_k=None, chat: dict | None = None,
             prefix: dict | None = None, prefill=None, session=None, share_observe: bool = False):
        """One request as stages (the scheduler binds the model to the client's session before each). emit(kind,
        **fields) is what the client should hear:
          route     action: bool, token
          text      tokens, text                   a piece of reasoning text
          action    tokens, actions, timing         the action chunk
          debug     (sampling and context figures)  after the action: reading them waits for the device
          answered                                  the request is complete; the turn still has idle work (tail)
          done      token                           the task is done
        Returns "action", "text", "chat", "prefill" or "done". ahead: a predicted request; NotAhead is raised when
        it does not act. state None: the turn has no state text. chat: {"text", "thinking"}, an operator's message:
        the reply is text (the route is forced, task-done is not a token of it), reasoning first unless thinking is
        False; the first message of a chat stands on the observation, the next ones are text alone until an action
        turn. prefix: a chat turn the host prepared (media.OraHost.prepare_media: uploaded media, or no observation)
        instead of the frames. prefill: the tokens of an assistant turn written by someone else, appended after the
        observation without decoding.
        share_observe (the caller asked can_share(), and queued the turn with its first stage unbound): the turn
        starts with its arrival step -- the frames and the state are left on `session` -- and waits at the shared
        stage "observe". Served with other robots it goes on without a session bound until its next stage of its
        own; served alone it is an ordinary turn from there."""
        m, L = self.m, self.m.L
        t0 = time.perf_counter()
        bound, info, reuse = True, None, None
        if share_observe:
            reuse = client.vision.matches(images)
            if not reuse:
                client.vision.keep(images)
            session.obs_in = (model_frames(images), state, reuse)
            got = yield fleet.unit("observe")
            session.obs_in = None
            if got is not None:                # it ran with other robots' observations: nothing is bound here
                bound = False
                route, tm_obs, info = got
        if self._own_sampling(action_temperature, action_top_k):
            client.own_sampling = True
        # a chat reply samples no action: the adaptive temperature stays where the turns left it
        if bound and chat is None:
            m.set_action_sampling(m.t_base0 if action_temperature is None else action_temperature, None)
        own_k = action_top_k if action_top_k not in (None, getattr(m, "k_action", None)) else None
        text_opts = {}
        if text_temperature is not None or text_top_k is not None or chat is not None:
            text_opts = dict(temperature=text_temperature, top_k=text_top_k, keep_done=chat is None)
        tm = {}
        rows = None
        if not bound:
            tm.update(tm_obs)
            rows = info["turn_rows"]
        elif prefix is not None:               # the host's lowering: media tokens of any size, lifetime segments
            reuse = False
            tv = time.perf_counter()
            media = media_tokens(m, prefix)
            tm["vision_ms"] = (time.perf_counter() - tv) * 1e3
            route = m.observe_prefix(prefix["ids"], prefix["pos3"], prefix["segments"], media, prefix["forced"],
                                     timing=tm)
            rows = prefix["rows"]
        elif chat is not None and client.chat_active:
            reuse = False
            route = m.observe(None, None, timing=tm, text=chat["text"], reply="think" if chat["thinking"] else "direct")
        else:
            fresh = reuse is None              # (the arrival step of a shared observation has compared the frames)
            if fresh:
                reuse = client.vision.matches(images)
            kw = {} if chat is None else dict(text=chat["text"], reply="think" if chat["thinking"] else "direct")
            route = m.observe(model_frames(images), state, prompt=client.prompt if m.opening else None, timing=tm,
                              reuse_vision=reuse, other_cameras=True, **kw)
            if fresh and not reuse:
                client.vision.keep(images)
        if prefill is not None:                # an authored assistant turn: appended, nothing decoded
            m.append_assistant(prefill)
            client.physical += m.turn_rows + len(prefill)
            client.chat_active = False
            client.turns += 1
            client.resident = int(m.preserved_len)
            return "prefill"
        if ahead and not L.is_action(route):
            raise NotAhead()
        client.physical += m.turn_rows if rows is None else rows
        client.turns += 1
        if L.is_action(route):
            emit("route", action=True, token=route)
            if bound:
                used, resident, t_base = m.sampling_state(), int(m.preserved_len), m.t_base
            else:
                used, resident, t_base = info["sampling"], info["preserved_len"], info["t_base"]
            t_obs = time.perf_counter()
            res = yield fleet.unit("act" if own_k is None else "act_own")   # (another top-k: its own, eager slots)
            t_act = time.perf_counter()
            if res is None:
                r, shared = m.act(timing=tm, **({} if own_k is None else {"top_k": own_k})), 1
            else:                              # it ran with other clients' action turns; no session is bound here
                r, tm["action_ms"], shared = res
                tm["fsq_ms"] = 0.0
            client.physical += 7
            total = (time.perf_counter() - t0) * 1e3
            timing = dict(vision_ms=tm["vision_ms"], prefill_ms=tm["prefill_ms"],
                          route_ms=tm["route_ms"], action_ms=tm["action_ms"],
                          graph_ms=tm["vision_ms"] + tm["prefill_ms"] + tm["route_ms"] + tm["action_ms"],
                          queued_ms=(t_act - t_obs) * 1e3, shared=float(shared), vision_reused=float(reuse),
                          observed_with=float(tm.get("shared_obs", 1.0)), total_ms=total)
            if res is None:                    # (a shared turn's decode is inside the shared stage: not this turn's)
                timing["decode_ms"] = tm["fsq_ms"]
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
            client.chat_active = False         # an action turn ends an operator chat
            if res is not None:                # the tail rows: idle work of this turn, before the session's next one
                emit("answered")
                # with shared observations (their preparation captured each session's tail graph): on the session's
                # own buffers, nothing is bound. Else on the bound session, as the program's cards were measured
                parked = session is not None and bool(self.obs_sizes) and hasattr(m, "act_finish_parked")
                done = yield fleet.unit("tail", IDLE, bound=not parked)
                if done is None:               # (else it ran with other robots' tails, in one pass: nothing is left
                    if parked:                 # to do here, and no session is bound for it)
                        m.act_finish_parked(session)
                        m.wait()               # (the stage's time is then the tail's: what the scheduler plans with)
                    else:
                        m.act_finish()
            return "action"
        if route == L.done:               # task done as the route token: that event alone, as the official backends
            emit("done", token=route)
            if not bound:
                yield fleet.unit("think_begin", TEXT)
            m.finish_done()
            return "done"
        emit("route", action=False, token=route)
        show, rounds = TextDisplay(L), 0
        if not bound:                          # a text turn after a shared observation: on its own session from here
            yield fleet.unit("think_begin", TEXT)

        def said(new):
            piece = show.feed(new)
            if piece is not None:
                emit("text", tokens=piece[0], text=piece[1])
        if getattr(m, "drafter", True) is None:    # a policy served without its drafter: the serial decoder, one stage
            yield fleet.unit("think_end", TEXT)
            r = m.think(on_tokens=said, timing=tm, **text_opts)
        else:
            m.think_begin(**text_opts)        # with observe(): the turn's rows are still in the model's buffers
            while not m.think_done():
                yield fleet.unit("round", TEXT)
                said(m.think_round())
                rounds += 1
            yield fleet.unit("think_end", TEXT)
            r = m.think_end(timing=tm)
        piece = show.flush() if r.route != "done" else None      # (nothing follows the text of a turn that ends the task)
        if piece is not None:
            emit("text", tokens=piece[0], text=piece[1])
        client.physical += len(r.tokens)
        if self.log_text:
            print(f"{'CHAT' if chat is not None else 'TEXT'}_TURN tokens={len(r.tokens)} cycles={rounds} "
                  f"text_ms={tm.get('text_ms', 0):.1f} turn_ms={(time.perf_counter() - t0) * 1e3:.1f} "
                  f"resident={m.preserved_len}", flush=True)
        client.resident = int(m.preserved_len)
        if chat is not None:
            client.chat_active = True
            return "chat"
        if r.route == "done":
            emit("done", token=L.done)
            return "done"
        return "text"
