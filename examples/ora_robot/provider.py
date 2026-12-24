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
    return (len(a["images"]) == len(b["images"]) and all(same(x, y) for x, y in zip(a["images"], b["images"]))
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

    def host(self) -> tuple:
        """The host values a rolled-back turn must give back (with the model's capsule)."""
        return self.physical, self.chat_active, self.turns, self.resident

    def set_host(self, host: tuple):
        self.physical, self.chat_active, self.turns, self.resident = host


class OraProvider:
    def __init__(self, model, sessions: int, batch: bool = True, log_text: bool = True):
        self.m, self.log_text = model, log_text
        self.batch = bool(batch and sessions > 1 and getattr(model, "batch_ok", lambda n: False)(2))

    # ------------------------------------------------------------------------------------------ the contract
    def describe(self) -> dict:
        act = {"shared": (2, 3, 4), "exact": True, "after": "observe"} if self.batch else {}
        return {"stages": {"observe": {}, "act": act, "act_own": {}, "tail": {}, "round": {}, "think_end": {}},
                "request": ("observe", "act"), "idle": ("tail",),
                # first values (RTX PRO 6000); the scheduler replaces them with what it measures
                "estimates": {"observe": 0.034, "observe_rest": 0.034, "observe_ahead": 0.024, "act": 0.017,
                              "act_own": 0.020, "actx2": 0.019, "actx3": 0.021, "actx4": 0.023, "round": 0.008,
                              "think_end": 0.004, "tail": 0.004}}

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
             action_top_k=None, ahead: bool = False, text_top_k=None, chat: dict | None = None,
             prefix: dict | None = None, prefill=None):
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
        observation without decoding."""
        m, L = self.m, self.m.L
        t0 = time.perf_counter()
        if chat is None:        # a chat reply samples no action: the adaptive temperature stays where the turns left it
            m.set_action_sampling(m.t_base0 if action_temperature is None else action_temperature, None)
        own_k = action_top_k if action_top_k not in (None, getattr(m, "k_action", None)) else None
        text_opts = {}
        if text_temperature is not None or text_top_k is not None or chat is not None:
            text_opts = dict(temperature=text_temperature, top_k=text_top_k, keep_done=chat is None)
        tm = {}
        rows = None
        if prefix is not None:                 # the host's lowering: media tokens of any size, lifetime segments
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
            reuse = client.vision.matches(images)
            kw = {} if chat is None else dict(text=chat["text"], reply="think" if chat["thinking"] else "direct")
            route = m.observe(images, state, prompt=client.prompt if m.opening else None, timing=tm,
                              reuse_vision=reuse, other_cameras=True, **kw)
            if not reuse:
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
            used, resident, t_base = m.sampling_state(), int(m.preserved_len), m.t_base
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
                          total_ms=total)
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
                yield fleet.unit("tail", IDLE)
                m.act_finish()
            return "action"
        if route == L.done:               # task done as the route token: that event alone, as the official backends
            emit("done", token=route)
            m.finish_done()
            return "done"
        emit("route", action=False, token=route)
        show, rounds = TextDisplay(L), 0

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
