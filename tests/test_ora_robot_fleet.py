"""The Ora fleet backend (examples/ora_robot/fleet.py) with a fake model: sessions, turn order, speculation.
No Ora, checkpoints or GPU."""
import asyncio
import enum
import importlib.util
import subprocess
import sys
import threading
import time
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import flashrt_nexus.fleet  # noqa: E402,F401  (before load(): a module first imported inside patch.dict is dropped again)


class Route(enum.Enum):
    ACTION = "action"
    TEXT = "text"


@dataclass
class Ev:
    kind: str
    args: tuple
    kw: dict

    @property
    def route(self):
        return self.args[0]

    @property
    def timing(self):
        return self.kw["timing"]


def _event(kind):
    """A stand-in for an official event class, with the checks of the official one that a backend can fail."""
    def init(self, *a, **k):
        if kind in ("BackendTextDeltaEvent", "BackendActionResult") and not k.get("token_ids", a[0] if a else ()):
            raise ValueError(f"{kind}: token_ids must be non-empty")
        if kind == "BackendActionResult" and any(not (0 <= v < float("inf")) for v in k["timing"].values()):
            raise ValueError("timing values must be finite and non-negative")
        Ev.__init__(self, kind, a, k)
    return type(kind, (Ev,), {"__init__": init})


def load():
    stub = types.ModuleType("ora.inference.streaming.backend")
    for k in ("BackendActionResult", "BackendDebugEvent", "BackendRouteEvent", "BackendTaskDoneEvent",
              "BackendTextDeltaEvent"):
        setattr(stub, k, _event(k))
    stub.Route, stub.EpisodeContext, stub.StreamingChat, stub.StreamingObservation = Route, Mock, Mock, Mock
    mods = {"ora": Mock(), "ora.inference": Mock(), "ora.inference.streaming": Mock(),
            "ora.inference.streaming.backend": stub}
    with patch.dict(sys.modules, mods):
        out = []
        for name in ("targets", "media", "provider", "session", "fleet"):
            spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / "ora_robot" / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            out.append(mod)
        for name in ("session", "provider", "fleet", "targets", "media"):
            del sys.modules[name]
    return out[4], out[2]


fleet, provider = load()


def obs(v, **kw):
    fields = dict(images=(np.array([v]),), state=np.array([v]), action_top_k=None, action_temperature=None,
                  text_temperature=None)
    return SimpleNamespace(**{**fields, **kw})


def chat(v, text="what do you see?", thinking=True):
    return SimpleNamespace(text=text, observation=obs(v), attachment=None, enable_thinking=thinking)


class FakeHost:
    """The checkpoint's adapter as the backend uses it (media.OraHost): a prepared turn, an authored suffix."""

    def __init__(self):
        self.calls = []

    def get(self):
        return self

    def prepare_media(self, c, prompt, budget):
        self.calls.append(("media", c.text, prompt, budget))
        return dict(ids=np.arange(6), pos3=np.zeros((6, 3), np.int64), segments=[(0, 2, False), (2, 6, True)],
                    forced="reply", patches=[], mean=0.5, std=0.5, rows=6)

    def authored_suffix(self, reasoning, max_text):
        self.calls.append(("suffix", reasoning, max_text))
        return [101, 102, 103]

    def estimate_chat_video(self, query, budget):
        return dict(tokens=budget)


class Slot(dict):
    """A session's state; sessions are told apart by identity."""
    __hash__ = object.__hash__
    __eq__ = object.__eq__


class FakeModel:
    """Sessions are dicts; the live state is the active session's. route(session, call) decides each observe()."""

    def __init__(self, route):
        self.route, self.active, self.log = route, None, []
        self.L = SimpleNamespace(is_action=lambda r: r == "action", done="done", horizon=5,
                                 tok=SimpleNamespace(decode=lambda ids, skip_special_tokens: "x" * len(ids)))
        self.t_base = self.t_base0 = 0.05
        self.k_action, self.max_text, self.dec = 25, 100, SimpleNamespace(max_seq=1000)
        self.turn_rows, self.gate = 1, None
        self.sampling = []                                             # set_action_sampling calls
        self.fail_act = self.fail_restore = self.hook = None
        self.fail_tail = self.fail_reset = self.reset_gate = None      # fail_tail: the session name whose tail fails

    def new_session(self, seed=None):
        return Slot(observed=0, acted=0, rounds=0, name=None, rng=seed)

    def activate(self, s):
        self.active = s

    def reset_session(self, seed=None):
        if self.reset_gate is not None:
            self.reset_gate.wait(5)
        if self.fail_reset is not None:
            raise self.fail_reset
        self.active.update(observed=0, acted=0, rounds=0, rng=seed)

    opening = property(lambda self: self.active["observed"] == 0)
    preserved_len = property(lambda self: self.active["observed"])

    def set_action_sampling(self, t, k):
        self.sampling.append((t, k))

    def sampling_state(self):
        return (0.05, 0)

    def capsule(self):
        return dict(self.active)

    def restore(self, cap):
        if self.fail_restore is not None:
            raise self.fail_restore
        name = self.active["name"]
        self.active.clear()
        self.active.update(cap, name=name)
        self.log.append((name, "restore"))

    def observe(self, images, state, prompt=None, timing=None, reuse_vision=False, text=None, reply=None,
                other_cameras=False):
        s = self.active
        if self.gate is not None:
            self.gate.wait(5)
        if self.hook is not None:
            self.hook()
        timing.update(vision_ms=0, prefill_ms=0, route_ms=0)
        s["observed"] += 1
        if reply is not None:               # an operator's message: the text route, on the frames or as text alone
            self.log.append((s["name"], "chat", None if images is None else int(images[0][0]), text, reply))
            return "text"
        self.log.append((s["name"], "observe", int(images[0][0])) + (() if state is not None else ("no state",)))
        return self.route(s)

    def observe_prefix(self, ids, pos3, segments, media, forced, timing=None):
        s = self.active
        timing.update(prefill_ms=0, route_ms=0)
        s["observed"] += 1
        self.log.append((s["name"], "prefix", len(ids), tuple(segments), forced))
        return "text"

    def append_assistant(self, tokens):
        self.log.append((self.active["name"], "authored", tuple(tokens)))

    def act(self, timing, top_k=None):
        if self.fail_act is not None:
            raise self.fail_act
        s = self.active
        timing.update(action_ms=0, fsq_ms=0)
        s["acted"] += 1
        self.log.append((s["name"], "act") + (() if top_k is None else (top_k,)))
        return SimpleNamespace(tokens=[s["acted"]], actions=[s["name"]], repeat_triggered=False)

    def batch_ok(self, n):
        return 2 <= n <= 4

    def act_batch(self, sessions, timing=None):
        timing["action_ms"] = 0.0
        self.active = None
        self.log.append(("batch", tuple(s["name"] for s in sessions)))
        out = []
        for s in sessions:
            s["acted"] += 1
            s["tail"] = False
            out.append(SimpleNamespace(tokens=[s["acted"]], actions=[s["name"]], repeat_triggered=False))
        return out

    def act_finish(self):
        if self.fail_tail == self.active["name"]:
            raise RuntimeError("failed tail")
        self.active["tail"] = True
        self.log.append((self.active["name"], "tail"))

    def think_begin(self, **options):
        self.active["rounds"] = 0
        if options:
            self.log.append((self.active["name"], "text options", options))

    def think_done(self):
        return self.active["rounds"] >= 3

    def think_round(self):
        s = self.active
        s["rounds"] += 1
        self.log.append((s["name"], "round"))
        return [7]

    def think_end(self, timing):
        return SimpleNamespace(tokens=[7, 7, 7], route="text")

    def finish_done(self):
        pass


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


P = 1 / 6


class FleetTest(unittest.IsolatedAsyncioTestCase):
    async def start(self, route, robots=2, names=None, **kw):
        self.m = FakeModel(route)
        kw.setdefault("phase_hold_ms", 0)
        self.b = fleet.OraFleetBackend(self.m, robots=robots, log_text=False, **kw)
        self.addCleanup(self.b.sched.stop)
        out = []
        for name in (names if names is not None else "ab"[:robots]):
            s = await self.b.open_session(SimpleNamespace(prompt="task", seed=1))
            s.slot["name"] = name
            out.append(s)
        return out

    @staticmethod
    async def infer(session, o):
        return [e async for e in session.infer(o)]

    @staticmethod
    def kinds(events):
        return [e.kind for e in events]

    async def idle(self):
        for _ in range(200):
            await asyncio.sleep(0.005)
            with self.b.sched._cv:
                if not any(self.b.sched._queues.values()):
                    return

    async def test_two_robots_keep_their_own_state(self):
        a, b = await self.start(lambda s: "action", speculate=False)
        ea, eb = await asyncio.gather(self.infer(a, obs(1)), self.infer(b, obs(2)))
        await self.infer(a, obs(3))
        self.assertEqual(self.kinds(ea), ["BackendRouteEvent", "BackendActionResult", "BackendDebugEvent"])
        self.assertEqual(ea[1].kw["actions"], ["a"])
        self.assertEqual(eb[1].kw["actions"], ["b"])
        self.assertEqual((a.slot["acted"], b.slot["acted"]), (2, 1))

    async def test_operator_chat_is_a_text_turn_on_the_observation_then_text_alone(self):
        (a,) = await self.start(lambda s: "action", robots=1)
        await self.infer(a, obs(1))
        e = [x async for x in a.infer_chat(chat(2))]
        self.assertEqual(self.kinds(e), ["BackendRouteEvent"] + ["BackendTextDeltaEvent"] * 3)
        self.assertEqual(e[0].route, Route.TEXT)
        e = [x async for x in a.infer_chat(chat(3, "and now?", thinking=False))]
        self.assertEqual(self.kinds(e), ["BackendRouteEvent"] + ["BackendTextDeltaEvent"] * 3)
        chats = [x for x in self.m.log if x[1] in ("chat", "text options")]
        keep = dict(temperature=None, top_k=None, keep_done=False)       # task-done is not a chat token
        self.assertEqual(chats, [("a", "chat", 2, "what do you see?", "think"), ("a", "text options", keep),
                                 ("a", "chat", None, "and now?", "direct"), ("a", "text options", keep)])
        await self.infer(a, obs(4))                         # an action turn ends the chat
        await self.idle()
        [x async for x in a.infer_chat(chat(5))]
        self.assertEqual([x for x in self.m.log if x[1] == "chat"][-1], ("a", "chat", 5, "what do you see?", "think"))
        self.assertEqual(a.stats["late"], 0)

    async def test_operator_chat_rolls_back_a_predicted_turn_and_its_frame_is_computed_ahead(self):
        (a,) = await self.start(lambda s: "text" if s["observed"] == 1 else "action", robots=1)
        await self.infer(a, obs(1))
        await self.idle()                                   # the frame's turn was computed ahead
        self.assertIsNotNone(a.spec)
        [x async for x in a.infer_chat(chat(1))]
        at = next(i for i, x in enumerate(self.m.log) if x[1] == "chat")
        self.assertEqual(self.m.log[at - 1], ("a", "restore"))          # ... and is not the operator's message
        self.assertEqual(a.stats["spec_misses"], 1)
        await self.idle()                                   # the message's frame comes again: its turn, ahead
        n = len(self.m.log)
        e = await self.infer(a, obs(1))
        self.assertEqual(e[1].kw["timing"]["speculative"], 1.0)
        self.assertEqual((len(self.m.log), a.stats["spec_hits"]), (n, 1))
        [x async for x in a.infer_chat(chat(2))]
        await self.idle()
        e = await self.infer(a, obs(3))                     # another frame after a chat: the capsule is restored
        self.assertNotIn("speculative", e[1].kw["timing"])
        self.assertEqual(self.m.log[-3:], [("a", "restore"), ("a", "observe", 3), ("a", "act")])

    async def test_chat_runs_between_another_robots_requests(self):
        a, b = await self.start(lambda s: "action", speculate=False)
        await self.infer(a, obs(1))
        ea, eb = await asyncio.gather(self.collect_chat(a, chat(2)), self.infer(b, obs(3)))
        self.assertEqual(self.kinds(ea), ["BackendRouteEvent"] + ["BackendTextDeltaEvent"] * 3)
        self.assertEqual(eb[1].kw["actions"], ["b"])

    @staticmethod
    async def collect_chat(session, c):
        return [x async for x in session.infer_chat(c)]

    async def test_text_top_k_outside_the_sampler_is_refused_where_it_arrives(self):
        (a,) = await self.start(lambda s: "action", robots=1, speculate=False)
        self.m.text_T, self.m.text_k = 0.1, 10
        self.b.text_top_k_max = 64
        ran = len(self.m.log)
        for o in (obs(1, text_top_k=80), obs(1, top_k=0), obs(1, top_k=100, temperature=0.5)):
            with self.assertRaisesRegex(ValueError, "top 1 to 64"):
                await self.infer(a, o)
        self.assertEqual(len(self.m.log), ran)                                  # nothing ran
        e = await self.infer(a, obs(1, text_top_k=64, text_temperature=0.5))    # inside the range: served
        self.assertEqual(self.kinds(e), ["BackendRouteEvent", "BackendActionResult", "BackendDebugEvent"])
        # an operator's message is checked like an observation, with its frame's options or (no frame) its own
        ran = len(self.m.log)
        c = chat(1)
        c.observation.text_top_k = 80
        with self.assertRaisesRegex(ValueError, "top 1 to 64"):
            await self.collect_chat(a, c)
        own = SimpleNamespace(text="hello", observation=None, attachment=None, enable_thinking=True,
                              text_temperature=0.3, text_top_k=80)
        self.b.host = FakeHost()
        with self.assertRaisesRegex(ValueError, "top 1 to 64"):
            await self.collect_chat(a, own)
        self.assertEqual(len(self.m.log), ran)

    async def test_the_debug_fields_report_what_this_backend_measures(self):
        (a,) = await self.start(lambda s: "action", robots=1, speculate=False)
        e = await self.infer(a, obs(1))
        timing, debug = e[1].kw["timing"], e[2].kw["fields"]
        self.assertEqual(debug["server.decode_ms"], timing["decode_ms"])       # the turn decoded its own action
        self.assertNotIn("server.prepare_ms", debug)                           # not separated here: not reported
        self.assertNotIn("prepare_ms", timing)
        self.assertGreaterEqual(timing["total_ms"], debug["server.turn_ms"])   # from the request's arrival

    async def test_a_held_chunk_reports_the_hold_in_the_servers_time(self):
        (a,) = await self.start(lambda s: "action", robots=1, speculate=False)
        a.lease.hold = lambda arrival: 0.03
        e = await self.infer(a, obs(1))
        timing = e[1].kw["timing"]
        self.assertEqual(timing["held_ms"], 30.0)
        self.assertGreaterEqual(timing["total_ms"], 30.0)

    async def test_the_last_fragment_of_a_text_turn(self):
        """A turn that ends on half a character sends what is left, with its token, as the official backend does;
        a turn that ends the task sends nothing after its text."""
        (a,) = await self.start(lambda s: "text", robots=1, speculate=False)
        m = self.m
        m.L.tok = SimpleNamespace(decode=lambda ids, skip_special_tokens: "".join("\ufffd" if i == 9 else "x" for i in ids))
        m.think_done = lambda: m.active["rounds"] >= 1

        def one_round():                                    # a character and half of the next, in one round
            m.active["rounds"] += 1
            return [1, 9]
        m.think_round = one_round
        for route, fragments in (("text", [((1,), "x"), ((9,), "\ufffd")]), ("done", [((1,), "x")])):
            m.think_end = lambda timing, route=route: SimpleNamespace(tokens=[1, 9], route=route)
            e = await self.infer(a, obs(1))
            sent = [(x.kw["tokens"] if "tokens" in x.kw else x.kw["token_ids"], x.kw["text"])
                    for x in e if x.kind == "BackendTextDeltaEvent"]
            self.assertEqual(sent, fragments)
            self.assertEqual(self.kinds(e)[-1], "BackendTaskDoneEvent" if route == "done" else "BackendTextDeltaEvent")

    async def test_task_done_as_the_route_is_that_event_alone(self):
        (a,) = await self.start(lambda s: "done", robots=1, speculate=False)
        e = await self.infer(a, obs(1))
        self.assertEqual(self.kinds(e), ["BackendTaskDoneEvent"])              # no route before it, as the official
        self.assertEqual(e[0].args, ("done",))

    async def test_decode_options_are_the_observations_then_the_common_ones_then_the_servers(self):
        (a,) = await self.start(lambda s: "text" if s["observed"] in (1, 3) else "action", robots=1, speculate=False)
        await self.infer(a, obs(1))                                             # nothing given: the server's
        await self.infer(a, obs(2, temperature=0.3, top_k=7))                   # the common fields
        await self.infer(a, obs(3, temperature=0.3, top_k=7, text_temperature=0.1, text_top_k=10))
        await self.infer(a, obs(4, temperature=0.3, action_temperature=0.6))
        await self.infer(a, obs(5, action_top_k=25))                            # the model's own top-k
        self.assertEqual(self.m.sampling, [(0.05, None), (0.3, None), (0.3, None), (0.6, None), (0.05, None)])
        self.assertEqual([x[2] for x in self.m.log if x[1] == "text options"],
                         [dict(temperature=0.1, top_k=10, keep_done=True)])
        # another action top-k is the turn's own: its slots run for it alone, the model's stays what it is
        self.assertEqual([x for x in self.m.log if x[1] == "act"], [("a", "act", 7), ("a", "act"), ("a", "act")])

    async def test_a_policy_without_its_drafter_decodes_text_serially(self):
        (a,) = await self.start(lambda s: "text" if s["observed"] == 1 else "action", robots=1, speculate=False)
        self.m.drafter = None

        def think(on_tokens=None, timing=None, **options):
            self.m.log.append(("a", "serial", options))
            on_tokens([7]); on_tokens([7])
            return SimpleNamespace(tokens=[7, 7], route="text")
        self.m.think = think
        e = await self.infer(a, obs(1, text_temperature=0.4, text_top_k=3))
        self.assertEqual(self.kinds(e), ["BackendRouteEvent"] + ["BackendTextDeltaEvent"] * 2)
        self.assertIn(("a", "serial", dict(temperature=0.4, top_k=3, keep_done=True)), self.m.log)
        self.assertFalse([x for x in self.m.log if x[1] == "round"])

    async def test_a_turn_with_its_own_action_top_k_is_not_shared(self):
        a, b = await self.start(lambda s: "action", speculate=False)
        ea, eb = await asyncio.gather(self.infer(a, obs(1, action_top_k=5)), self.infer(b, obs(2)))
        self.assertEqual((ea[1].kw["actions"], eb[1].kw["actions"]), (["a"], ["b"]))
        self.assertIn(("a", "act", 5), self.m.log)
        self.assertFalse([x for x in self.m.log if x[0] == "batch"])

    async def test_chat_with_media_is_the_adapters_turn(self):
        host = FakeHost()
        (a,) = await self.start(lambda s: "action", robots=1, host=host)
        self.assertTrue(self.b.supports_chat_attachments and self.b.supports_assistant_prefill)
        upload = SimpleNamespace(text="what is in this picture?", observation=None, attachment=object(),
                                 enable_thinking=True, text_temperature=0.2, text_top_k=4)
        e = [x async for x in a.infer_chat(upload)]
        self.assertEqual(self.kinds(e), ["BackendRouteEvent"] + ["BackendTextDeltaEvent"] * 3)
        # the first turn of the episode: with the task prompt, within the context that is left
        self.assertEqual(host.calls, [("media", "what is in this picture?", "task", 1000 - 0 - 100 - 4)])
        self.assertIn(("a", "prefix", 6, ((0, 2, False), (2, 6, True)), "reply"), self.m.log)
        self.assertIn(("a", "text options", dict(temperature=0.2, top_k=4, keep_done=False)), self.m.log)
        with_frame = SimpleNamespace(text="and here?", observation=obs(3), attachment=object(), enable_thinking=True)
        [x async for x in a.infer_chat(with_frame)]
        self.assertEqual(host.calls[-1][2], None)                              # no prompt after the first turn
        await self.idle()                                                      # its frame is expected again
        e = await self.infer(a, obs(3))
        self.assertEqual(e[1].kw["timing"]["speculative"], 1.0)

    async def test_media_needs_the_adapter(self):
        (a,) = await self.start(lambda s: "action", robots=1)
        self.assertFalse(self.b.supports_chat_attachments or self.b.supports_assistant_prefill)
        with self.assertRaisesRegex(ValueError, "adapter"):
            [x async for x in a.infer_chat(SimpleNamespace(text="hi", observation=None, attachment=None))]
        with self.assertRaisesRegex(ValueError, "adapter"):
            await a.prefill_assistant(SimpleNamespace(reasoning="plan", observation=obs(1)))

    async def test_authored_plan_is_appended_after_its_observation(self):
        host = FakeHost()
        (a,) = await self.start(lambda s: "text" if s["observed"] == 1 else "action", robots=1, host=host)
        await self.infer(a, obs(1))
        await self.idle()                                                      # a predicted turn is pending
        tokens = await a.prefill_assistant(SimpleNamespace(reasoning="pick the mug", observation=obs(2)))
        self.assertEqual(tokens, (101, 102, 103))
        self.assertEqual(host.calls, [("suffix", "pick the mug", 100)])
        self.assertEqual(self.m.log[-3:], [("a", "restore"), ("a", "observe", 2), ("a", "authored", (101, 102, 103))])
        e = await self.infer(a, obs(3))                                        # the episode goes on
        self.assertEqual(e[1].kw["actions"], ["a"])

    async def test_proprioception_off_leaves_the_state_out(self):
        (a,) = await self.start(lambda s: "action", robots=1)
        await self.infer(a, obs(1, proprioception_enabled=False))
        await self.infer(a, obs(2, proprioception_enabled=True))
        self.assertEqual([x for x in self.m.log if x[1] == "observe"],
                         [("a", "observe", 1, "no state"), ("a", "observe", 2)])

    async def test_reasoning_turn_then_predicted_frame_is_served_from_the_speculative_turn(self):
        (a,) = await self.start(lambda s: "text" if s["observed"] == 1 else "action", robots=1)
        e = await self.infer(a, obs(1))
        self.assertEqual(self.kinds(e), ["BackendRouteEvent"] + ["BackendTextDeltaEvent"] * 3)
        await self.idle()                                   # the speculative turn ran
        n = len(self.m.log)
        e = await self.infer(a, obs(1))
        self.assertEqual(self.kinds(e), ["BackendRouteEvent", "BackendActionResult", "BackendDebugEvent"])
        self.assertEqual(e[1].kw["timing"]["speculative"], 1.0)
        self.assertEqual(len(self.m.log), n)                # nothing ran for the request
        self.assertEqual(a.stats["spec_hits"], 1)

    async def test_speculative_turn_reports_its_own_sessions_state(self):
        a, b = await self.start(lambda s: "text" if (s["name"], s["observed"]) == ("a", 1) else "action")
        await self.infer(a, obs(1))
        await self.idle()                                   # a: reasoning turn, then the predicted turn (2 observes)
        for v in (2, 3, 4):
            await self.infer(b, obs(v))                     # the model is bound to b now
        e = await self.infer(a, obs(1))
        self.assertEqual(e[1].kw["timing"]["speculative"], 1.0)
        self.assertEqual(e[2].kw["fields"]["server.resident_tokens"], 2)

    async def test_failed_prediction_rolls_back_before_the_retry(self):
        (a,) = await self.start(lambda s: "text" if s["observed"] == 1 else "action", robots=1)
        self.m.fail_act = RuntimeError("failed action")
        with self.assertLogs(fleet.__name__, level="WARNING"):
            await self.infer(a, obs(1))
            await self.idle()
        self.assertEqual(self.m.log[-1], ("a", "restore"))
        self.assertIsNone(a.spec)
        self.assertEqual((a.slot["observed"], a.slot["acted"]), (1, 0))
        self.m.fail_act = None
        e = await self.infer(a, obs(1))
        self.assertEqual(e[1].kw["actions"], ["a"])
        self.assertNotIn("speculative", e[1].kw["timing"])

    async def test_failed_restore_blocks_the_episode_until_reset(self):
        a, b = await self.start(lambda s: "text" if (s["name"], s["observed"]) == ("a", 1) else "action")
        self.m.fail_act = RuntimeError("failed action")
        self.m.fail_restore = RuntimeError("failed restore")
        with self.assertLogs(fleet.__name__, level="WARNING"):
            await self.infer(a, obs(1))
            await self.idle()
        self.m.fail_act = None
        n = len(self.m.log)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "failed restore"):
                await self.infer(a, obs(1))
        self.assertEqual(len(self.m.log), n)                # nothing ran on the unknown state
        e = await self.infer(b, obs(2))                     # the other robot is served as before
        self.assertEqual(e[1].kw["actions"], ["b"])
        self.m.fail_restore = None
        await a.reset()
        e = await self.infer(a, obs(1))                     # a new episode
        self.assertEqual(e[0].route, Route.TEXT)

    async def test_another_frame_restores_the_capsule_and_recomputes(self):
        (a,) = await self.start(lambda s: "text" if s["observed"] == 1 else "action", robots=1)
        await self.infer(a, obs(1))
        await self.idle()
        e = await self.infer(a, obs(2))
        self.assertEqual(self.m.log[-3:], [("a", "restore"), ("a", "observe", 2), ("a", "act")])
        self.assertEqual((a.slot["observed"], a.slot["acted"]), (2, 1))
        self.assertNotIn("speculative", e[1].kw["timing"])
        self.assertEqual(a.stats["spec_misses"], 1)

    async def test_another_frame_cancels_a_speculative_turn_in_flight(self):
        (a,) = await self.start(lambda s: "text" if s["observed"] == 1 else "action", robots=1)
        await self.infer(a, obs(1))
        self.m.gate = threading.Event()                     # the speculative observe() blocks
        for _ in range(200):
            await asyncio.sleep(0.005)
            if a.spec_turn is not None and a.spec_turn.started:
                break
        task = asyncio.create_task(self.infer(a, obs(2)))
        await asyncio.sleep(0.02)
        self.m.gate.set()
        e = await task
        self.assertEqual(a.stats["spec_cancelled"], 1)
        self.assertEqual([x[1:] for x in self.m.log[-4:]], [("observe", 1), ("restore",), ("observe", 2), ("act",)])
        self.assertEqual(e[1].kw["actions"], ["a"])

    async def test_predicted_frame_arriving_during_the_speculative_turn_waits_for_it(self):
        (a,) = await self.start(lambda s: "text" if s["observed"] == 1 else "action", robots=1)
        await self.infer(a, obs(1))
        self.m.gate = threading.Event()
        for _ in range(200):
            await asyncio.sleep(0.005)
            if a.spec_turn is not None and a.spec_turn.started:
                break
        task = asyncio.create_task(self.infer(a, obs(1)))
        await asyncio.sleep(0.02)
        self.m.gate.set()
        e = await task
        self.assertEqual(e[1].kw["timing"]["speculative"], 1.0)
        self.assertEqual(sum(1 for x in self.m.log if x[1] == "observe"), 2)   # the turn was computed once

    async def test_reset_discards_the_prediction(self):
        (a,) = await self.start(lambda s: "text" if s["observed"] == 1 else "action", robots=1)
        await self.infer(a, obs(1))
        await self.idle()
        await a.reset()
        self.assertIsNone(a.spec)
        e = await self.infer(a, obs(1))                     # a new episode: its opening turn, not the old action
        self.assertEqual(self.kinds(e)[0], "BackendRouteEvent")
        self.assertEqual(e[0].route, Route.TEXT)

    async def test_action_request_runs_between_another_robots_reasoning_rounds(self):
        a, b = await self.start(lambda s: "text" if s["name"] == "a" else "action", speculate=False)
        await self.infer(b, obs(9))                         # b is playing chunks now (not waiting)
        self.m.gate = threading.Event()
        ta = asyncio.create_task(self.infer(a, obs(1)))     # blocks in its observe()
        await asyncio.sleep(0.02)
        tb = asyncio.create_task(self.infer(b, obs(2)))     # an action request with a deadline
        await asyncio.sleep(0.02)
        self.m.gate.set()
        await asyncio.gather(ta, tb)
        order = [x[:2] for x in self.m.log[1:] if x[1] != "restore"]
        i = order.index(("b", "observe"), 1)
        self.assertEqual(order[i:i + 2], [("b", "observe"), ("b", "act")])
        self.assertLess(i, len(order) - 2)                  # some of a's rounds came after b's request
        self.assertEqual(sum(1 for x in order if x == ("a", "round")), 3)

    async def test_tail_stays_on_the_bound_session_without_shared_observations(self):
        """A program that can run a tail on parked state is asked to only where observations are shared too (their
        preparation is what captured the tail graphs)."""
        a, b = await self.start(lambda s: "action", speculate=False)
        self.m.act_finish_parked = lambda s: self.fail("the parked tail, on a server that does not share observations")
        await self.infer(a, obs(1))
        await self.infer(b, obs(2))
        self.b.sched.expect("third", self.b.sched.clock() + 60)
        n = len(self.m.log)
        self.m.gate = threading.Event()
        ta = asyncio.create_task(self.infer(a, obs(3)))
        await asyncio.sleep(0.02)
        tb = asyncio.create_task(self.infer(b, obs(4)))
        await asyncio.sleep(0.02)
        self.m.gate.set()
        await asyncio.gather(ta, tb)
        await self.idle()
        log = self.m.log[n:]
        self.assertEqual(log[2][:2], ("batch", ("a", "b")))
        self.assertEqual(sorted(log[3:]), [("a", "tail"), ("b", "tail")])
        self.assertEqual(self.b.fleet.shared.get("observe"), None)

    async def test_action_turns_waiting_together_share_one_batch(self):
        a, b = await self.start(lambda s: "action", speculate=False)
        await self.infer(a, obs(1))
        await self.infer(b, obs(2))                         # both robots play chunks now (their turns have deadlines)
        self.b.sched.expect("third", self.b.sched.clock() + 60)   # a loaded server: turns share when they can
        n = len(self.m.log)
        self.m.gate = threading.Event()                     # a's observe() blocks until both requests are queued
        ta = asyncio.create_task(self.infer(a, obs(3)))
        await asyncio.sleep(0.02)
        tb = asyncio.create_task(self.infer(b, obs(4)))
        await asyncio.sleep(0.02)
        self.m.gate.set()
        ea, eb = await asyncio.gather(ta, tb)
        await self.idle()
        log = self.m.log[n:]
        self.assertEqual([x[:2] for x in log[:3]], [("a", "observe"), ("b", "observe"), ("batch", ("a", "b"))])
        self.assertEqual(sorted(log[3:]), [("a", "tail"), ("b", "tail")])
        self.assertEqual((ea[1].kw["timing"]["shared"], eb[1].kw["timing"]["shared"]), (2.0, 2.0))
        self.assertEqual((ea[1].kw["actions"], eb[1].kw["actions"]), (["a"], ["b"]))
        self.assertEqual(self.kinds(ea), ["BackendRouteEvent", "BackendActionResult", "BackendDebugEvent"])
        for e in (ea, eb):                                  # the shared stage decoded for both: no turn's own time
            self.assertNotIn("decode_ms", e[1].kw["timing"])
            self.assertNotIn("server.decode_ms", e[2].kw["fields"])
        await self.infer(a, obs(5))                         # the tail ran before the session's next turn
        self.assertTrue(a.slot["tail"])

    async def test_phase_is_placed_against_a_robot_whose_request_is_being_served(self):
        a, b = await self.start(lambda s: "action", speculate=False, phase_hold_ms=60)
        await self.infer(b, obs(1))                         # b plays chunks: its requests come one period apart
        self.m.gate = threading.Event()
        tb = asyncio.create_task(self.infer(b, obs(2)))     # b's request is being served (blocked in observe())
        await asyncio.sleep(0.02)
        self.assertEqual(self.b.sched.expected(a.slot), [])            # no longer "expected" ...
        self.assertEqual(self.b.beats(a), [b.beat])                    # ... but its grid is known
        self.m.gate.set()
        await tb
        self.m.gate = None
        seen = []
        with patch("flashrt_nexus.fleet.place_phase", lambda now, others, *rest: seen.append(list(others)) or 0.0):
            await self.infer(a, obs(3))                     # a's first chunk has no deadline: its phase is chosen
        self.assertEqual(seen, [[b.beat]])
        self.assertIsNotNone(a.beat)
        await b.close()
        self.assertEqual(self.b.beats(a), [])

    async def test_requests_after_a_chunk_played_from_rest(self):
        (a,) = await self.start(lambda s: "action", robots=1, speculate=False, turnaround_ms=12, startup_ms=37)
        clock = self.b.sched.clock = Clock(100.0)
        await self.infer(a, obs(1))                         # the first chunk reaches a robot at rest
        self.assertAlmostEqual(self.b.sched.expected()[0], 100.012)    # its next observation is captured at once
        self.assertAlmostEqual(a.beat, 100.049)                        # the chunk starts 37 ms later: the grid
        clock.t = 100.020
        await self.infer(a, obs(2))                         # that request: the turnaround is measured ...
        self.assertAlmostEqual(a.turnaround, 0.8 * 0.012 + 0.2 * 0.020)
        self.assertAlmostEqual(a.beat, 100.049)                        # ... and it is not on the grid
        self.assertAlmostEqual(self.b.sched.expected()[0], 100.020 + P + 0.037)
        clock.t = 100.020 + P + 0.045
        await self.infer(a, obs(3))                         # the next one: a period and the startup later
        self.assertAlmostEqual(a.startup, 0.8 * 0.037 + 0.2 * 0.045)
        self.assertAlmostEqual(a.beat, clock.t)
        self.assertAlmostEqual(self.b.sched.expected()[0], clock.t + P)
        self.assertEqual(a.stats["late"], 0)

    async def test_chunk_that_comes_after_the_previous_one_ended_starts_from_rest(self):
        (a,) = await self.start(lambda s: "action", robots=1, speculate=False)
        clock = self.b.sched.clock = Clock(100.0)
        for t, v in ((100.0, 1), (100.02, 2), (100.25, 3)):
            clock.t = t
            await self.infer(a, obs(v))                     # the robot plays chunks
        clock.t = 100.25 + P
        self.m.hook = lambda: setattr(clock, "t", clock.t + 0.2)       # this request takes 200 ms: the robot waits
        await self.infer(a, obs(4))
        done = 100.25 + P + 0.2
        self.assertEqual(a.stats["late"], 1)
        self.assertAlmostEqual(self.b.sched.expected()[0], done + a.turnaround)
        self.assertAlmostEqual(a.beat, done + a.turnaround + a.startup)

    async def test_reasoning_robot_has_no_phase(self):
        a, b = await self.start(lambda s: "text" if (s["name"], s["observed"]) == ("b", 2) else "action",
                                speculate=False)
        await self.infer(b, obs(1))
        self.assertEqual(len(self.b.beats(a)), 1)
        await self.infer(b, obs(2))                         # b stops to reason: the next chunk sets its phase anew
        self.assertEqual(self.b.beats(a), [])

    async def shared_turn(self, a, b):
        """Both robots' action turns in one batch (as test_action_turns_waiting_together_share_one_batch)."""
        await self.infer(a, obs(1))
        await self.infer(b, obs(2))
        self.b.sched.expect("third", self.b.sched.clock() + 60)
        self.m.gate = threading.Event()
        ta = asyncio.create_task(self.infer(a, obs(3)))
        await asyncio.sleep(0.02)
        tb = asyncio.create_task(self.infer(b, obs(4)))
        await asyncio.sleep(0.02)
        self.m.gate.set()
        out = await asyncio.gather(ta, tb)
        self.m.gate = None
        return out

    async def test_failed_tail_blocks_the_episode_until_reset(self):
        a, b = await self.start(lambda s: "action", speculate=False)
        self.m.fail_tail = "a"
        with self.assertLogs(fleet.__name__, level="WARNING"):
            ea, eb = await self.shared_turn(a, b)             # the actions went out; a's tail rows fail afterwards
            await self.idle()
        self.assertEqual((ea[1].kw["timing"]["shared"], eb[1].kw["timing"]["shared"]), (2.0, 2.0))
        self.assertIsNotNone(a.failed)
        self.assertIsNone(b.failed)
        self.m.fail_tail = None
        n = len(self.m.log)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "failed tail"):
                await self.infer(a, obs(5))
        self.assertEqual(len(self.m.log), n)                # nothing ran on the half-written turn
        e = await self.infer(b, obs(6))                     # the other robot is served as before
        self.assertEqual(e[1].kw["actions"], ["b"])
        await a.reset()
        e = await self.infer(a, obs(7))
        self.assertEqual(e[1].kw["actions"], ["a"])

    async def test_failed_open_returns_the_slot(self):
        (a,) = await self.start(lambda s: "action", robots=2, speculate=False, names="a")
        self.m.fail_reset = RuntimeError("failed reset")
        with self.assertRaisesRegex(RuntimeError, "failed reset"):
            await self.b.open_session(SimpleNamespace(prompt="t", seed=1))
        self.assertEqual((len(self.b.free), self.b.live), (1, [a]))
        self.m.fail_reset = None
        c = await self.b.open_session(SimpleNamespace(prompt="t", seed=1))      # the slot is there again
        c.slot["name"] = "c"
        e = await self.infer(c, obs(1))
        self.assertEqual(e[1].kw["actions"], ["c"])
        self.assertEqual((len(self.b.free), len(self.b.live)), (0, 2))

    async def test_cancelled_open_returns_the_slot_after_the_worker_is_done_with_it(self):
        (a,) = await self.start(lambda s: "action", robots=2, speculate=False, names="a")
        self.m.reset_gate = threading.Event()               # the new session's reset blocks on the worker
        task = asyncio.create_task(self.b.open_session(SimpleNamespace(prompt="t", seed=1)))
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.sleep(0.05)
        self.assertEqual(len(self.b.free), 0)               # still with the worker: not handed out again
        self.m.reset_gate.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        for _ in range(200):
            if len(self.b.free) == 1:
                break
            await asyncio.sleep(0.005)
        self.assertEqual((len(self.b.free), self.b.live), (1, [a]))
        self.m.reset_gate = None
        await self.b.open_session(SimpleNamespace(prompt="t", seed=1))

    async def test_the_action_goes_out_before_anything_waits_for_the_device(self):
        from flashrt_nexus.stage_scheduler import Unit
        m, order = FakeModel(lambda s: "action"), []
        read = m.sampling_state
        m.sampling_state = lambda: order.append("read") or read()      # (the real one waits for the device)
        s = m.new_session()
        s["name"] = "a"
        m.activate(s)
        gen = fleet.OraProvider(m, 1).turn(SimpleNamespace(unit=lambda name, klass=None: Unit(name, klass),
                                                           answered=lambda: order.append("answer marked")),
                                           fleet.OraClient("task"), (np.array([1]),), np.array([1]),
                                           lambda kind, **f: order.append(kind))
        self.assertEqual((next(gen).kind, order), ("act", ["route", "read"]))     # observe ran; the action stage is next
        with self.assertRaises(StopIteration):
            gen.send(None)                                  # alone: act(), whose last rows are still running
        # the action is out and the scheduler is told so before anything reads the device
        self.assertEqual(order[2:], ["action", "answer marked", "read", "debug"])

    async def test_close_frees_the_session(self):
        (a,) = await self.start(lambda s: "action", robots=1, speculate=False)
        with self.assertRaises(RuntimeError):
            await self.b.open_session(SimpleNamespace(prompt="t", seed=1))
        await a.close()
        await self.b.open_session(SimpleNamespace(prompt="t", seed=1))


class SharingModel(FakeModel):
    """A model whose steady observations can run for several sessions at once (OraRtx.observe_batch)."""
    observe_batch_exact = True
    text_T, text_k = 0.0, 10

    def __init__(self, route):
        super().__init__(route)
        self.prep = SimpleNamespace(frames=[np.zeros(1)])

    def observe_batch_ok(self, n):
        return 2 <= n <= 4

    def act_finish_parked(self, s):
        assert self.active is not s
        s["tail"] = True
        self.log.append((s["name"], "tail"))

    tail_batch_exact = False                                 # (TailSharingModel: the tails in one pass too)

    def tail_batch_ok(self, n):
        return 2 <= n <= 4

    def act_finish_batch(self, sessions):
        assert all(self.active is not s for s in sessions)
        for s in sessions:
            s["tail"] = True
        self.log.append(("tail batch", tuple(sorted(s["name"] for s in sessions))))

    def wait(self):
        pass

    def observe_batch(self, sessions, images, states, timing=None, reuse=None, info=None):
        timing.update(vision_ms=0, prefill_ms=0, route_ms=0)
        self.active = None
        self.log.append(("observe batch", tuple(s["name"] for s in sessions), tuple(int(im[0][0]) for im in images),
                         tuple(reuse)))
        out = []
        for s in sessions:
            s["observed"] += 1
            out.append(self.route(s))
            info.append(dict(sampling=(0.05, 0), preserved_len=s["observed"], turn_rows=1, t_base=0.05))
        return out


class SharedObservationTest(unittest.IsolatedAsyncioTestCase):
    """Steady observations that wait together run in one call of the model (provider stage "observe", shared);
    alone, on an episode's first turn or with their own sampling they are ordinary turns."""
    infer, kinds, idle = staticmethod(FleetTest.infer), staticmethod(FleetTest.kinds), FleetTest.idle

    model_class = None

    async def start(self, route, names="abc", **kw):
        self.m = (self.model_class or SharingModel)(route)
        kw.setdefault("phase_hold_ms", 0)
        kw.setdefault("budget_ms", 5000)                     # (deadlines play no part in these tests)
        self.b = fleet.OraFleetBackend(self.m, robots=len(names), log_text=False, speculate=False, **kw)
        self.addCleanup(self.b.sched.stop)
        self.b.sched.expect("another", self.b.sched.clock() + 600)   # a loaded server: turns share when they can
        self.b.sched.policy.share_first = "always"           # (nor does the worker's load: DeadlinePolicy)
        out = []
        for name in names:
            s = await self.b.open_session(SimpleNamespace(prompt="task", seed=1))
            s.slot["name"] = name
            out.append(s)
        return out

    async def together(self, block, others, first=10):
        """others' requests queued while the worker is held in block's (first-turn) observe()."""
        self.m.gate = threading.Event()
        tb = asyncio.create_task(self.infer(block, obs(99)))
        await asyncio.sleep(0.02)
        tasks = []
        for i, s in enumerate(others):
            tasks.append(asyncio.create_task(self.infer(s, obs(first + i))))
            await asyncio.sleep(0.01)
        self.m.gate.set()
        out = await asyncio.gather(*tasks)
        await tb
        await self.idle()
        return out

    async def test_the_stage_is_declared_shared(self):
        await self.start(lambda s: "action")
        self.assertEqual(self.b.fleet.shared["observe"], (2, 3, 4))
        self.assertEqual(self.b.sched.join_from["observe"], "arrive")
        self.assertEqual(self.b.sched.join_from["act"], "observe")

    async def test_steady_observations_that_wait_together_run_as_one(self):
        a, b, c = await self.start(lambda s: "action")
        await self.infer(a, obs(1))                          # first turns: each alone, with its task prompt
        await self.infer(b, obs(2))
        n = len(self.m.log)
        ea, eb = await self.together(c, (a, b))
        log = [x for x in self.m.log[n:] if x[0] != "c"]
        self.assertEqual(log[0], ("observe batch", ("a", "b"), (10, 11), (False, False)))
        self.assertEqual(log[1][0], "batch")                 # ... and their action turns share theirs (with the
        self.assertLessEqual({"a", "b"}, set(log[1][1]))     # robot that held the worker, if it is there by then)
        self.assertLessEqual({("a", "tail"), ("b", "tail")}, set(log[2:]))
        self.assertFalse([x for x in log if x[1] == "observe"])
        self.assertEqual(self.kinds(ea), ["BackendRouteEvent", "BackendActionResult", "BackendDebugEvent"])
        self.assertEqual((ea[1].kw["actions"], eb[1].kw["actions"]), (["a"], ["b"]))
        self.assertEqual(ea[1].kw["timing"]["observed_with"], 2.0)
        self.assertGreaterEqual(ea[1].kw["timing"]["shared"], 2.0)
        self.assertEqual((a.slot["observed"], b.slot["observed"], a.slot["acted"], b.slot["acted"]), (2, 2, 2, 2))
        self.assertEqual(self.b.sched.measured.get("observex2"), 1)

    async def test_tails_of_a_shared_action_turn_run_as_one(self):
        """Where the program says the tails of several robots in one pass leave each robot its own state, they are
        a shared stage too: one call after the shared action turn."""
        self.model_class = type("TailSharingModel", (SharingModel,), {"tail_batch_exact": True})
        a, b, c = await self.start(lambda s: "action")
        self.assertEqual(self.b.fleet.shared["tail"], (2, 3, 4))
        await self.infer(a, obs(1))
        await self.infer(b, obs(2))
        n = len(self.m.log)
        await self.together(c, (a, b))
        log = [x for x in self.m.log[n:] if x[0] != "c"]
        tails = [x for x in log if x[0] == "tail batch"]
        self.assertEqual(len(tails), 1)
        self.assertLessEqual({"a", "b"}, set(tails[0][1]))
        self.assertFalse([x for x in log if x[1:] == ("tail",) and x[0] in "ab"])
        self.assertTrue(a.slot["tail"] and b.slot["tail"])
        await self.infer(a, obs(20))                         # ... and the robots go on
        self.assertEqual(self.b.sched.measured.get("tailx2", 0) + self.b.sched.measured.get("tailx3", 0), 1)

    async def test_the_loaded_model_says_whether_its_observations_are_shared(self):
        """The program's class can share observations, the model that was loaded takes none (the B200 program with
        the unquantized pair and its switch off): every observation is an ordinary turn, every tail its own
        session's, and the action turns share their passes as before."""
        def none(self, sessions, *a, **k):
            raise AssertionError("a shared observation on a model that takes none")
        self.model_class = type("OwnObservationsModel", (SharingModel,), {
            "tail_batch_exact": True, "observe_batch_ok": lambda self, n: False, "observe_batch": none})
        a, b, c = await self.start(lambda s: "action")
        self.assertEqual(self.b.fleet.shared, {"act": (2, 3, 4)})
        self.assertEqual((self.b.provider.obs_sizes, self.b.provider.tail_sizes), ((), ()))
        await self.infer(a, obs(1))
        await self.infer(b, obs(2))
        n = len(self.m.log)
        ea, eb = await self.together(c, (a, b))
        log = [x for x in self.m.log[n:] if x[0] != "c"]
        self.assertLessEqual({("a", "observe", 10), ("b", "observe", 11)}, set(log))
        self.assertFalse([x for x in log if x[0] in ("observe batch", "tail batch")])
        self.assertTrue([x for x in log if x[0] == "batch" and {"a", "b"} <= set(x[1])])
        self.assertLessEqual({("a", "tail"), ("b", "tail")}, set(log))
        self.assertEqual((ea[1].kw["actions"], eb[1].kw["actions"]), (["a"], ["b"]))
        self.assertEqual((ea[1].kw["timing"]["observed_with"], eb[1].kw["timing"]["observed_with"]), (1.0, 1.0))
        self.assertEqual((a.slot["observed"], b.slot["observed"], a.slot["acted"], b.slot["acted"]), (2, 2, 2, 2))

    async def test_a_steady_observation_alone_is_an_ordinary_turn(self):
        a, b, c = await self.start(lambda s: "action")
        await self.infer(a, obs(1))
        n = len(self.m.log)
        e = await self.infer(a, obs(2))
        self.assertEqual(self.m.log[n:n + 2], [("a", "observe", 2), ("a", "act")])
        self.assertEqual(e[1].kw["timing"]["observed_with"], 1.0)
        await self.infer(a, obs(2))                          # the same frames again: the tower output is reused
        self.assertEqual(a.client.vision.hits, 1)

    async def test_first_turns_and_requests_with_their_own_sampling_go_alone(self):
        a, b, c = await self.start(lambda s: "action")
        await self.infer(a, obs(1))
        n = len(self.m.log)
        self.m.gate = threading.Event()
        tc = asyncio.create_task(self.infer(c, obs(99)))
        await asyncio.sleep(0.02)
        ta = asyncio.create_task(self.infer(a, obs(3, action_temperature=0.3)))   # its own action temperature
        await asyncio.sleep(0.01)
        tb = asyncio.create_task(self.infer(b, obs(4)))                           # b's first turn
        await asyncio.sleep(0.01)
        self.m.gate.set()
        await asyncio.gather(ta, tb, tc)
        await self.idle()
        log = self.m.log[n:]
        self.assertFalse([x for x in log if x[0] == "observe batch"])
        self.assertIn(("a", "observe", 3), log)
        self.assertIn(("b", "observe", 4), log)
        e = await self.infer(a, obs(5))                      # ... and later requests of that episode too
        self.assertEqual(self.m.log[-2][:2], ("a", "observe"))

    async def test_a_text_route_goes_on_on_its_own_session(self):
        a, b, c = await self.start(lambda s: "text" if (s["name"], s["observed"]) == ("b", 2) else "action")
        await self.infer(a, obs(1))
        await self.infer(b, obs(2))
        n = len(self.m.log)
        ea, eb = await self.together(c, (a, b))
        log = [x for x in self.m.log[n:] if x[0] != "c"]
        self.assertEqual(log[0][:2], ("observe batch", ("a", "b")))
        self.assertEqual(self.kinds(ea), ["BackendRouteEvent", "BackendActionResult", "BackendDebugEvent"])
        self.assertEqual(self.kinds(eb), ["BackendRouteEvent"] + ["BackendTextDeltaEvent"] * 3)
        self.assertEqual(eb[0].route, Route.TEXT)
        self.assertEqual(sum(1 for x in log if x == ("b", "round")), 3)
        self.assertEqual((a.slot["acted"], b.slot["acted"], b.slot["rounds"]), (2, 1, 3))

    async def test_three_wait_together(self):
        a, b, c, d = await self.start(lambda s: "action", names="abcd")
        for s, v in ((a, 1), (b, 2), (c, 3)):
            await self.infer(s, obs(v))
        n = len(self.m.log)
        out = await self.together(d, (a, b, c))
        log = [x for x in self.m.log[n:] if x[0] != "d"]
        self.assertEqual(log[0], ("observe batch", ("a", "b", "c"), (10, 11, 12), (False, False, False)))
        self.assertEqual(log[1][0], "batch")
        self.assertLessEqual({"a", "b", "c"}, set(log[1][1]))
        self.assertEqual([e[1].kw["actions"] for e in out], [["a"], ["b"], ["c"]])


class OwnStateModel(SharingModel):
    """A model that checks, at every call, that the state it works on is the caller's and in the step the call
    belongs to: a robot's frames carry its session's number, an action turn follows that session's observation, a
    round belongs to a session inside a text turn, a tail to a session whose action turn went out."""
    tail_batch_exact = True

    def __init__(self, route):
        super().__init__(route)
        self.bad = []

    def need(self, ok, *what):
        if not ok:
            self.bad.append(what)
            raise AssertionError(what)

    def observe(self, images, state, **kw):
        s = self.active
        self.need(s is not None and int(images[0][0]) // 1000 == s["no"], "observe on", s and s["name"], int(images[0][0]))
        self.need(s.get("step", "idle") == "idle", "observe in step", s["name"], s.get("step"))
        r = super().observe(images, state, **kw)
        s["step"] = "act" if r == "action" else "text" if r == "text" else "idle"
        time.sleep(0.0005)
        return r

    def observe_batch(self, sessions, images, states, timing=None, reuse=None, info=None):
        for s, im in zip(sessions, images):
            self.need(int(im[0][0]) // 1000 == s["no"], "shared observe on", s["name"], int(im[0][0]))
            self.need(s.get("step", "idle") == "idle", "shared observe in step", s["name"], s.get("step"))
        out = super().observe_batch(sessions, images, states, timing=timing, reuse=reuse, info=info)
        for s, r in zip(sessions, out):
            s["step"] = "act" if r == "action" else "text" if r == "text" else "idle"
        time.sleep(0.0005)
        return out

    def act(self, timing, top_k=None):
        s = self.active
        self.need(s is not None and s.get("step") == "act", "act in step", s and s["name"], s and s.get("step"))
        s["step"] = "idle"
        return super().act(timing, top_k=top_k)

    def act_batch(self, sessions, timing=None):
        for s in sessions:
            self.need(s.get("step") == "act", "shared act in step", s["name"], s.get("step"))
            s["step"] = "tail"
        time.sleep(0.0005)
        return super().act_batch(sessions, timing=timing)

    def act_finish_parked(self, s):
        self.need(s.get("step") == "tail", "tail in step", s["name"], s.get("step"))
        s["step"] = "idle"
        super().act_finish_parked(s)

    def act_finish_batch(self, sessions):
        for s in sessions:
            self.need(s.get("step") == "tail", "shared tail in step", s["name"], s.get("step"))
            s["step"] = "idle"
        time.sleep(0.0005)
        super().act_finish_batch(sessions)

    def think_begin(self, **options):
        self.need(self.active is not None and self.active.get("step") == "text", "think_begin in step",
                  self.active and self.active["name"], self.active and self.active.get("step"))
        super().think_begin(**options)

    def think_round(self):
        s = self.active
        self.need(s is not None and s.get("step") == "text", "round in step", s and s["name"], s and s.get("step"))
        time.sleep(0.0003)
        return super().think_round()

    def think_end(self, timing):
        s = self.active
        self.need(s is not None and s.get("step") == "text", "think_end in step", s and s["name"], s and s.get("step"))
        s["step"] = "idle"
        return super().think_end(timing)


class OwnStateTest(unittest.IsolatedAsyncioTestCase):
    """Many robots, turns of every kind interleaved by the real scheduler: every model call works on the state of
    the robot it was made for."""

    async def test_every_call_works_on_its_own_session(self):
        import random
        for seed in range(6):
            rng = random.Random(seed)
            m = OwnStateModel(lambda s: "text" if (s["observed"] == 1 or s["flip"].random() < 0.08) else "action")
            b = fleet.OraFleetBackend(m, robots=7, log_text=False, speculate=bool(seed % 2), phase_hold_ms=0,
                                      budget_ms=5000)
            self.addCleanup(b.sched.stop)
            b.sched.policy.share_first = ("always", "loaded", "needed")[seed % 3]
            robots = []
            for i in range(7):
                r = await b.open_session(SimpleNamespace(prompt="task", seed=i))
                r.slot.update(name=f"r{i}", no=i, flip=random.Random(100 * seed + i))
                robots.append(r)

            async def run(i, r):
                got = []
                await asyncio.sleep(0.002 * i)
                for k in range(40):
                    ev = [e async for e in r.infer(obs(1000 * i + k))]
                    got.append(ev)
                    for e in ev:
                        if e.kind == "BackendActionResult":
                            assert e.kw["actions"] == [f"r{i}"], (seed, i, k, e.kw["actions"])
                    await asyncio.sleep(rng.random() * 0.003)
                return got
            out = await asyncio.gather(*(run(i, r) for i, r in enumerate(robots)), return_exceptions=True)
            self.assertEqual(m.bad[:3], [], seed)
            self.assertEqual([repr(x)[:200] for x in out if isinstance(x, BaseException)][:2], [], seed)
            b.sched.stop()


class SharedObservationsByProgram(unittest.TestCase):
    """targets.shared_observations: `auto` shares only where the program class says a shared observation is a solo
    turn's bits; everywhere else the server is the one it was (same model, same stages)."""

    def test_auto_follows_the_class_and_on_the_program(self):
        spec = importlib.util.spec_from_file_location("targets_shared", ROOT / "examples" / "ora_robot" / "targets.py")
        targets = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = targets                  # (dataclasses look the module up while it is executed)
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(targets)

        class Exact:                                       # the B200 program
            observe_batch_exact = True

            def observe_batch(self):
                pass

        class ByBuild:                                     # the shared program: what its options give
            observe_batch_exact = property(lambda self: True)

            def observe_batch(self):
                pass

        class Without:
            pass
        ask = targets.shared_observations
        self.assertEqual([ask("auto", p) for p in (Exact, ByBuild, Without)], [True, False, False])
        self.assertEqual([ask("on", p) for p in (Exact, ByBuild, Without)], [True, True, False])
        self.assertEqual([ask("off", p) for p in (Exact, ByBuild, Without)], [False, False, False])


class CheckpointPairsByCard(unittest.TestCase):
    """targets.py: the checkpoint pairs a card is served with, the default first, as a launcher reads them."""
    FILE = ROOT / "examples" / "ora_robot" / "targets.py"
    ROWS = {(12, 0): ("sm120", "mixed"), (11, 0): ("sm110", "mixed"), (10, 0): ("sm100", "mixed", "fp8", "bf16"),
            (9, 0): ("sm90", "fp8", "mixed"), (8, 0): ("sm80", "mixed")}

    def shell(self, cap):
        return subprocess.run([sys.executable, str(self.FILE), cap], capture_output=True, text=True)

    def test_the_library_then_the_pairs_of_every_card(self):
        for cap, row in self.ROWS.items():
            out = self.shell(f"{cap[0]}.{cap[1]}")
            self.assertEqual((out.returncode, out.stdout.split()), (0, list(row)), cap)

    def test_the_unquantized_pair_is_the_b200s_and_no_cards_default(self):
        spec = importlib.util.spec_from_file_location("targets_pairs", self.FILE)
        targets = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = targets                  # (dataclasses look the module up while it is executed)
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(targets)
        self.assertEqual({t.capability: (t.library, *t.precisions) for t in targets.TARGETS}, self.ROWS)
        self.assertEqual([t.capability for t in targets.TARGETS if "bf16" in t.precisions], [(10, 0)])
        self.assertEqual({t.precisions[0] for t in targets.TARGETS}, {"mixed", "fp8"})
        self.assertEqual(targets.target_for((10, 0)).precisions[0], "mixed")

    def test_a_card_without_a_program_is_refused_by_name(self):
        out = self.shell("10.3")
        self.assertEqual((out.returncode, out.stdout), (1, ""))
        self.assertIn("no FlashRT Ora program for SM 10.3", out.stderr)


class ProgramByCard(unittest.TestCase):
    """provider.ora_model: the FlashRT program follows the card's architecture exactly (the hybrid libraries are
    built for sm_120a, sm_110a, sm_100a, sm_90a and sm_80, not for their neighbours)."""

    def model(self, cap, *given, **options):
        spec = importlib.util.spec_from_file_location("provider_by_card", ROOT / "examples" / "ora_robot" / "provider.py")
        mod = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(ROOT / "examples" / "ora_robot"), *sys.path]):
            spec.loader.exec_module(mod)
        sys.modules.pop("targets", None)
        torch = types.ModuleType("torch")
        torch.cuda = SimpleNamespace(get_device_capability=lambda device=None: cap)
        sm120 = types.ModuleType("flash_rt.models.ora.program_rtx")
        sm120.OraRtx = lambda *a, **k: "OraRtx"
        sm80 = types.ModuleType("flash_rt.models.ora.pipeline_rtx_sm80")
        sm80.OraRtxSm80 = lambda *a, **k: "OraRtxSm80"
        sm90 = types.ModuleType("flash_rt.models.ora.pipeline_rtx_sm90")
        sm90.OraRtxSm90 = lambda *a, **k: "OraRtxSm90"
        sm110 = types.ModuleType("flash_rt.models.ora.pipeline_thor")
        sm110.OraThor = lambda *a, **k: "OraThor"
        sm100 = types.ModuleType("flash_rt.models.ora.pipeline_sm100")
        sm100.OraSm100 = lambda *a, **k: ("OraSm100", a, k) if given else "OraSm100"
        mods = {"torch": torch, "flash_rt": Mock(), "flash_rt.models": Mock(), "flash_rt.models.ora": Mock(),
                sm120.__name__: sm120, sm80.__name__: sm80, sm90.__name__: sm90, sm110.__name__: sm110,
                sm100.__name__: sm100}
        with patch.dict(sys.modules, mods):
            return mod.ora_model(*(given or ("policy", "drafter")), **options)

    def test_the_program_is_given_the_checkpoints_and_no_precision(self):
        """Which pair a directory holds is in its config.json, the program's to read: the unquantized release goes
        to the B200 program as the quantized pairs do, and nothing here names a precision."""
        cameras = [(540, 960), (360, 640), (360, 640)]
        for pair in ("NVFP4", "FP8", "BF16"):
            policy, drafter = Path(f"models/Ora-{pair}"), Path(f"models/Ora-DFlash2-{pair}")
            program, args, options = self.model((10, 0), policy, drafter, camera_shapes=cameras, max_seq=32768,
                                                max_turn_rows=4096)
            self.assertEqual((program, args), ("OraSm100", (policy, drafter)), pair)
            self.assertEqual(options, dict(camera_shapes=cameras, device="cuda", max_seq=32768, max_turn_rows=4096))

    def test_each_architecture_gets_its_program(self):
        self.assertEqual(self.model((12, 0)), "OraRtx")
        self.assertEqual(self.model((11, 0)), "OraThor")
        self.assertEqual(self.model((10, 0)), "OraSm100")
        self.assertEqual(self.model((9, 0)), "OraRtxSm90")
        self.assertEqual(self.model((8, 0)), "OraRtxSm80")

    def test_other_architectures_are_refused(self):
        for cap in ((12, 1), (10, 3), (8, 6), (8, 9), (7, 5)):
            with self.assertRaisesRegex(RuntimeError, f"no FlashRT Ora program for SM {cap[0]}.{cap[1]}"):
                self.model(cap)


class TextDisplayTest(unittest.TestCase):
    """A text turn's tokens as the fragments the official backend shows."""

    def setUp(self):
        self.provider = provider
        words = {1: "<think>", 2: "\n", 3: "I see", 4: " a mug", 5: "</think>", 6: "<|im_end|>", 8: "\ufffd", 9: "é",
                 10: " \ufffd"}                              # 10: a space and the first bytes of a character

        def decode(ids, skip_special_tokens):
            out = "".join(words[i] for i in ids)
            return out.replace("\ufffd" + "é", "é")           # 8 then 9: one character in two tokens
        self.L = SimpleNamespace(think=1, done=7, im_end=6, tok=SimpleNamespace(decode=decode))

    def test_control_tokens_are_not_shown_and_nothing_after_the_stop(self):
        d = self.provider.TextDisplay(self.L)
        self.assertEqual(d.feed([1, 2, 3]), ((2, 3), "\nI see"))
        self.assertEqual(d.feed([4, 5]), ((4, 5), " a mug</think>"))
        self.assertIsNone(d.feed([6, 2]))                    # the stop token and the newline after it
        self.assertIsNone(d.feed([7]))

    def test_a_fragment_ends_at_a_complete_character(self):
        d = self.provider.TextDisplay(self.L)
        self.assertEqual(d.feed([3]), ((3,), "I see"))
        self.assertIsNone(d.feed([8]))                       # half a character: nothing yet
        self.assertEqual(d.feed([9]), ((8, 9), "é"))
        self.assertIsNone(d.flush())                         # everything was shown

    def test_what_is_left_at_the_end_of_the_turn_is_sent(self):
        d = self.provider.TextDisplay(self.L)
        self.assertEqual(d.feed([3]), ((3,), "I see"))
        self.assertIsNone(d.feed([8, 6]))                    # the turn stops on half a character
        self.assertEqual(d.flush(), ((8,), "\ufffd"))        # sent as the official backend sends its last delta
        self.assertIsNone(d.flush())

    def test_half_a_character_keeps_its_token_when_it_comes_with_whole_ones(self):
        """Tokens arrive a verify round at a time. The fragments are those of tokens that arrive singly (the
        official backend's): the token of half a character goes with the character, or with the last fragment."""
        d = self.provider.TextDisplay(self.L)
        self.assertEqual(d.feed([3, 4, 8]), ((3, 4), "I see a mug"))     # not (3, 4, 8): 8 shows nothing yet
        self.assertEqual(d.feed([9, 2]), ((8, 9, 2), "é\n"))
        d = self.provider.TextDisplay(self.L)
        self.assertEqual(d.feed([3, 8]), ((3,), "I see"))
        self.assertEqual(d.flush(), ((8,), "\ufffd"))                    # a fragment has its tokens: never ((), ...)
        d = self.provider.TextDisplay(self.L)
        self.assertEqual(d.feed([3, 8, 8]), ((3,), "I see"))             # two halves in a row
        self.assertEqual(d.flush(), ((8, 8), "\ufffd\ufffd"))
        # A token with whole text and half a character, at the end of a turn: its text went out with it, and the
        # half has no token left to go with. (The official backend builds a delta without tokens there, which its
        # event class refuses.)
        d = self.provider.TextDisplay(self.L)
        self.assertEqual(d.feed([3, 10]), ((3, 10), "I see "))
        self.assertIsNone(d.flush())


if __name__ == "__main__":
    unittest.main()
