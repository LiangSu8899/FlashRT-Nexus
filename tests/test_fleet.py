"""flashrt_nexus/fleet.py with a fake provider (no GPU): a stateless model whose whole request is one shared stage,
the other shape of provider than the Ora example's."""
import threading
import time
import unittest

from flashrt_nexus.fleet import ChunkClock, Fleet, LeaseClosed
from flashrt_nexus.stage_scheduler import ACTION, TEXT


class Session:
    def __init__(self, index, seed):
        self.index, self.seed, self.obs, self.count = index, seed, None, 0


class Provider:
    """`infer` after a free `stage` step; one call serves up to 4 sessions. Results name their session."""

    def __init__(self, shared=True):
        self.shared, self.active, self.calls, self.gate, self.fail_reset, self.closed = shared, None, [], None, None, False

    def describe(self):
        infer = {"shared": (2, 3, 4), "exact": True, "after": "stage"} if self.shared else {}
        return {"stages": {"stage": {}, "infer": infer}, "request": ("stage", "infer"),
                "estimates": {"stage": 0.0, "infer": 0.002, "inferx2": 0.003, "inferx3": 0.004, "inferx4": 0.005}}

    def open_session(self, seed):
        return Session(len(self.calls) + id(self) % 7, seed)

    def bind(self, session):
        self.active = session

    def reset(self, session, seed):
        if self.fail_reset is not None:
            raise self.fail_reset
        session.seed, session.count = seed, 0

    def snapshot(self):
        return self.active.count

    def restore(self, capsule):
        self.active.count = capsule

    def run_shared(self, stage, sessions):
        self.calls.append(tuple(s.obs for s in sessions))
        for s in sessions:
            s.count += 1
        return [("shared", s.obs, s.count) for s in sessions]

    def close(self):
        self.closed = True

    def turn(self, fleet, session, obs, emit):
        session.obs = obs
        if self.gate is not None:
            self.gate.wait(5)
        res = yield fleet.unit("infer")
        if res is None:
            assert self.active is session
            self.calls.append((obs,))
            session.count += 1
            res = ("alone", obs, session.count)
        emit(res)
        return "action"


class FleetTest(unittest.TestCase):
    def fleet(self, n=4, **kw):
        self.p = Provider(kw.pop("shared", True))
        f = Fleet(self.p, n, phase_hold_ms=0, **kw)
        self.addCleanup(f.close)
        return f

    def request(self, f, lease, obs, playing=True):
        got, done = [], threading.Event()
        a = lease.arrive()
        if playing:                                       # as if the client played chunks: the turn has a deadline
            a.waiting, a.due = False, f.sched.clock() + 1.0
        lease.submit(self.p.turn(f, lease.session, obs, got.append), a, "stage", on_done=lambda t: done.set())
        return got, done

    def test_the_providers_declaration_configures_the_scheduler(self):
        f = self.fleet()
        self.assertEqual(f.shared, {"infer": (2, 3, 4)})
        self.assertEqual((f.sched.max_share, f.sched.join_from["infer"], f.sched.request_kinds), (4, "stage", ("stage", "infer")))
        self.assertEqual((f.unit("infer").share, f.unit("stage").share, f.unit("infer", TEXT).klass), ("infer", None, TEXT))
        self.assertAlmostEqual(f.sched.service(), 0.002)
        g = Fleet(Provider(), 4, share=False)
        self.addCleanup(g.close)
        self.assertEqual((g.shared, g.unit("infer").share, g.sched.shared), ({}, None, {}))

    def test_requests_that_wait_together_are_one_call(self):
        f = self.fleet()
        leases = [f.take() for _ in range(4)]
        for i, l in enumerate(leases):
            l.reset(i)
        self.p.gate = threading.Event()                   # the first turn blocks until all four are queued
        reqs = [self.request(f, l, f"o{i}") for i, l in enumerate(leases)]
        time.sleep(0.05)
        self.p.gate.set()
        for _, done in reqs:
            self.assertTrue(done.wait(5))
        self.assertEqual([got[0][:2] for got, _ in reqs], [("shared", f"o{i}") for i in range(4)])   # each its own
        self.assertEqual(sorted(len(c) for c in self.p.calls), [4])
        self.assertEqual(f.sched.stats["shared_turns"], 4)

    def test_a_request_alone_runs_on_its_bound_session(self):
        f = self.fleet()
        a = f.take()
        a.reset(1)
        got, done = self.request(f, a, "x")
        self.assertTrue(done.wait(5))
        self.assertEqual((got, self.p.calls), ([("alone", "x", 1)], [("x",)]))

    def test_sessions_are_a_pool(self):
        f = self.fleet(2)
        a, b = f.take(), f.take()
        with self.assertRaisesRegex(RuntimeError, "all 2 sessions"):
            f.take()
        a.close()
        a.close()                                         # (closing twice is closing once)
        self.assertEqual((len(f.free), f.live), (1, [b]))
        c = f.take()
        self.assertIs(c.session, a.session)

    def test_a_client_has_its_own_clock(self):
        f = self.fleet(period_ms=500, budget_ms=300)
        slow, fast = f.take(), f.take(ChunkClock(0.1, 0.05))
        self.assertEqual((slow.clock.period, slow.clock.budget, fast.clock.period), (0.5, 0.3, 0.1))
        for l in (slow, fast):
            l.reset(0)
            first = l.arrive()
            self.assertTrue(first.waiting and first.due is None)       # nothing is due while the client is at rest
            l.delivered(first)
            nxt = l.arrive()
            self.assertAlmostEqual(nxt.due - nxt.at, l.clock.budget + l.clock.startup)   # the first request after rest
        self.assertEqual(len(f.beats(slow)), 1)
        fast.rest()
        self.assertEqual(f.beats(slow), [])

    def test_a_failed_reset_leaves_the_lease_to_be_closed(self):
        f = self.fleet(1)
        a = f.take()
        self.p.fail_reset = RuntimeError("no reset")
        with self.assertRaisesRegex(RuntimeError, "no reset"):
            a.reset(1)
        a.close()
        self.assertEqual(len(f.free), 1)

    def test_failed_lease_refuses_until_reset(self):
        f = self.fleet(1)
        a = f.take()
        a.reset(1)
        a.failed = RuntimeError("half written")
        with self.assertRaisesRegex(RuntimeError, "half written"):
            a.check()
        a.reset(2)
        a.check()

    def test_a_reset_that_fails_keeps_the_lease_failed(self):
        f = self.fleet(1)
        a = f.take()
        a.reset(1)
        tail = RuntimeError("tail failed")
        a.failed = tail
        self.p.fail_reset = ValueError("no reset")
        with self.assertRaisesRegex(ValueError, "no reset"):
            a.reset(2)
        self.assertIs(a.failed, tail)                     # the provider's reset did not go through: still unusable
        self.p.fail_reset = None

        def also():
            raise KeyError("adapter state")
        with self.assertRaises(KeyError):
            a.reset(3, also)
        self.assertIs(a.failed, tail)                     # ... nor did the adapter's part
        a.reset(4, lambda: None)
        self.assertIsNone(a.failed)                       # both went through
        self.assertEqual(a.session.seed, 4)

    def test_a_reset_that_fails_makes_a_good_lease_fail(self):
        f = self.fleet(1)
        a = f.take()
        a.reset(1)
        self.p.fail_reset = ValueError("no reset")
        with self.assertRaises(ValueError):
            a.reset(2)
        with self.assertRaisesRegex(ValueError, "no reset"):
            a.check()                                     # the session's state is unknown until a reset succeeds
        self.p.fail_reset = None
        a.reset(3)
        a.check()

    def test_a_closed_lease_cannot_touch_the_session_of_the_next_client(self):
        f = self.fleet(1)
        a = f.take()
        a.reset(1)
        a.close()
        b = f.take()
        self.assertIs(b.session, a.session)               # the pool handed the session on
        b.reset(2)
        with self.assertRaises(LeaseClosed):
            a.reset(77)
        self.assertEqual(b.session.seed, 2)
        ran = []
        with self.assertRaises(LeaseClosed):
            a.on_worker(lambda: ran.append("call"))
        with self.assertRaises(LeaseClosed):
            a.idle(self.p.turn(f, a.session, "stale", ran.append), "stage")
        arr = a.arrive()
        with self.assertRaises(LeaseClosed):
            a.submit(self.p.turn(f, a.session, "stale", ran.append), arr, "stage")
        b.on_worker(lambda: None)                         # (everything queued has run)
        self.assertEqual((ran, self.p.calls), ([], []))
        expected = dict(f.sched._expect)
        a.delivered(arr)                                  # the stale client's clock does not reach the scheduler
        a.rest(again=0.01)
        self.assertEqual(f.sched._expect, expected)
        self.assertEqual(a.hold(arr), 0.0)
        a.close()                                         # closing again: nothing, and b keeps its session
        self.assertEqual((f.live, len(f.free)), ([b], 0))
        got, done = self.request(f, b, "mine")
        self.assertTrue(done.wait(5))
        self.assertEqual(got, [("alone", "mine", 1)])

    def test_close_waits_for_what_was_queued_and_takes_nothing_after(self):
        f = self.fleet(1)
        a = f.take()
        a.reset(1)
        self.p.gate = threading.Event()                   # the turn blocks on the worker
        got, done = self.request(f, a, "last")
        closing = threading.Thread(target=a.close)
        closing.start()
        time.sleep(0.05)
        self.assertTrue(a.closed)
        self.assertEqual(len(f.free), 0)                  # not given back while its turn runs
        with self.assertRaises(LeaseClosed):
            self.request(f, a, "too late")
        self.p.gate.set()
        closing.join(5)
        self.assertFalse(closing.is_alive())
        self.assertTrue(done.is_set())
        self.assertEqual((got, len(f.free)), ([("alone", "last", 1)], 1))


if __name__ == "__main__":
    unittest.main()
