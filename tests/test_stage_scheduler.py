"""flashrt_nexus/stage_scheduler.py with a fake model and a virtual clock (no GPU)."""
import threading
import unittest

from flashrt_nexus.stage_scheduler import ACTION, IDLE, TEXT, Cancelled, StageScheduler, Unit


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Port:
    def __init__(self):
        self.active, self.log = None, []

    def activate(self, session):
        self.active = session
        self.log.append(session)


def make(est=None, **kw):
    clock, port = Clock(), Port()
    s = StageScheduler(port, clock=clock, estimates=est or {"observe": 0.033, "act": 0.017, "round": 0.008}, **kw)
    s.request_kinds = ("observe", "act")
    return s, clock, port


def action(s, clock, port, name, trace):
    def gen():
        assert port.active == name
        clock.t += 0.033
        trace.append((name, "observe"))
        yield Unit("act")
        assert port.active == name
        clock.t += 0.017
        trace.append((name, "act"))
        return name
    return gen()


def text(s, clock, port, name, trace, rounds):
    def gen():
        clock.t += 0.033
        trace.append((name, "observe"))
        for i in range(rounds):
            yield Unit("round", TEXT)
            assert port.active == name
            clock.t += 0.008
            trace.append((name, "round"))
        return "text"
    return gen()


def drain(s):
    while s.run_next():
        pass


class LockStep:
    """Another policy on the same mechanism: rollouts in lock step. No deadlines; the session furthest behind runs
    until every session waits at the shared unit, which then runs for all of them."""

    def pick(self, sched, heads, now):
        behind = [t for t, _, _ in heads if t.share is None]
        if behind:
            return min(behind, key=lambda t: (len(t.units), t.seq)), None
        return (tuple(t for t, _, _ in heads)[:sched.max_share] or None), None


class StageSchedulerTest(unittest.TestCase):
    def test_earliest_deadline_first_and_session_binding(self):
        s, clock, port = make()
        tr = []
        s.submit("a", action(s, clock, port, "a", tr), "observe", ACTION, deadline=0.20)
        s.submit("b", action(s, clock, port, "b", tr), "observe", ACTION, deadline=0.11)
        drain(s)
        self.assertEqual(tr, [("b", "observe"), ("b", "act"), ("a", "observe"), ("a", "act")])
        self.assertEqual(port.log, ["b", "a"])               # one switch per session, not per unit

    def test_action_preempts_text_between_units(self):
        s, clock, port = make()
        tr = []
        t = s.submit("thinker", text(s, clock, port, "thinker", tr, 5), "observe", TEXT)
        s.run_next(); s.run_next()                            # observe, one round
        a = s.submit("robot", action(s, clock, port, "robot", tr), "observe", ACTION, deadline=clock.t + 0.113)
        drain(s)
        self.assertEqual(tr[:4], [("thinker", "observe"), ("thinker", "round"), ("robot", "observe"), ("robot", "act")])
        self.assertEqual(tr[4:], [("thinker", "round")] * 4)
        self.assertLessEqual(a.finished_at, a.deadline)
        self.assertEqual((t.result, a.result), ("text", "robot"))

    def test_text_turn_is_not_starved_by_a_stream_of_action_turns(self):
        s, clock, port = make()
        tr = []
        s.submit("thinker", text(s, clock, port, "thinker", tr, 4), "observe", TEXT)
        s.run_next()
        for i in range(12):                                   # always an action turn ready
            for r in ("r1", "r2"):
                if not any(t.session == r for q in s._queues.values() for t in q):
                    s.submit(r, action(s, clock, port, r, tr), "observe", ACTION, deadline=clock.t + 0.100)
            s.run_next()
        rounds = [i for i, x in enumerate(tr) if x == ("thinker", "round")]
        self.assertGreaterEqual(len(rounds), 3)               # a round at least every text slice (50 ms)
        acts = [x for x in tr if x[0] in ("r1", "r2")]
        self.assertGreaterEqual(len(acts), 8)                 # ... between the action turns' units

    def test_text_unit_waits_for_an_expected_request_it_would_make_late(self):
        s, clock, port = make(est={"observe": 0.033, "act": 0.017, "long": 0.080})
        tr = []

        def gen():
            clock.t += 0.080
            tr.append("long")
            return None
            yield
        s.submit("thinker", gen(), "long", TEXT)
        s.expect("robot", clock.t + 0.010)                    # 0.080 + 0.050 > 0.010 + 0.113
        self.assertFalse(s.run_next())
        self.assertEqual(s.stats["deferred"], 1)
        clock.t += 0.010
        s.submit("robot", action(s, clock, port, "robot", tr), "observe", ACTION, deadline=clock.t + 0.113)
        drain(s)
        self.assertEqual(tr, [("robot", "observe"), ("robot", "act"), "long"])

    def test_expected_request_that_does_not_come_stops_blocking(self):
        s, clock, port = make(est={"observe": 0.033, "act": 0.017, "long": 0.080})
        ran = []

        def gen():
            ran.append(1)
            return None
            yield
        s.submit("thinker", gen(), "long", TEXT)
        s.expect("robot", clock.t + 0.010)
        self.assertFalse(s.run_next())
        clock.t += 0.010 + 0.031                              # past the grace
        self.assertTrue(s.run_next())
        self.assertEqual(ran, [1])

    def test_unit_runs_when_the_expected_requests_are_late_anyway(self):
        s, clock, port = make()
        ran = []

        def gen():
            ran.append(1)
            return None
            yield
        for r in ("r1", "r2", "r3"):                          # three at once: the third misses with or without it
            s.expect(r, clock.t + 0.001)
        s.submit("thinker", gen(), "round", TEXT)
        self.assertTrue(s.run_next())

    def test_short_text_unit_fits_before_an_expected_request(self):
        s, clock, port = make()
        tr = []
        s.submit("thinker", text(s, clock, port, "thinker", tr, 2), "observe", TEXT)
        s.expect("robot", clock.t + 0.005)
        self.assertTrue(s.run_next())                         # 33 ms unit: 0.033 + 0.050 < 0.005 + 0.113

    def test_idle_runs_last(self):
        s, clock, port = make()
        tr = []
        s.submit("spec", action(s, clock, port, "spec", tr), "observe", IDLE)
        s.submit("thinker", text(s, clock, port, "thinker", tr, 1), "observe", TEXT)
        drain(s)
        self.assertEqual([x[0] for x in tr], ["thinker", "thinker", "spec", "spec"])

    def test_turns_of_a_session_run_in_order(self):
        s, clock, port = make()
        tr = []
        s.submit("a", text(s, clock, port, "a", tr, 1), "observe", TEXT)
        s.submit("a", action(s, clock, port, "a", tr), "observe", ACTION, deadline=0.0)
        drain(s)
        self.assertEqual(tr, [("a", "observe"), ("a", "round"), ("a", "observe"), ("a", "act")])

    def test_cancel_started_turn_raises_into_it_with_its_session_bound(self):
        s, clock, port = make()
        seen = []

        def gen():
            try:
                yield Unit("act")
            except Cancelled:
                seen.append(port.active)
                raise
        t = s.submit("a", gen(), "observe", IDLE)
        s.run_next()
        s.submit("b", action(s, clock, port, "b", []), "observe", ACTION, deadline=1.0)
        s.run_next()                                          # b's observe: the model is bound to b
        s.cancel(t)
        s.run_next()
        self.assertEqual(seen, ["a"])
        self.assertTrue(t.done and t.cancelled)

    def test_cancel_before_start_runs_nothing(self):
        s, clock, port = make()
        ran = []

        def gen():
            ran.append(1)
            return None
            yield
        t = s.submit("a", gen(), "observe", IDLE)
        s.cancel(t)
        s.run_next()
        self.assertEqual((ran, port.log, t.done), ([], [], True))

    def test_promote_makes_a_speculative_turn_an_action(self):
        s, clock, port = make()
        tr = []
        spec = s.submit("a", action(s, clock, port, "a", tr), "observe", IDLE)
        s.submit("t", text(s, clock, port, "t", tr, 3), "observe", TEXT)
        spec.promote(ACTION, 0.05)
        s.run_next()
        self.assertEqual(tr[0], ("a", "observe"))

    def test_turn_behind_a_less_urgent_one_lends_it_its_class(self):
        s, clock, port = make()
        tr = []
        s.submit("a", action(s, clock, port, "a", tr), "observe", IDLE)            # speculative
        s.submit("t", text(s, clock, port, "t", tr, 3), "observe", TEXT)
        s.run_next()                                                              # the text turn goes first
        self.assertEqual(tr, [("t", "observe")])
        s.submit("a", action(s, clock, port, "a", tr), "observe", ACTION, deadline=clock.t + 0.1)
        s.run_next(); s.run_next()                                                # now a's speculative turn does
        self.assertEqual(tr[1:], [("a", "observe"), ("a", "act")])

    def test_own_expected_request_does_not_block_the_session(self):
        s, clock, port = make(est={"observe": 0.090, "act": 0.017})
        ran = []

        def gen():
            ran.append(1)
            clock.t += 0.090
            return None
            yield
        s.expect("a", clock.t + 0.002)
        s.submit("a", gen(), "observe", IDLE)                 # the work of that very request, ahead of it
        self.assertTrue(s.run_next())
        s.expect("b", clock.t + 0.002)
        s.submit("a", gen(), "observe", IDLE)                 # another robot's request would be late: wait
        self.assertFalse(s.run_next())

    # ------------------------------------------------------------------------------------------ shared units
    def shared(self, s, clock, port, tr):
        def run(sessions):
            clock.t += 0.017 + 0.002 * (len(sessions) - 1)
            tr.append(("shared", tuple(sessions)))
            return [f"r-{x}" for x in sessions]
        s.shared["act"] = run
        s.join_from["act"] = "observe"

        def turn(name):
            def gen():
                clock.t += 0.033
                tr.append((name, "observe"))
                res = yield Unit("act", share="act")
                if res is None:
                    assert port.active == name
                    clock.t += 0.017
                    tr.append((name, "act"))
                    res = "solo"
                else:
                    tr.append((name, "got", res))
                yield Unit("tail", IDLE)
                assert port.active == name
                clock.t += 0.004
                tr.append((name, "tail"))
                return res
            return gen()
        return turn

    def test_turns_at_the_same_shared_unit_run_it_together(self):
        s, clock, port = make()
        tr = []
        turn = self.shared(s, clock, port, tr)
        ta = s.submit("a", turn("a"), "observe", ACTION, deadline=0.090)
        tb = s.submit("b", turn("b"), "observe", ACTION, deadline=0.095)
        s.run_next(); s.run_next()                            # both observes (a's act first would leave b late)
        n = len(port.log)
        s.run_next()                                          # the shared unit
        self.assertEqual(tr[2:], [("shared", ("a", "b")), ("a", "got", "r-a"), ("b", "got", "r-b")])
        self.assertEqual(len(port.log), n)                    # ... and the turns' next step ran unbound
        drain(s)
        self.assertEqual((ta.result, tb.result), ("r-a", "r-b"))
        self.assertEqual(tr[-2:], [("a", "tail"), ("b", "tail")])
        self.assertEqual((s.stats["shared"], s.stats["shared_turns"]), (1, 2))
        self.assertAlmostEqual(s.est["actx2"], 0.019)

    def test_turn_at_a_shared_unit_waits_for_one_that_would_otherwise_be_late(self):
        s, clock, port = make()
        tr = []
        turn = self.shared(s, clock, port, tr)
        s.submit("a", turn("a"), "observe", ACTION, deadline=0.090)
        s.run_next()                                          # a's observe: a is at its action unit, t = 0.033
        s.submit("b", turn("b"), "observe", ACTION, deadline=0.095)
        # alone: a 0.050, b 0.050 + 0.033 + 0.017 = 0.100 > 0.095 (late); joined: both 0.033 + 0.033 + 0.019 = 0.085
        s.run_next()
        self.assertEqual(tr[-1], ("b", "observe"))
        s.run_next()
        self.assertEqual(tr[2][0], "shared")
        self.assertEqual(s.stats["joins"], 1)

    def test_turn_at_a_shared_unit_does_not_wait_when_nobody_would_be_late(self):
        s, clock, port = make()
        tr = []
        turn = self.shared(s, clock, port, tr)
        s.submit("a", turn("a"), "observe", ACTION, deadline=0.100)
        s.run_next()
        s.submit("b", turn("b"), "observe", ACTION, deadline=clock.t + 0.113)
        s.run_next()
        self.assertEqual(tr[-1], ("a", "act"))                # a is answered first, b still meets its deadline
        self.assertEqual(s.stats["joins"], 0)

    def test_loaded_server_shares_whenever_the_waiting_turn_stays_on_time(self):
        s, clock, port = make()
        tr = []
        turn = self.shared(s, clock, port, tr)
        s.expect("c", 0.085)                                  # a third robot is active
        s.submit("a", turn("a"), "observe", ACTION, deadline=0.100)
        s.run_next()
        s.submit("b", turn("b"), "observe", ACTION, deadline=clock.t + 0.113)   # b would be on time either way
        s.run_next()
        self.assertEqual(tr[-1], ("b", "observe"))            # a waits: 0.033 + 0.033 + 0.019 = 0.085 <= 0.100
        s.run_next()
        self.assertEqual(tr[2], ("shared", ("a", "b")))

    def test_loaded_server_does_not_make_a_turn_late_to_share(self):
        s, clock, port = make()
        tr = []
        turn = self.shared(s, clock, port, tr)
        s.expect("c", 0.085)
        s.submit("a", turn("a"), "observe", ACTION, deadline=0.070)             # 0.085 would be late
        s.run_next()
        s.submit("b", turn("b"), "observe", ACTION, deadline=clock.t + 0.113)
        s.run_next()
        self.assertEqual(tr[-1], ("a", "act"))

    def wide(self, s, clock, tr, per_call):
        """Turns whose only work is a shared unit after a free first step (a stateless model: the whole request is
        one call); the shared call of n turns takes per_call(n)."""
        def run(sessions):
            clock.t += per_call(len(sessions))
            tr.append(("shared", tuple(sessions)))
            return ["r"] * len(sessions)
        s.shared["infer"], s.join_from["infer"], s.max_share = run, "stage", 16
        for n in range(2, 17):
            s.est[f"inferx{n}"] = per_call(n)
        s.est.update(stage=0.0, infer=per_call(1))

        def turn(name):
            def gen():
                res = yield Unit("infer", share="infer")
                if res is None:
                    clock.t += per_call(1)
                    tr.append((name, "alone"))
                return name
            return gen()
        return turn

    def test_shared_call_is_no_wider_than_its_deadlines_allow(self):
        s, clock, port = make()
        tr = []
        turn = self.wide(s, clock, tr, lambda n: 0.017 + 0.016 * n)        # 33, 49, 65, 81 ms ... for 1, 2, 3, 4
        for i in range(8):
            s.submit(f"s{i}", turn(f"s{i}"), "stage", ACTION, deadline=0.090 if i == 0 else 1.0)
        drain(s)
        # s0 is due at 0.090 (0.086 with the margin): a call of 4 ends at 0.081, of 5 at 0.097. The others' free
        # first steps run first as long as one more turn still fits
        self.assertEqual(tr, [("shared", ("s0", "s1", "s2", "s3")), ("shared", ("s4", "s5", "s6", "s7"))])
        self.assertEqual(clock.t, 0.081 + 0.081)

    def test_shared_call_takes_everyone_when_the_first_is_late_anyway(self):
        s, clock, port = make()
        tr = []
        turn = self.wide(s, clock, tr, lambda n: 0.017 + 0.016 * n)
        for i in range(6):
            s.submit(f"s{i}", turn(f"s{i}"), "stage", ACTION, deadline=0.020 if i == 0 else 1.0)
        drain(s)
        self.assertEqual(tr, [("shared", tuple(f"s{i}" for i in range(6)))])

    def test_turn_runs_alone_when_any_company_would_make_it_late(self):
        s, clock, port = make()
        tr = []
        turn = self.wide(s, clock, tr, lambda n: 0.017 + 0.016 * n)
        for i in range(3):
            s.submit(f"s{i}", turn(f"s{i}"), "stage", ACTION, deadline=0.040 if i == 0 else 1.0)
        drain(s)
        # s0 alone ends at 0.033 <= 0.036, with one more at 0.049. The other two then take less time together
        # (2 x 0.049) than one after the other (0.033 + 0.066)
        self.assertEqual(tr, [("s0", "alone"), ("shared", ("s1", "s2"))])

    def test_two_turns_do_not_wait_for_each_other_when_an_unshared_unit_comes_first(self):
        s, clock, port = make()
        tr = []
        turn = self.shared(s, clock, port, tr)                # observe 0.033, act 0.017, shared act 0.019
        s.submit("a", turn("a"), "observe", ACTION, deadline=1.0)
        s.run_next()
        s.submit("b", turn("b"), "observe", ACTION, deadline=1.0)
        s.run_next()                                          # together 2 x (0.033 + 0.019), apart 0.017 + 0.067
        self.assertEqual(tr[-1], ("a", "act"))

    def test_shared_unit_takes_at_most_max_share_turns(self):
        s, clock, port = make()
        tr = []
        turn = self.shared(s, clock, port, tr)
        for i in range(6):
            s.submit(f"s{i}", turn(f"s{i}"), "observe", ACTION, deadline=5.0 + i)
        for _ in range(6):
            s.run_next()                                      # six observes (nobody is late: but all are ready)
        drain(s)
        groups = [x[1] for x in tr if x[0] == "shared"]
        self.assertTrue(all(len(g) <= 4 for g in groups))
        self.assertEqual(sum(len(g) for g in groups) + sum(1 for x in tr if x[1:] == ("act",)), 6)

    def test_another_policy_replaces_the_deadline_policy(self):
        s, clock, port = make(policy=LockStep())
        tr = []
        turn = self.shared(s, clock, port, tr)
        turns = [s.submit(n, turn(n), "observe", IDLE) for n in "abc"]
        drain(s)
        self.assertEqual(tr[:4], [("a", "observe"), ("b", "observe"), ("c", "observe"), ("shared", ("a", "b", "c"))])
        self.assertEqual([t.result for t in turns], ["r-a", "r-b", "r-c"])
        self.assertEqual((s.stats["shared"], s.stats["shared_turns"]), (1, 3))

    def test_cancelled_turn_is_undone_whatever_the_policy(self):
        s, clock, port = make(policy=LockStep())
        tr = []
        turn = self.shared(s, clock, port, tr)
        ta = s.submit("a", turn("a"), "observe", IDLE)
        tb = s.submit("b", turn("b"), "observe", IDLE)
        s.run_next()                                          # a's observe
        s.cancel(ta)
        drain(s)
        self.assertTrue(ta.done and ta.result is None)
        self.assertEqual(tb.result, "r-b")
        self.assertEqual([x for x in tr if x[0] == "a"], [("a", "observe")])

    def test_failing_shared_unit_fails_its_turns(self):
        s, clock, port = make()
        turn = self.shared(s, clock, port, [])
        s.shared["act"] = lambda sessions: 1 / 0
        ta = s.submit("a", turn("a"), "observe", ACTION, deadline=0.090)
        tb = s.submit("b", turn("b"), "observe", ACTION, deadline=0.095)
        drain(s)
        self.assertIsInstance(ta.error, ZeroDivisionError)
        self.assertIsInstance(tb.error, ZeroDivisionError)

    def test_error_ends_the_turn_and_is_reported(self):
        s, clock, port = make()
        got = []

        def gen():
            raise ValueError("boom")
            yield
        t = s.submit("a", gen(), "observe", ACTION, deadline=1.0, on_done=got.append)
        drain(s)
        self.assertIsInstance(t.error, ValueError)
        self.assertEqual(got, [t])
        self.assertFalse(s.run_next())

    def test_estimates_follow_measurements(self):
        s, clock, port = make(est={"observe": 0.010, "act": 0.010})
        for i in range(30):
            s.submit("a", action(s, clock, port, "a", []), "observe", ACTION, deadline=clock.t + 1)
            drain(s)
        self.assertAlmostEqual(s.est["observe"], 0.033, places=3)
        self.assertAlmostEqual(s.service(), 0.050, places=3)

    def test_measurements_are_counted_per_kind(self):
        s, clock, port = make(est={"observe": 0.010, "act": 0.050, "round": 0.008})   # figures of some other card
        self.assertEqual(s.measured, {})
        for i in range(3):
            s.submit("a", action(s, clock, port, "a", []), "observe", ACTION, deadline=clock.t + 1)
            drain(s)
        self.assertEqual(s.measured, {"observe": 3, "act": 3})                # "round" is still its seed
        self.assertAlmostEqual(s.est["observe"], 0.033 + (0.010 - 0.033) * 0.8 ** 3)   # a fifth of the way each time
        self.assertAlmostEqual(s.est["round"], 0.008)

    def test_worker_thread_and_call(self):
        port = Port()
        s = StageScheduler(port)
        s.start()
        try:
            self.assertEqual(s.call("a", lambda: (port.active, threading.current_thread().name)),
                             ("a", "stage-scheduler"))
            with self.assertRaises(ZeroDivisionError):
                s.call("a", lambda: 1 / 0)
        finally:
            s.stop()


if __name__ == "__main__":
    unittest.main()
