"""flashrt_nexus/stage_scheduler.py with a fake model and a virtual clock (no GPU)."""
import threading
import unittest

from flashrt_nexus.stage_scheduler import (ACTION, IDLE, TEXT, Cancelled, StageScheduler, Unit, next_arrival,
                                           place_phase)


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
            return None
            yield
        s.expect("a", clock.t + 0.002)
        s.submit("a", gen(), "observe", IDLE)                 # the work of that very request, ahead of it
        self.assertTrue(s.run_next())
        s.expect("b", clock.t + 0.002)
        s.submit("a", gen(), "observe", IDLE)                 # another robot's request would be late: wait
        self.assertFalse(s.run_next())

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


class TimingTest(unittest.TestCase):
    def test_next_arrival(self):
        P, T = 1 / 6, 0.012
        self.assertAlmostEqual(next_arrival(10.0, 10.05, P, T), 10.0 + P)            # joins at the boundary
        self.assertAlmostEqual(next_arrival(10.0, 10.14, P, T), 10.0 + P)            # lookahead late, still joins
        self.assertAlmostEqual(next_arrival(10.0, 10.20, P, T), 10.20 + T)           # the robot waited

    def test_place_phase_moves_away_from_another_robot(self):
        P, S = 1 / 6, 0.050
        self.assertEqual(place_phase(5.0, [], P, S, 0.08), 0.0)
        self.assertEqual(place_phase(5.0, [5.0 + 0.080], P, S, 0.08), 0.0)           # already clear of it
        hold = place_phase(5.0, [5.0 + 0.010], P, S, 0.08)                          # it arrives 10 ms after us
        d = (5.0 + hold - 5.010) % P
        self.assertGreaterEqual(min(d, P - d), S - 0.002)
        self.assertLessEqual(hold, 0.08)

    def test_place_phase_picks_the_largest_gap_it_can_reach(self):
        P, S = 1 / 6, 0.050
        hold = place_phase(0.0, [0.0, 0.055], P, S, 0.12)                           # gap after 0.105 (mod P)
        t = hold % P
        for a in (0.0, 0.055):
            d = (t - a) % P
            self.assertGreaterEqual(min(d, P - d), S - 0.004)


if __name__ == "__main__":
    unittest.main()
