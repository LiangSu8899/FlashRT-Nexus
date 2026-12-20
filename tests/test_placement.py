"""Admission and placement on what workers report (flashrt_nexus/placement.py): no model, no GPU."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flashrt_nexus.fleet import ChunkClock, Fleet  # noqa: E402
from flashrt_nexus.placement import (Demand, WorkerState, busy, cost, fits, load, place, settled, stage_time,  # noqa: E402
                                     wait, why_not)

# a turn-shaped provider as measured on one A800 (Ora, INT8 long rows): a long unshared stage, a short shared one
ORA = dict(request=("observe", "act"), idle=("tail",), shared={"act": (2, 3, 4)},
           est={"observe": 0.077, "act": 0.026, "act:answer": 0.021, "actx2": 0.0245, "actx3": 0.021, "actx4": 0.023,
                "tail": 0.0002, "round": 0.013})
# a request that is one shared stage (pi0.5 on an A800)
PI05 = dict(request=("stage",), shared={"stage": (2, 4, 8)},
            est={"stage": 0.0324, "stagex2": 0.0473, "stagex4": 0.078, "stagex8": 0.136})
STATION = Demand(period=1 / 6, due=0.1013)        # the reference station: a chunk every 166.7 ms
SLOW = Demand(period=1 / 3, due=0.2147)


def worker(i, spec, clients=(), free=4):
    """A worker that has measured every stage of its table."""
    return WorkerState(id=str(i), clients=list(clients), free=free, measured={k: 30 for k in spec["est"]}, **spec)


class Costs(unittest.TestCase):
    def test_a_request_costs_its_stages_up_to_the_answer(self):
        w = worker(0, ORA)
        self.assertAlmostEqual(cost(w), 0.077 + 0.021)                 # the action is out before its stage ends
        self.assertAlmostEqual(busy(w), 0.077 + 0.026 + 0.0002)        # the worker's time includes what follows
        w.measured["tail"] = 0                                          # ... once it has run here: not a seeded figure
        self.assertAlmostEqual(busy(w), 0.077 + 0.026)
        self.assertAlmostEqual(cost(worker(0, PI05)), 0.0324)

    def test_shared_stages_cost_one_call_per_group(self):
        w = worker(0, ORA)
        self.assertAlmostEqual(stage_time(w, "observe", 3), 3 * 0.077)
        self.assertAlmostEqual(stage_time(w, "act", 3), 0.021)
        self.assertAlmostEqual(stage_time(w, "act", 6), 0.023 + 0.0245)            # 4 + 2
        p = worker(0, PI05)
        self.assertAlmostEqual(stage_time(p, "stage", 3), 0.078)                   # 3 run in a call of 4
        self.assertAlmostEqual(stage_time(p, "stage", 20), 2 * 0.136 + 0.078)      # 8 + 8 + 4
        self.assertAlmostEqual(busy(p, 20), 2 * 0.136 + 0.078)                     # the whole request is shared
        # a shared stage behind an unshared one: admission does not count on turns meeting
        self.assertAlmostEqual(busy(w, 3), 3 * (0.077 + 0.026 + 0.0002))

    def test_load_of_one_period_and_of_mixed_periods(self):
        w = worker(0, ORA, [STATION])
        self.assertAlmostEqual(load(w), busy(w) * 6)
        mixed = [STATION, SLOW]
        self.assertAlmostEqual(load(w, mixed), busy(w) * 6 + busy(w) * 3)
        self.assertEqual(load(worker(0, ORA)), 0.0)

    def test_what_a_request_waits_for(self):
        w = worker(0, ORA)
        self.assertEqual(wait(w, [STATION]), 0.0)                          # alone
        self.assertAlmostEqual(wait(w, [SLOW, SLOW]), 0.077)               # one period: one stage of the other
        self.assertAlmostEqual(wait(w, [STATION, SLOW, SLOW]), 2 * cost(w))   # periods differ: the others' requests


class Admission(unittest.TestCase):
    def test_one_station_robot_per_card(self):
        """An Ora turn takes most of the station's period: a card carries one robot at that rate, two at half of it,
        as measured (two at the station's rate: 26% of the chunks on time; three at half of it: 39%)."""
        w = worker(0, ORA)
        self.assertTrue(fits(w, STATION))
        self.assertFalse(fits(worker(0, ORA, [STATION]), STATION))
        self.assertTrue(fits(worker(0, ORA, [SLOW]), SLOW))
        self.assertFalse(fits(worker(0, ORA, [SLOW, SLOW]), SLOW))

    def test_a_deadline_shorter_than_the_request_is_refused(self):
        self.assertFalse(fits(worker(0, ORA), Demand(period=1.0, due=0.09)))
        est = dict(ORA["est"]); del est["act:answer"]                      # nothing measured about the answer yet:
        w = worker(0, {**ORA, "est": est})                                 # the whole stage counts
        self.assertFalse(fits(w, STATION))

    def test_no_session_left(self):
        self.assertFalse(fits(worker(0, ORA, free=0), SLOW))

    def test_shared_requests_admit_many(self):
        """A provider whose whole request is one shared stage: clients are admitted while their calls (as wide as
        the provider has) stay within the load."""
        d = Demand(period=0.5, due=0.328)
        w = worker(0, PI05, free=64)
        n = 0
        while fits(w, d):
            w.clients.append(d)
            n += 1
        self.assertEqual(n, 20)                       # 8 + 8 + 4; a 21st would open a third call of eight
        self.assertAlmostEqual(load(w), (2 * 0.136 + 0.078) / 0.5)

    def test_load_max_is_the_callers(self):
        w = worker(0, ORA, [SLOW, SLOW])
        self.assertFalse(fits(w, SLOW, load_max=0.8))
        self.assertTrue(fits(w, SLOW, load_max=1.0))


class Placement(unittest.TestCase):
    def test_spread_fills_empty_cards_first_and_refuses_when_full(self):
        ws = [worker(i, ORA) for i in range(3)]
        got = []
        for _ in range(4):
            w = place(ws, STATION)
            got.append(None if w is None else w.id)
            if w is not None:
                w.clients.append(STATION)
                w.free -= 1
        self.assertEqual(got, ["0", "1", "2", None])

    def test_pack_keeps_cards_empty(self):
        ws = [worker(i, ORA) for i in range(3)]
        got = []
        for _ in range(4):
            w = place(ws, SLOW, policy="pack")
            got.append(w.id)
            w.clients.append(SLOW)
            w.free -= 1
        self.assertEqual(got, ["0", "0", "1", "1"])           # two per card, the third card untouched
        self.assertEqual(place(ws, STATION, policy="pack").id, "2")

    def test_spread_balances_slow_clients(self):
        ws = [worker(i, ORA) for i in range(2)]
        got = []
        for _ in range(4):
            w = place(ws, SLOW)
            got.append(w.id)
            w.clients.append(SLOW)
        self.assertEqual(got, ["0", "1", "0", "1"])
        self.assertIsNone(place(ws, SLOW))

    def test_a_refusal_says_why(self):
        w = worker(0, ORA)
        self.assertIsNone(why_not(w, STATION))
        w.clients.append(STATION)
        self.assertRegex(why_not(w, STATION), r"^load \d\.\d\d > 0\.80 with 2 clients$")
        self.assertEqual(fits(w, STATION), why_not(w, STATION) is None)
        full = worker(1, ORA, free=0)
        self.assertEqual(why_not(full, SLOW), "no session left")
        tight = Demand(STATION.period * 4, 0.04)                      # asks rarely, wants its answer at once
        self.assertRegex(why_not(worker(2, ORA), tight), r"^an answer may take \d+ ms \(request \d+ \+ waiting 0\), due in 40 ms$")

    def test_settled_when_every_request_stage_was_measured_enough(self):
        w = worker(0, ORA)
        w.measured = {}
        self.assertFalse(settled(w))                                   # nothing measured: seeds
        w.measured = {"observe": 25, "act": 12, "tail": 0}
        self.assertFalse(settled(w))
        w.measured["act"] = 20
        self.assertTrue(settled(w))                                    # (tail is not a stage of the request)
        self.assertTrue(settled(w, least=12) and not settled(w, least=30))

    def test_unknown_policy(self):
        with self.assertRaises(ValueError):
            place([worker(0, ORA)], SLOW, policy="random")

    def test_state_round_trips_as_plain_data(self):
        import json
        w = worker(3, ORA, [STATION, SLOW], free=2)
        back = WorkerState.from_json(json.loads(json.dumps(w.to_json())))
        self.assertEqual(back, w)


class FakeProvider:
    """Two stages; `act` answers halfway through."""

    def __init__(self):
        self.fleet = None

    def describe(self):
        return {"stages": {"observe": {}, "act": {}, "tail": {}}, "request": ("observe", "act"), "idle": ("tail",),
                "estimates": {"observe": 0.05, "act": 0.02, "tail": 0.001}}

    def open_session(self, seed):
        return object()

    def bind(self, session): pass
    def reset(self, session, seed): pass
    def snapshot(self): return None
    def restore(self, capsule): pass
    def run_shared(self, stage, sessions): raise AssertionError
    def close(self): pass

    def turn(self, fleet, clock):
        clock[0] += 0.03                    # observe
        yield fleet.unit("act")
        clock[0] += 0.004
        fleet.answered()                    # the answer is out; the stage goes on
        clock[0] += 0.006


class WorkerReport(unittest.TestCase):
    def test_a_fleet_reports_its_measured_stages_and_clients(self):
        now = [0.0]
        p = FakeProvider()
        f = Fleet(p, 2, period_ms=200, budget_ms=120, clock=lambda: now[0])
        try:
            st = f.state("gpu0")
            self.assertEqual((st.id, st.request, st.idle, st.free, st.clients), ("gpu0", ("observe", "act"), ("tail",), 2, []))
            lease = f.take(ChunkClock(0.2, 0.12))
            done = threading.Event()
            lease.submit(p.turn(f, now), lease.arrive(), "observe", on_done=lambda t: done.set())
            self.assertTrue(done.wait(5))
            st = f.state("gpu0")
            self.assertEqual((st.free, st.clients), (1, [Demand(0.2, 0.12)]))
            self.assertAlmostEqual(st.est["act:answer"], 0.004)             # up to the answer
            self.assertAlmostEqual(st.est["act"], 0.8 * 0.02 + 0.2 * 0.010)  # the whole stage (moving estimate)
            self.assertEqual((st.measured["observe"], st.measured["act"]), (1, 1))
            self.assertEqual(st.measured.get("tail", 0), 0)                 # not run: its estimate is the seed
            self.assertAlmostEqual(cost(st), st.est["observe"] + 0.004)
        finally:
            f.close()


if __name__ == "__main__":
    unittest.main()
