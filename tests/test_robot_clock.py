"""flashrt_nexus/robot_clock.py."""
import unittest

from flashrt_nexus.robot_clock import next_arrival, place_phase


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
