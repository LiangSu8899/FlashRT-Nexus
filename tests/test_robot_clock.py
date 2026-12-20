"""flashrt_nexus/robot_clock.py."""
import unittest

from flashrt_nexus.robot_clock import next_arrival, place_phase, rest_grid, rested


class TimingTest(unittest.TestCase):
    def test_next_arrival(self):
        P, T = 1 / 6, 0.012
        self.assertAlmostEqual(next_arrival(10.0, 10.05, P, T), 10.0 + P)            # joins at the boundary
        self.assertAlmostEqual(next_arrival(10.0, 10.14, P, T), 10.0 + P)            # lookahead late, still joins
        self.assertAlmostEqual(next_arrival(10.0, 10.20, P, T), 10.20 + T)           # the robot waited

    def test_chunk_played_from_rest(self):
        P, T, U = 1 / 6, 0.012, 0.037
        first, grid = rest_grid(20.0, T, U)                  # delivered to a robot at rest
        self.assertAlmostEqual(first, 20.0 + T)              # the observation is captured at once
        self.assertAlmostEqual(grid, 20.0 + U + T)           # ... the chunk starts U later: the later requests
        second = next_arrival(first, first + 0.055, P, T, startup=U)
        self.assertAlmostEqual(second, first + P + U)        # a period and the startup after the first one
        d = (second - grid) % P
        self.assertAlmostEqual(min(d, P - d), 0.0, places=9) # ... which is on the grid
        self.assertAlmostEqual(next_arrival(second, second + 0.055, P, T), second + P)

    def test_rested(self):
        P, T = 1 / 6, 0.012
        self.assertFalse(rested(10.0, 10.14, P, T))          # the chunk it plays ends at 10.0 - T + P
        self.assertTrue(rested(10.0, 10.16, P, T))
        self.assertFalse(rested(10.0, 10.16, P, T, startup=0.037))   # that chunk started later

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
