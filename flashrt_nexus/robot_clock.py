"""The clock of a robot that plays action chunks, as a server can use it (reference implementation).

A robot that plays fixed-length action chunks with one chunk of lookahead captures its next observation when a chunk
starts playing. Its requests therefore arrive on a fixed period, whatever the server's latency, as long as each chunk
is there before the previous one ends; and a chunk that has no predecessor playing (the first of an episode, the one
after the robot stopped to reason) starts on arrival, so the moment the server delivers it sets the phase of every
later request. `next_arrival` predicts the next request (for StageScheduler.expect); `place_phase` chooses the
delivery time of a chunk without a deadline. Measured on the Ora reference station: docs/robot_fleet.md.
"""
from __future__ import annotations

from typing import Iterable


def next_arrival(prev_arrival: float, delivered: float, period: float, turnaround: float) -> float:
    """When a chunk-playing robot's next observation arrives. It is captured when the chunk just delivered starts
    playing and reaches the server `turnaround` later (render, encode, transport). The chunk joins one period after
    the previous one started, so the requests keep their period; a chunk that comes after that boundary (the robot
    waited) starts on arrival."""
    return max(prev_arrival + period, delivered + turnaround)


def place_phase(now: float, others: Iterable[float], period: float, service: float, max_hold: float,
                step: float = 0.002) -> float:
    """How long to hold a chunk that has no deadline (an episode's first chunk, the chunk after a reasoning turn).

    The robot sends its next observation when this chunk arrives and one every `period` from then on, so the delivery
    time sets its phase for good. `others`: the other robots' expected arrivals. Two robots whose arrivals are closer
    than `service` (on the period's circle) make one of them wait every period; the hold in [0, max_hold] with the
    least such overlap is returned (the smallest one among equals)."""
    others = list(others)
    if not others or max_hold <= 0:
        return 0.0

    def overlap(t):
        cost = 0.0
        for a in others:
            d = (t - a) % period
            d = min(d, period - d)
            cost += max(0.0, service - d)
        return cost

    best, best_cost = 0.0, overlap(now)
    k = 1
    while k * step <= max_hold + 1e-9:
        c = overlap(now + k * step)
        if c < best_cost - 1e-6:
            best, best_cost = k * step, c
        k += 1
    return best
