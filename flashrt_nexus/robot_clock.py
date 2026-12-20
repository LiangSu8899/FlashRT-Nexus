"""The clock of a robot that plays action chunks, as a server can use it (reference implementation).

A robot that plays fixed-length action chunks with one chunk of lookahead captures its next observation when a chunk
starts playing. Its requests therefore arrive on a fixed period, whatever the server's latency, as long as each chunk
is there before the previous one ends (`next_arrival`).

A chunk that reaches a robot at rest (the first of an episode, the one after the robot stopped to reason, one that
came after the previous chunk had ended) has no deadline. The robot captures its next observation at once and starts
playing the chunk `startup` later; from then on a request comes every period. So the moment the server delivers such
a chunk sets the phase of every later request (`rest_grid`), and the server may choose it (`place_phase`).
Measured on the Ora reference station: docs/robot_fleet.md.
"""
from __future__ import annotations

from typing import Iterable


def next_arrival(prev_arrival: float, delivered: float, period: float, turnaround: float,
                 startup: float = 0.0) -> float:
    """When a chunk-playing robot's next observation arrives. It is captured when the chunk just delivered starts
    playing and reaches the server `turnaround` later (render, encode, transport). The chunk joins one period after
    the previous one started, so the requests keep their period; a chunk that comes after that boundary (the robot
    waited) is answered by a request at once.
    startup: `prev_arrival` was the first request after a chunk played from rest. That request was captured before
    its chunk started playing, so the next one comes a period and the chunk's startup later."""
    return max(prev_arrival + period + startup, delivered + turnaround)


def rested(prev_arrival: float, delivered: float, period: float, turnaround: float, startup: float = 0.0) -> bool:
    """Did the chunk delivered at `delivered` find the robot at rest (the chunk it was playing had ended)?"""
    return delivered + turnaround > prev_arrival + period + startup


def rest_grid(delivered: float, turnaround: float, startup: float) -> tuple:
    """A chunk delivered to a robot at rest: (when its next request arrives, a time on the grid of the requests after
    that one). The observation is captured at once; the chunk starts playing `startup` later and the following
    observations are captured as the following chunks start, one period apart."""
    return delivered + turnaround, delivered + startup + turnaround


def place_phase(now: float, others: Iterable[float], period: float, service: float, max_hold: float,
                step: float = 0.002) -> float:
    """How long to hold a chunk that has no deadline (an episode's first chunk, the chunk after a reasoning turn).

    now: a time on the robot's request grid if the chunk went out at once (`rest_grid`); the delivery time sets that
    grid for good. `others`: a time on each other robot's request grid. Two robots whose arrivals are closer than
    `service` (on the period's circle) make one of them wait every period; the hold in [0, max_hold] with the least
    such overlap is returned (the smallest one among equals)."""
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
