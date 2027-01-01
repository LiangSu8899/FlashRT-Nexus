"""Threads that wait between requests, on cores that do not rest (Linux).

A client that plays action chunks asks a few times a second. Between two requests the serving threads sleep, their
cores drop into a deep idle state and a low clock, and the next request starts on them: everything the host does for
it -- the event loop, the interpreter, the launches -- then runs several times slower than it does back to back, for
milliseconds. `Awake` keeps the core each given thread last ran on busy with a process of the lowest priority there is
(SCHED_IDLE): it makes way for any other thread at once, and the scheduler counts its core as free. The thread is not
pinned; the helper follows it. Cost: a core's idle time per thread, at the clock of a busy core.

    awake = Awake()
    awake.keep(threading.get_native_id())        # a thread of this process
    awake.rest(); awake.up()                     # nobody is connected; somebody is
    awake.close()                                # (the helpers also end with this process, however it ends)
"""
from __future__ import annotations

import os
import subprocess
import sys

# the helper: spins on the core where thread argv[2] of process argv[1] last ran, looks where that is a few times a
# millisecond, and yields between spins so that it never holds a slice against the thread it waits for. Its input says
# "r" (rest: it sleeps in read()) or "u" (up), and ends with the process that started it
_HELPER = """
import os, sys
pid, tid = sys.argv[1:3]
try:
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    f = os.open(f"/proc/{pid}/task/{tid}/stat", os.O_RDONLY)
except OSError:
    sys.exit(3)
here, spin, rounds = -1, range(40), range(250)
os.set_blocking(0, False)
while True:
    try:
        said = os.read(0, 64)
        while said.endswith(b"r"):
            os.set_blocking(0, True)
            said = os.read(0, 64)
            os.set_blocking(0, False)
        if not said:
            break
    except BlockingIOError:
        pass
    try:
        core = int(os.pread(f, 1024, 0).rpartition(b")")[2].split()[36])
    except (OSError, IndexError):
        break
    if core != here:
        here = core
        try:
            os.sched_setaffinity(0, {core})
        except OSError:
            pass
    for _ in rounds:
        for _ in spin:
            pass
        os.sched_yield()
"""


class Awake:
    def __init__(self):
        self._helpers = {}
        self._up = True

    def keep(self, tid: int):
        """Keep the core of thread `tid` (threading.get_native_id()) of this process awake from here on."""
        if tid not in self._helpers:
            p = subprocess.Popen([sys.executable, "-I", "-S", "-c", _HELPER, str(os.getpid()), str(tid)],
                                 stdin=subprocess.PIPE, bufsize=0)
            self._helpers[tid] = p
            if not self._up:
                self._say(p, b"r")

    def rest(self):
        """The helpers sleep: nobody is being served."""
        self._all(False)

    def up(self):
        self._all(True)

    def _all(self, up: bool):
        if up != self._up:
            self._up = up
            for p in self._helpers.values():
                self._say(p, b"u" if up else b"r")

    @staticmethod
    def _say(p, what: bytes):
        try:
            p.stdin.write(what)
        except (OSError, ValueError):
            pass                                # it has ended

    def running(self) -> int:
        """Helpers that are alive (0: this system does not let a process have the policy)."""
        return sum(p.poll() is None for p in self._helpers.values())

    def close(self):
        for p in self._helpers.values():
            p.stdin.close()
            p.wait()
        self._helpers.clear()
