"""flashrt_nexus/awake.py: a helper per thread, on that thread's core, at the lowest priority, gone with its process."""
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flashrt_nexus.awake import Awake  # noqa: E402


def cpu_ms(pid):
    f = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    return 1e3 * (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


@unittest.skipUnless(sys.platform == "linux", "Linux only")
class AwakeTest(unittest.TestCase):
    def setUp(self):
        self.awake = Awake()
        self.addCleanup(self.awake.close)

    def helper(self):
        return next(iter(self.awake._helpers.values()))

    def busy(self, seconds=0.3):
        a = cpu_ms(self.helper().pid)
        time.sleep(seconds)
        return cpu_ms(self.helper().pid) - a

    def test_it_runs_beside_the_thread_at_idle_priority(self):
        allowed = os.sched_getaffinity(0)
        core = max(allowed)
        os.sched_setaffinity(0, {core})            # (this thread: the helper must come to its core)
        self.addCleanup(os.sched_setaffinity, 0, allowed)
        self.awake.keep(threading.get_native_id())
        self.awake.keep(threading.get_native_id())
        time.sleep(0.3)
        self.assertEqual(self.awake.running(), 1)
        self.assertEqual(os.sched_getscheduler(self.helper().pid), os.SCHED_IDLE)
        self.assertEqual(os.sched_getaffinity(self.helper().pid), {core})

    def test_it_rests_and_comes_back(self):
        self.awake.keep(threading.get_native_id())
        time.sleep(0.3)
        self.assertGreater(self.busy(), 50)
        self.awake.rest()
        time.sleep(0.05)
        self.assertLess(self.busy(), 30)
        self.awake.up()
        time.sleep(0.05)
        self.assertGreater(self.busy(), 50)

    def test_it_ends_with_its_process_even_while_it_rests(self):
        code = ("import os, sys, threading; sys.path.insert(0, %r)\n"
                "from flashrt_nexus.awake import Awake\n"
                "a = Awake(); a.rest() if sys.argv[1] == 'rest' else None; a.keep(threading.get_native_id())\n"
                "print(a._helpers[threading.get_native_id()].pid, flush=True); import time; time.sleep(0.3); os._exit(1)") % str(ROOT)
        for how in ("rest", "up"):
            pid = int(subprocess.run([sys.executable, "-c", code, how], capture_output=True, text=True).stdout)
            for _ in range(50):
                try:
                    gone = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z"
                except (FileNotFoundError, ProcessLookupError):
                    gone = True
                if gone:
                    break
                time.sleep(0.05)
            self.assertTrue(gone, how)


if __name__ == "__main__":
    unittest.main()
