"""CPU regression tests for the opt-in scenario."""

import json
import tempfile
import time
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import run
from rua_control import admission


class HostTests(TestCase):
    def test_default_is_one_attempt_with_private_caches(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["run.py", "--run", str(Path(d) / "out")]
            for flag in (
                "flashrt",
                "harness",
                "libero",
                "libero-pro",
                "sam3",
                "sam-checkpoint",
                "model",
                "draft",
                "engine-python",
            ):
                argv.extend(["--" + flag, d])
            with patch("sys.argv", argv):
                args = run.options()
                self.assertEqual(args.jobs, [("libero_object_t0", 17, 13)])
                self.assertEqual(args.repeat, 1)
                self.assertIsNone(args.flashinfer_workspace)
                self.assertIsNone(args.flashinfer_cache)
            workspace = Path(d).absolute() / "jit"
            with patch("sys.argv", argv + ["--flashinfer-workspace", str(workspace)]):
                self.assertEqual(run.options().flashinfer_workspace, workspace)
            self.assertFalse(workspace.exists())

    def test_unique_starts(self):
        jobs = list(run.starts())
        self.assertEqual(len(set(jobs)), 36)
        self.assertEqual(sum(tick is not None for _, _, tick in jobs), 20)

    def test_reject_stale_or_wrong_parent_before_dispatch(self):
        with tempfile.TemporaryDirectory() as d, patch.object(admission, "admission") as admit:
            work = Path(d)
            now = time.monotonic()
            (work / "parent.json").write_text(
                json.dumps(dict(salt="key", parent="r", since=now - 10))
            )
            valid = dict(salt="key", parent="r-suffix", at=now, free=108, hit=8000, refundable=2)
            for override in (
                dict(at=now - 8),
                dict(at=now + 300),
                dict(salt="other"),
                dict(parent="replacement"),
                dict(refundable=-1),
                dict(free=True),
            ):
                (work / "residency.json").write_text(json.dumps({**valid, **override}))
                self.assertFalse(admission.resident(work, "key")[0])
            admit.assert_not_called()
            (work / "residency.json").write_text(json.dumps(valid))
            admit.return_value.return_value = 1
            self.assertEqual(admission.resident(work, "key"), (True, 8000, 108, 2))
            admit.assert_called_once()
