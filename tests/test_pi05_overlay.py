"""Exercise Pi0.5 staged publication and cleanup without a CUDA dependency."""
import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from serve.producer_plugins import pi05


class NativeExport(unittest.TestCase):
    def setUp(self):
        self.runtime = Mock(ptr=71)
        self.runtime.ports.return_value = [{"name": "noise", "dtype": "f16"}]
        self.model = SimpleNamespace(chunk_size=10, norm_stats={
            "actions": {"q01": [-1.0] * 7, "q99": [1.0] * 7}},
            export_model_runtime=self.export)
        self.lib = Mock()
        self.lib.frt_pi05_model_runtime_create_over.side_effect = self.create
        self.rc = 0
        self.ptr = 71

    def export(self, **options):
        self.assertEqual(options["io"], "native")
        self.assertEqual(options["robot_action_dim"], 7)
        self.assertEqual(options["native_overlay"](38), 71)
        return self.runtime

    def create(self, declaration, config, result):
        self.assertEqual(declaration.value, 38)
        cfg = ctypes.cast(config, ctypes.POINTER(pi05.Pi05RuntimeConfig)).contents
        self.assertEqual((cfg.robot_action_dim, cfg.num_views, cfg.chunk), (7, 3, 10))
        self.assertEqual(cfg.action_dtype, pi05.dtype_to_pi05("f16"))
        ctypes.cast(result, ctypes.POINTER(ctypes.c_void_p))[0] = self.ptr
        return self.rc

    def invoke(self):
        with patch.object(ctypes, "CDLL", return_value=self.lib):
            return pi05.export_native_runtime(
                self.model, None, "pi05.so", 3, 7, "context_action", "fp16", {})

    def test_single_owner(self):
        handle = self.invoke()
        self.runtime.release.assert_not_called()
        handle.release()
        self.runtime.release.assert_called_once()

    def test_bad_dtype_releases_published_overlay(self):
        self.runtime.ports.return_value[0]["dtype"] = "bf16"
        with self.assertRaisesRegex(RuntimeError, "dtype"):
            self.invoke()
        self.runtime.release.assert_called_once()

    def test_failed_overlay_does_not_publish(self):
        for self.rc, self.ptr in ((-1, None), (0, None)):
            with self.assertRaisesRegex(RuntimeError, "create_over"):
                self.invoke()
            self.runtime.release.assert_not_called()


if __name__ == "__main__":
    unittest.main()
