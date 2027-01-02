"""Exercise the Ora worker and episode lifecycle without Ora, checkpoints or a GPU."""
import asyncio
import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


def load_session():
    root = Path(__file__).resolve().parents[1]
    with (
        patch.object(sys, "path", [str(root / "examples"), str(root), *sys.path]),
        patch.dict(sys.modules, {"ora.inference.streaming.backend": Mock()}),
    ):
        return importlib.import_module("ora_robot.session")


ora = load_session()
provider = SimpleNamespace(**ora.model_frames.__globals__)     # the provider module the session imported


def observation(value=1, top_k=None):
    return SimpleNamespace(images=(np.array([value]),), state=np.array([value]),
                           action_top_k=top_k, action_temperature=None, text_temperature=None)


class OraSessionTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = m = Mock(t_base=0.05, t_base0=0.05, preserved_len=0, turn_rows=1, opening=False, drafter=None)
        m.L.tok.decode.side_effect = lambda ids, skip_special_tokens: "x" * len(ids)
        m.L.is_action.side_effect = lambda route: route == "action"
        m.sampling_state.return_value = (0.05, 0)
        m.think.return_value = SimpleNamespace(tokens=[1], route="text")
        m.capsule.return_value = "before"
        m.reset.side_effect = lambda: setattr(m, "state", "fresh")
        m.restore.side_effect = lambda cap: setattr(m, "state", cap)
        m.observe.side_effect = self.observe
        m.act.side_effect = self.act
        backend = ora.OraFlashRtBackend(m)
        self.addCleanup(backend.ex.shutdown)
        self.session = await backend.open_session(SimpleNamespace(prompt="task"))

    def observe(self, images, state, *, timing, **kwargs):
        timing.update(vision_ms=0, prefill_ms=0, route_ms=0)
        self.model.state = "observed"
        return "text" if self.model.observe.call_count == 1 or kwargs.get("reply") else "action"

    def act(self, *, timing, top_k=None):
        timing.update(action_ms=0, fsq_ms=0)
        self.model.state = "acted"
        return SimpleNamespace(tokens=[2], actions=[3], repeat_triggered=False)

    async def infer(self, obs):
        return [event async for event in self.session.infer(obs)]

    async def test_reset_discards_matching_prediction(self):
        await self.infer(observation())
        await self.session.reset()
        self.assertEqual(self.model.act.call_count, 1)
        await self.infer(observation())
        self.assertEqual(self.model.act.call_count, 2)
        self.assertEqual(self.session.counts["spec_hits"], 0)
        self.assertFalse(self.model.observe.call_args.kwargs["reuse_vision"])

    async def test_reset_does_not_restore_mismatched_prediction(self):
        await self.infer(observation())
        await self.session.reset()
        await self.infer(observation(2))
        self.model.restore.assert_not_called()
        self.assertEqual(self.session.counts["spec_misses"], 0)

    async def test_reset_clears_pending_text_and_future(self):
        await self.infer(observation())
        self.session.last_text = observation()
        await self.session.reset()
        self.assertIsNone(self.session.last_text)
        self.assertIsNone(self.session.spec_fut)
        self.assertIsNone(self.session.spec)

    async def test_failed_prediction_rolls_back_before_retry(self):
        self.model.act.side_effect = RuntimeError("failed action")
        with self.assertLogs(ora.__name__, level="WARNING"):
            await self.infer(observation())
            await asyncio.get_running_loop().run_in_executor(self.session.ex, lambda: None)
        self.model.restore.assert_called_once_with("before")
        self.assertEqual(self.model.state, "before")
        self.assertIsNone(self.session.spec)
        self.model.act.side_effect = self.act
        await self.infer(observation())
        self.assertEqual(self.model.act.call_count, 2)

    async def test_failed_restore_blocks_inference_until_reset(self):
        self.model.act.side_effect = RuntimeError("failed action")
        self.model.restore.side_effect = RuntimeError("failed restore")
        with self.assertLogs(ora.__name__, level="WARNING"):
            await self.infer(observation())
            with self.assertRaisesRegex(RuntimeError, "failed restore"):
                await self.infer(observation())
        self.assertEqual(self.model.observe.call_count, 2)
        await self.session.reset()
        self.model.act.side_effect = self.act
        await self.infer(observation())
        self.assertEqual(self.model.observe.call_count, 3)

    async def test_another_action_top_k_is_the_turns_own(self):
        self.model.observe.side_effect = lambda *a, timing, **k: timing.update(vision_ms=0, prefill_ms=0,
                                                                               route_ms=0) or "action"
        self.model.k_action = 25
        await self.infer(observation(top_k=0))
        self.model.set_action_sampling.assert_called_once_with(self.model.t_base0, None)
        self.assertEqual(self.model.act.call_args.kwargs["top_k"], 0)
        await self.infer(observation(top_k=25))                         # the model's own: from its graph
        self.assertNotIn("top_k", self.model.act.call_args.kwargs)

    async def test_media_chat_and_authored_plan(self):
        host = Mock()
        host.get.return_value = host
        host.prepare_media.return_value = dict(ids=np.arange(4), pos3=np.zeros((4, 3)), segments=[(0, 4, True)],
                                               forced="reply", patches=[], mean=0.5, std=0.5, rows=4)
        host.authored_suffix.return_value = [7, 8, 9]
        self.session.host = host
        m = self.model
        m.observe_prefix.side_effect = lambda *a, timing, **k: timing.update(prefill_ms=0, route_ms=0) or "text"
        m.dec.max_seq, m.max_text, m.preserved_len = 1000, 100, 10
        upload = SimpleNamespace(text="what is this?", observation=None, attachment=object(), enable_thinking=True,
                                 text_temperature=None, text_top_k=None)
        events = [e async for e in self.session.infer_chat(upload)]
        self.assertTrue(events)
        self.assertEqual(host.prepare_media.call_args.args[1:], (None, 1000 - 10 - 100 - 4))
        self.assertEqual(m.observe_prefix.call_args.args[4], "reply")
        self.assertIsNone(self.session.last_text)                       # no frame to expect again
        tokens = await self.session.prefill_assistant(SimpleNamespace(reasoning="plan", observation=observation(3)))
        self.assertEqual(tokens, (7, 8, 9))
        m.append_assistant.assert_called_once_with([7, 8, 9])
        self.assertFalse(self.session.chat_active)

    async def test_operator_chat_stands_on_the_observation_then_is_text_alone(self):
        chat = lambda text, thinking=True: SimpleNamespace(text=text, observation=observation(5), attachment=None,
                                                           enable_thinking=thinking)
        await self.infer(observation())                      # a reasoning turn; its frame's turn is computed ahead
        await asyncio.get_running_loop().run_in_executor(self.session.ex, lambda: None)
        self.assertIsNotNone(self.session.spec)
        events = [e async for e in self.session.infer_chat(chat("what now?"))]
        self.assertTrue(events)
        self.model.restore.assert_called_once_with("before")    # the predicted turn is not the operator's message
        kw = self.model.observe.call_args.kwargs
        self.assertEqual((kw["text"], kw["reply"]), ("what now?", "think"))
        self.assertEqual(self.model.think.call_args.kwargs["keep_done"], False)
        [e async for e in self.session.infer_chat(chat("and then?", thinking=False))]
        args, kw = self.model.observe.call_args
        self.assertEqual((args, kw["text"], kw["reply"]), ((None, None), "and then?", "direct"))
        self.assertIsNone(self.session.last_text)            # no frame is expected again after a chat

    async def test_a_chat_reply_leaves_the_action_sampling(self):
        chat = SimpleNamespace(text="what now?", observation=observation(5), attachment=None, enable_thinking=True)
        o = observation()
        o.action_temperature = 0.6                           # the client's own base, other than the server's
        await self.infer(o)
        await asyncio.get_running_loop().run_in_executor(self.session.ex, lambda: None)
        before = self.model.set_action_sampling.call_count
        [e async for e in self.session.infer_chat(chat)]
        # a reply samples no action; setting the server's base here would restart the adaptive temperature
        self.assertEqual(self.model.set_action_sampling.call_count, before)

    async def test_text_options_and_proprioception(self):
        o = observation()
        o.temperature, o.top_k, o.text_temperature, o.proprioception_enabled = 0.3, 7, 0.1, False
        await self.infer(o)
        self.assertIsNone(self.model.observe.call_args.args[1])              # no state text
        self.assertEqual({k: self.model.think.call_args.kwargs[k] for k in ("temperature", "top_k", "keep_done")},
                         dict(temperature=0.1, top_k=7, keep_done=True))
        self.model.set_action_sampling.assert_called_with(0.3, None)        # the top-k is the turn's (act)

    async def test_matching_prediction_is_reused(self):
        await self.infer(observation())
        await self.infer(observation())
        self.assertEqual(self.model.act.call_count, 1)
        self.assertEqual(self.session.counts["spec_hits"], 1)

    async def test_changed_observation_restores_and_recomputes(self):
        await self.infer(observation())
        await self.infer(observation(2))
        self.model.restore.assert_called_once_with("before")
        self.assertEqual(self.model.act.call_count, 2)

    async def test_text_top_k_outside_the_sampler_is_refused_where_it_arrives(self):
        m, s = self.model, self.session
        m.text_T, m.text_k = 0.1, 10                       # the server's own text sampling
        s.text_top_k_max = 64                              # serve.py reads it from the kernel library
        ns = lambda **kw: SimpleNamespace(**{**vars(observation()), **kw})
        for o in (ns(text_top_k=80), ns(text_top_k=0), ns(top_k=100), ns(top_k=65, temperature=0.5),
                  ns(text_top_k=65, text_temperature=0.3)):
            with self.assertRaisesRegex(ValueError, "top 1 to 64"):
                await self.infer(o)
        chat = SimpleNamespace(observation=ns(text_top_k=80), text_temperature=None, text_top_k=None)
        with self.assertRaisesRegex(ValueError, "top 1 to 64"):
            [e async for e in s.infer_chat(chat)]
        self.assertEqual(m.observe.call_count, 0)          # refused before the turn: nothing ran
        # served: inside the range; greedy text does not look at top-k; a backend without a limit checks nothing
        for T, k in ((None, 64), (None, 1), (0.0, 80), (0.0, 0), (0.7, None)):
            ora.check_text_top_k(m, 64, T, k)
        m.text_T = 0.0
        ora.check_text_top_k(m, 64, None, 500)
        ora.check_text_top_k(m, None, 0.5, 500)

    async def test_debug_fields_carry_the_prepare_and_decode_times(self):
        await self.infer(observation())
        await self.infer(observation(2))
        fields = ora.BackendDebugEvent.call_args.kwargs["fields"]
        self.assertEqual({"server.prepare_ms", "server.decode_ms", "server.turn_ms", "server.resident_tokens"}
                         - set(fields), set())

    def test_without_the_adapter_the_backend_has_no_video_estimate(self):
        backend = ora.OraFlashRtBackend(self.model)        # no adapter: the hello says chat_attachments false
        self.addCleanup(backend.ex.shutdown)
        self.assertIsNone(backend.text_top_k_max)
        self.assertIsNone(getattr(backend, "estimate_chat_video", None))      # the official server answers 404
        host = Mock()
        host.get.return_value.estimate_chat_video.return_value = {"frames": 4}
        self.model.dec.max_seq, self.model.max_text = 1000, 100
        with_adapter = ora.OraFlashRtBackend(self.model, host=host)
        self.addCleanup(with_adapter.ex.shutdown)
        self.assertEqual(with_adapter.estimate_chat_video("query"), {"frames": 4})
        host.get.return_value.estimate_chat_video.assert_called_once_with("query", 1000 - 100 - 4)

    async def test_the_backend_gives_its_text_top_k_limit_to_its_sessions(self):
        m = self.model
        m.text_T, m.text_k = 0.1, 10
        backend = ora.OraFlashRtBackend(m, host=Mock())    # (the adapter: a chat without an observation needs it)
        self.addCleanup(backend.ex.shutdown)
        backend.text_top_k_max = 64                        # as serve.py sets it, from the kernel library
        session = await backend.open_session(SimpleNamespace(prompt="task"))
        self.assertEqual(session.text_top_k_max, 64)
        with self.assertRaisesRegex(ValueError, "top 1 to 64"):
            [e async for e in session.infer(SimpleNamespace(**{**vars(observation()), "text_top_k": 80}))]
        # a chat without an observation carries its own options
        chat = SimpleNamespace(observation=None, text_temperature=0.3, text_top_k=80, attachment=None)
        with self.assertRaisesRegex(ValueError, "top 1 to 64"):
            [e async for e in session.infer_chat(chat)]
        self.assertEqual(m.observe.call_count, 0)

    async def test_the_last_fragment_of_a_text_turn(self):
        """A turn that ends on half a character sends what is left, as the official backend does; a turn that ends
        the task sends nothing after its text."""
        m = self.model
        m.L.think, m.L.im_end = "think", "end"
        m.L.tok.decode.side_effect = lambda ids, skip_special_tokens: "".join("\ufffd" if i == 9 else "x" for i in ids)

        def think(on_tokens, timing, **options):
            on_tokens([1, 9])                              # a character, then half of one
            return SimpleNamespace(tokens=[1, 9], route=self.route)

        m.think.side_effect = think
        m.observe.side_effect = lambda *a, timing, **k: timing.update(vision_ms=0, prefill_ms=0, route_ms=0) or "text"
        for self.route, deltas in (("text", [((1,), "x"), ((9,), "\ufffd")]), ("done", [((1,), "x")])):
            ora.BackendTextDeltaEvent.reset_mock()
            ora.BackendTaskDoneEvent.reset_mock()
            await self.session.reset()
            await self.infer(observation())                # (the first turn of an episode is a text turn)
            sent = [(c.kwargs["token_ids"], c.kwargs["text"]) for c in ora.BackendTextDeltaEvent.call_args_list]
            self.assertEqual(sent, deltas)                 # every fragment with its tokens (the official class's rule)
            self.assertEqual(ora.BackendTaskDoneEvent.call_count, self.route == "done")

    async def test_task_done_as_the_route_is_that_event_alone(self):
        m = self.model
        m.observe.side_effect = lambda *a, timing, **k: timing.update(vision_ms=0, prefill_ms=0, route_ms=0) or m.L.done
        ora.BackendRouteEvent.reset_mock()
        ora.BackendTaskDoneEvent.reset_mock()
        events = await self.infer(observation())
        ora.BackendRouteEvent.assert_not_called()          # the official backends send no route before task done
        ora.BackendTaskDoneEvent.assert_called_once_with(m.L.done)
        self.assertEqual(events, [ora.BackendTaskDoneEvent.return_value])
        m.finish_done.assert_called_once_with()


class Decode:
    """FlashRT's JpegRgb.begin(): a launched decode; finish() gives a frame per image, None for one it does not take."""

    def __init__(self, frames):
        self.frames, self.asked = frames, 0

    def finish(self):
        self.asked += 1
        return self.frames


class FramesAheadTest(unittest.IsolatedAsyncioTestCase):
    """The frames in the vision tower before their turn, the action program launched from observe()."""

    async def asyncSetUp(self):
        m = self.model = Mock(t_base=0.05, t_base0=0.05, preserved_len=0, turn_rows=1, opening=False, drafter=None,
                              host_ahead=True, k_action=25)
        m.L.is_action.return_value = True
        m.prep.frames = [np.zeros((4, 6, 3), np.uint8)]
        m.observe.side_effect = lambda *a, timing, **k: timing.update(vision_ms=1, prefill_ms=1, route_ms=0) or "action"
        m.act.side_effect = lambda *, timing, top_k=None: (timing.update(action_ms=1, fsq_ms=0)
                                                           or SimpleNamespace(tokens=[2], actions=[3], repeat_triggered=False))
        m.act_sampling.return_value = ((0.6, 4), (0.5, 4))
        m.sampling_state.return_value = (0.05, 0)
        m.encode_ahead.side_effect = lambda frames: ("run", int(frames[0][0, 0, 0]))
        self.backend = ora.OraFlashRtBackend(m)
        self.addCleanup(self.backend.ex.shutdown)
        self.session = await self.backend.open_session(SimpleNamespace(prompt="task"))

    def batch(self, value, taken=True, shape=(4, 6, 3), official=None):
        decode = Decode([np.full(shape, value, np.uint8) if taken else None])
        return provider.FrameBatch(decode, [bytes([value])], [shape],
                                   official or (lambda i: np.full(shape, 99, np.uint8))), decode

    async def infer(self, frames, top_k=None):
        obs = SimpleNamespace(images=frames, state=np.zeros(1), action_top_k=top_k, action_temperature=None,
                              text_temperature=None)
        return [e async for e in self.session.infer(obs)]

    def last(self):
        return self.model.observe.call_args.kwargs

    async def test_the_turn_takes_the_run_of_its_frames(self):
        b, decode = self.batch(7)
        self.assertEqual((b.frames[0].shape, decode.asked), ((4, 6, 3), 0))       # (the shape waits for nothing)
        self.backend.frames_ahead(b.frames)
        await self.infer(b.frames)
        self.assertEqual(self.last()["ahead"], ("run", 7))
        self.assertFalse(self.last()["reuse_vision"])
        self.assertTrue(self.last()["act"])
        self.assertEqual(decode.asked, 1)
        self.model.sampling_state.assert_not_called()      # (nothing is read between the route and the action)
        # the same frame again: nothing to run, and the turn reuses the tower's output
        self.backend.frames_ahead(b.frames)
        await self.infer(b.frames)
        self.assertEqual(self.model.encode_ahead.call_count, 1)
        self.assertTrue(self.last()["reuse_vision"])
        self.assertNotIn("ahead", self.last())

    async def test_a_finished_batch_and_its_frames_do_not_hold_each_other(self):
        """The decoder gives a frame's buffer out again once no one holds the frame (JpegRgb looks at the reference
        count). A frame that kept its batch, which keeps its frames, would be let go only at the interpreter's next
        collection, and the decoder would make a new buffer -- a device allocation -- for every frame until then."""
        import gc
        import weakref
        gc.disable()
        self.addCleanup(gc.enable)
        b, decode = self.batch(7)
        frame = b.frames[0]
        self.assertEqual(int(frame.tensor[0, 0, 0]), 7)
        self.assertIs(frame.batch, None)
        self.assertEqual(int(frame.tensor[0, 0, 0]), 7)      # (taken again: nothing left to finish)
        pixels = weakref.ref(decode.frames[0])
        del decode.frames[:], decode, b, frame
        self.assertIsNone(pixels())

    async def test_frames_sent_again_before_their_turn_are_reused_by_it(self):
        b, _ = self.batch(7)
        self.backend.frames_ahead(b.frames)                  # (a message that did not come to its turn)
        self.backend.frames_ahead(b.frames)
        await self.infer(b.frames)
        self.assertEqual(self.model.encode_ahead.call_count, 1)
        self.assertTrue(self.last()["reuse_vision"])
        self.assertNotIn("ahead", self.last())               # (the turn is not timed from the earlier message)

    async def test_an_image_the_decoder_does_not_take_is_the_official_ones(self):
        b, _ = self.batch(7, taken=False)
        self.backend.frames_ahead(b.frames)
        await self.infer(b.frames)
        self.assertEqual(self.last()["ahead"], ("run", 99))

        def refuse(i):
            raise ValueError("Invalid observation JPEG")
        b, _ = self.batch(8, taken=False, official=refuse)
        with self.assertLogs(ora.__name__, level="WARNING"):
            self.backend.frames_ahead(b.frames)
            with self.assertRaisesRegex(ValueError, "Invalid observation JPEG"):
                await self.infer(b.frames)

    async def test_frames_of_another_observation_are_not_taken(self):
        a, b = self.batch(1)[0], self.batch(2)[0]
        self.backend.frames_ahead(a.frames)
        self.backend.frames_ahead(b.frames)
        for frames in (a.frames, b.frames):                  # (the tower holds b's, and then a's)
            await self.infer(frames)
            self.assertNotIn("ahead", self.last())
            self.assertFalse(self.last()["reuse_vision"])

    async def test_other_cameras_a_failure_and_a_reset(self):
        b, _ = self.batch(3, shape=(2, 2, 3))                # not the program's cameras: its general path
        self.backend.frames_ahead(b.frames)
        await self.infer(b.frames)
        self.model.encode_ahead.assert_not_called()
        run, self.model.encode_ahead.side_effect = self.model.encode_ahead.side_effect, RuntimeError("no")
        b, _ = self.batch(4)
        with self.assertLogs(ora.__name__, level="WARNING"):
            self.backend.frames_ahead(b.frames)
            await self.infer(b.frames)
        self.assertNotIn("ahead", self.last())
        self.assertFalse(self.last()["reuse_vision"])
        self.model.encode_ahead.side_effect = run
        b, _ = self.batch(5)
        self.backend.frames_ahead(b.frames)
        await self.session.reset()
        await self.infer(b.frames)
        self.assertNotIn("ahead", self.last())
        self.assertFalse(self.last()["reuse_vision"])

    async def test_a_turn_with_its_own_top_k_is_not_launched_ahead(self):
        b, _ = self.batch(6)
        await self.infer(b.frames, top_k=3)
        self.assertNotIn("act", self.last())
        self.assertEqual(self.model.act.call_args.kwargs["top_k"], 3)


class PlainHeaderTest(unittest.TestCase):
    def test_what_it_accepts_the_official_check_accepts(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("needs PIL")
        import io
        a = np.random.default_rng(0).integers(0, 256, (40, 56, 3), dtype=np.uint8)

        def jpeg(image, **kw):
            out = io.BytesIO()
            Image.fromarray(image).save(out, "JPEG", **kw)
            return out.getvalue()
        plain = jpeg(a, quality=85)
        for data in (plain, jpeg(a, quality=100, subsampling=0), jpeg(a, quality=30, optimize=True)):
            self.assertTrue(provider.plain_header(data, (40, 56, 3)))
        for data, shape in ((plain, (56, 40, 3)), (jpeg(a, progressive=True), (40, 56, 3)), (jpeg(a[..., 0]), (40, 56, 3)),
                            (jpeg(a, comment=b"x"), (40, 56, 3)), (jpeg(a, exif=Image.Exif().tobytes() + b"x"), (40, 56, 3)),
                            (b"", (40, 56, 3)), (b"\xff\xd8\xff", (40, 56, 3)), (a.tobytes(), (40, 56, 3))):
            self.assertFalse(provider.plain_header(data, shape))
        # every truncation and every changed byte of the header: accepted only where PIL opens it with that size
        end = plain.index(b"\xff\xda") + 14
        rng = np.random.default_rng(1)
        cases = [plain[:n] for n in range(0, end)]
        for i in range(end):
            for v in rng.integers(0, 256, 4):
                cases.append(plain[:i] + bytes([v]) + plain[i + 1:])
        accepted = 0
        for data in cases:
            if provider.plain_header(data, (40, 56, 3)):
                accepted += 1
                with Image.open(io.BytesIO(data), formats=("JPEG",)) as im:
                    self.assertEqual((im.mode, im.height, im.width), ("RGB", 40, 56))
        self.assertGreater(accepted, 100)


class DeviceFrameTest(unittest.TestCase):
    """A frame decoded on the device: what the model takes, what equality means, and its pixels as an array."""

    def setUp(self):
        names = ora.model_frames.__globals__                 # the provider module the session imported
        self.provider = SimpleNamespace(**{k: names[k] for k in ("DeviceFrame", "model_frames", "same_frame")})
        self.pixels = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
        self.reads = 0

        def cpu():
            self.reads += 1
            return SimpleNamespace(numpy=lambda: self.pixels)
        self.tensor = SimpleNamespace(shape=self.pixels.shape, cpu=cpu)

    def test_model_takes_the_tensor_and_equality_is_the_payload(self):
        p = self.provider
        a, b, c = p.DeviceFrame(self.tensor, b"jpeg-1"), p.DeviceFrame(object(), b"jpeg-1"), p.DeviceFrame(object(), b"jpeg-2")
        self.assertEqual(a.shape, (2, 3, 3))
        self.assertIs(p.model_frames([a, self.pixels])[0], self.tensor)
        self.assertTrue(p.same_frame(a, b))
        self.assertFalse(p.same_frame(a, c))
        self.assertFalse(p.same_frame(a, self.pixels))
        self.assertEqual(self.reads, 0)                      # nothing above read the pixels back

    def test_array_users_get_the_pixels_read_back_once(self):
        frame = self.provider.DeviceFrame(self.tensor, b"jpeg")
        self.assertTrue(np.array_equal(np.asarray(frame), self.pixels))
        self.assertEqual(np.asarray(frame, dtype=np.float32).dtype, np.float32)
        self.assertIs(frame.host(), self.pixels)
        self.assertEqual(self.reads, 1)

    def test_media_chat_is_handed_host_arrays(self):
        """The official adapter lowers a chat with media through PIL: it gets the frames' pixels, not the frames."""
        import dataclasses
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root / "examples" / "ora_robot"), *sys.path]):
            media = importlib.import_module("media")

        @dataclasses.dataclass(frozen=True)
        class Obs:
            images: tuple
            state: object = None

        @dataclasses.dataclass(frozen=True)
        class Chat:
            observation: object
            text: str = "what is this?"

        plain = np.zeros((2, 3, 3), np.uint8)
        chat = Chat(Obs((self.provider.DeviceFrame(self.tensor, b"jpeg"), plain)))
        out = media.host_chat(chat)
        self.assertIs(out.observation.images[0], self.pixels)
        self.assertIs(out.observation.images[1], plain)
        self.assertEqual(out.text, chat.text)
        self.assertIs(media.host_chat(Chat(None)).observation, None)
        untouched = Chat(Obs((plain,)))
        self.assertIs(media.host_chat(untouched), untouched)
