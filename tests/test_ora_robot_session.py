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
