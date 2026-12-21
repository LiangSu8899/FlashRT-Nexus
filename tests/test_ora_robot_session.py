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

    def act(self, *, timing):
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

    async def test_top_k_only_respects_model_validation(self):
        self.model.set_action_sampling.side_effect = ValueError("action graph")
        with self.assertRaisesRegex(ValueError, "action graph"):
            await self.infer(observation(top_k=0))
        self.model.set_action_sampling.assert_called_once_with(self.model.t_base0, 0)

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
        self.model.set_action_sampling.assert_called_with(0.3, 7)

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
