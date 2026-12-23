"""The host side of Ora's media turns, with Ora's own code: an operator's chat with an uploaded image or video (or
without a robot observation), an assistant turn written by someone else, the cost of a video before it is sent.

What a chat with media is to the model is decided by the checkpoint's training format, not by the engine: how a
video is sampled within the remaining context, how the turn is tokenized, where its M-RoPE positions are and which
rows leave attention after their step (a video's earlier temporal patches). The official backends lower that with
the checkpoint's adapter (``Qwen35AdapterObservationEncoder.prepare_media_chat``, as the SGLang server does without
TensorRT-LLM); this module calls the same functions and hands the result to the model as FlashRT's
``OraRtx.observe_prefix`` takes it: token ids, positions, lifetime segments, and the media's patch rows for
``vision_embed``. Nothing here runs on the GPU or touches the model, so a turn is prepared off the worker thread.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def host_chat(chat):
    """The chat as the official adapter takes it: its observation's frames as host arrays. A frame the server decoded
    on the device (provider.DeviceFrame) is read back: the adapter lowers the turn through PIL."""
    obs = chat.observation
    if obs is None or not any(hasattr(im, "host") for im in obs.images):
        return chat
    import dataclasses
    images = tuple(im.host() if hasattr(im, "host") else im for im in obs.images)
    return dataclasses.replace(chat, observation=dataclasses.replace(obs, images=images))


class OraHost:
    """The checkpoint's adapter and observation encoder (host only), built on first use."""

    def __init__(self, policy_dir, cameras, embodiment_id: str):
        import torch
        from ora.data.norm_stats import NormStatsRegistry
        from ora.inference.qwen3_5_trt_chat import _load_chat_cfg
        from ora.inference.streaming.trt_backend import Qwen35AdapterObservationEncoder

        policy_dir = Path(policy_dir)
        cfg = _load_chat_cfg(policy_dir)
        self.cfg = cfg
        self.adapter = cfg.adapter_cls(cfg)
        self.adapter._action_tokenizer.configure_decode_device("cpu")
        self.tok = self.adapter.processor.tokenizer
        norm = NormStatsRegistry.from_json(str(policy_dir / "norm_stats.json")).get(embodiment_id)
        self.encoder = Qwen35AdapterObservationEncoder(self.adapter, norm, camera_keys=tuple(cameras),
                                                       embodiment_id=embodiment_id, device=torch.device("cpu"))
        one = lambda text: self._one(text)
        self.think, self.im_end, self.newline = one("<think>"), one("<|im_end|>"), one("\n")
        self.image_pad, self.video_pad = one("<|image_pad|>"), one("<|video_pad|>")
        self.reply_start = self.tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)[-1]

    def _one(self, text: str) -> int:
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{text!r} must be one token")
        return ids[0]

    # ------------------------------------------------------------------------------------------ chat with media
    def prepare_media(self, chat, prompt: str | None, token_budget: int) -> dict:
        """The turn of a chat with an attachment, or without an observation, as the official backends lower it.
        -> ids [n] (through the open assistant header), pos3 [n, 3] (relative), segments [(begin, stop, kept)],
        forced (the route token), patches: per media kind (uint8 patch rows, [(gh, gw) per image / temporal patch],
        the pad token) in prompt order, mean / std for their normalization."""
        from ora.inference.qwen3_5_video_chat import eviction_step_ranges

        if token_budget <= 0:
            raise ValueError("not enough remaining context for a chat reply")
        chat = host_chat(chat)
        prepared = self.encoder.prepare_media_chat(chat, prompt=prompt, token_budget=token_budget)
        ids = prepared["input_ids"].reshape(-1).long()
        if chat.enable_thinking:
            scaffold = self.tok.encode("<think>\n", add_special_tokens=False)
            if ids[-len(scaffold):].tolist() != scaffold:
                raise ValueError("language chat prefix must end with the open thinking scaffold")
            end, forced = ids.numel() - len(scaffold), self.think
        else:
            end, forced = ids.numel() - 1, int(ids[-1])
            if forced != self.reply_start:
                raise ValueError("direct reply prefix must end with the native empty reasoning block")
        if end < 2 or not bool(prepared["attention_mask"].all()):
            raise ValueError("media chat requires an unpadded open assistant prefix")
        # training K / V lifetimes: adjacent kept steps are one segment; the last (kept) one opens the reply
        segments = []
        for begin, stop, kept in eviction_step_ranges(prepared["eviction_step_ids"][:end],
                                                      prepared["eviction_preserved"][:end]):
            if kept and segments and segments[-1][2]:
                segments[-1][1] = stop
            else:
                segments.append([begin, stop, kept])
        if segments[-1][1] != end or not segments[-1][2]:
            raise ValueError("the open assistant prefix must have preserved K/V lifetime")
        pos = prepared["position_ids"].reshape(3, -1)[:, :end].long()
        pos = (pos - pos.min()).t().contiguous().numpy()
        ids = ids[:end].numpy()
        patches = []
        for rows, grids, pad in ((prepared.get("pixel_values"), prepared.get("image_grid_thw"), self.image_pad),
                                 (prepared.get("pixel_values_videos"), prepared.get("video_grid_thw"),
                                  self.video_pad)):
            if rows is None or grids is None or not len(grids):
                continue
            # a video's temporal patch is its own vision item
            items = [(int(h), int(w)) for t, h, w in grids.long().tolist() for _ in range(int(t))]
            if rows.shape[0] != sum(h * w for h, w in items):
                raise ValueError("media patch rows do not match their grids")
            patches.append((rows, items, pad))
        mean, std = self.adapter._image_stats
        return dict(ids=ids, pos3=pos, segments=[tuple(s) for s in segments], forced=forced, patches=patches,
                    mean=mean, std=std, rows=int(end))

    # ------------------------------------------------------------------------------------------ authored plans
    def authored_suffix(self, reasoning: str, max_text_tokens: int) -> list:
        """An externally authored plan as the checkpoint's native complete assistant turn: <think> ... </think> ...
        <|im_end|> \\n, literal text only (the official backends' assistant prefill)."""
        from ora.data.types import Message, ReasoningContent, TextContent
        from ora.models.qwen3_5.adapter_utils import convert_messages_for_template
        from ora.models.qwen3_vl_action.action_content import ROBOT_TASK_DONE_TOKEN

        tok, render = self.tok, self.adapter.render_kwargs
        payload = tok.encode(reasoning, add_special_tokens=False)
        special = set(tok.all_special_ids)
        for marker in ("<think>", "</think>", "<|im_start|>", "<|im_end|>", ROBOT_TASK_DONE_TOKEN):
            ids = tok.encode(marker, add_special_tokens=False)
            special.update(ids if len(ids) == 1 else ())
        if any(t in special or t >= self.adapter.text_vocabulary_size for t in payload):
            raise ValueError("authored reasoning must contain literal text without special or action tokens")
        messages = convert_messages_for_template([
            Message(role="user", content=[TextContent(type="text", text="observation")]),
            Message(role="assistant", content=[ReasoningContent(type="reasoning", text=reasoning)])])
        bare = tok.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True, is_action_generation=True, **render)
        full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=True,
                                       **render)
        bare_ids, full_ids = tok.encode(bare, add_special_tokens=False), tok.encode(full, add_special_tokens=False)
        if not full.startswith(bare) or full_ids[: len(bare_ids)] != bare_ids:
            raise ValueError("authored assistant template must extend the bare assistant header")
        suffix = full_ids[len(bare_ids):]
        if not suffix or suffix[0] != self.think or suffix[-2:] != [self.im_end, self.newline]:
            raise ValueError("authored assistant must have the canonical thinking and turn closure")
        if len(suffix) - 1 > max_text_tokens:
            raise ValueError("authored assistant exceeds max_text_tokens")
        return suffix

    # ------------------------------------------------------------------------------------------ video cost
    def estimate_chat_video(self, query, budget: int) -> dict:
        """An attachment-only video's cost on this checkpoint within `budget` tokens (the server's GET estimate)."""
        from ora.inference.chat_video_sampling import DEFAULT_MAX_DECODED_BYTES, plan_chat_video

        estimator = self.cfg.video_token_estimator()
        plan = plan_chat_video(estimator, token_budget=min(budget, self.cfg.max_token_len),
                               max_decoded_bytes=DEFAULT_MAX_DECODED_BYTES, **query.plan_args())
        height, width = estimator.resized_size(plan.frames, *(plan.resize_to or (query.height, query.width)))
        padded = math.ceil(plan.frames / estimator.temporal_patch_size) * estimator.temporal_patch_size
        return dict(frames=plan.frames, padded_frames=padded, width=width, height=height, tokens=plan.tokens)


class LazyHost:
    """OraHost built on first use (the adapter loads the checkpoint's processor): `get()` from any thread."""

    def __init__(self, policy_dir, cameras, embodiment_id: str):
        import threading
        self._args, self._host, self._lock = (policy_dir, cameras, embodiment_id), None, threading.Lock()

    def get(self) -> OraHost:
        with self._lock:
            if self._host is None:
                self._host = OraHost(*self._args)
            return self._host


def media_tokens(m, prepared: dict) -> list:
    """On the worker: the vision tokens of a prepared turn's media -> [(first row, tokens)] for observe_prefix. The
    patch rows are normalized as the official runtime normalizes them, and each pad run of the turn takes the next
    tokens of its kind."""
    ids, out = prepared["ids"], []
    for rows, grids, pad in prepared["patches"]:
        import torch
        from ora.models.qwen3_vl.vision_utils import normalize_uint8_pixels
        px = normalize_uint8_pixels(rows.to(m.dev), torch.bfloat16, prepared["mean"], prepared["std"])
        tokens = m.vision_embed(px, grids)
        at = np.flatnonzero(ids == pad)
        if len(at) != tokens.shape[0]:
            raise ValueError(f"{tokens.shape[0]} vision tokens for {len(at)} pad rows")
        cuts = np.flatnonzero(np.diff(at) != 1) + 1                    # contiguous pad runs
        o = 0
        for run in np.split(at, cuts):
            out.append((int(run[0]), tokens[o:o + len(run)]))
            o += len(run)
    return out
