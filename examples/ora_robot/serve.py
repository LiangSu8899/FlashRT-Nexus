"""Serve an Ora policy with the FlashRT native backend behind the official Ora streaming server.

Same wire protocol, admission, cameras and contract fields as ``scripts/serve_qwen35_trt_streaming.py``; the model
is FlashRT's Ora program for the card (native kernels, CUDA graphs, DFlash 2) and the episode session is
``examples/ora_robot/session.py``. Run from an Ora checkout (``ora`` importable) with FlashRT on the path, as a file
(the TensorRT-LLM wheel of the official environment installs a top-level ``examples`` package) or as a module:

  python <FlashRT-Nexus>/examples/ora_robot/serve.py --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> \\
      --port 23171 --camera base_0_rgb=450x600 --camera left_wrist_0_rgb=450x600 --camera right_wrist_0_rgb=450x600
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402

from ora.data.norm_stats import NormStatsRegistry  # noqa: E402
from ora.data.robots import get_robot_config  # noqa: E402
from ora.inference.streaming import StreamingInferenceServer, StreamingServerCfg  # noqa: E402
from ora.inference.streaming.startup_warmup import DEFAULT_WARMUP_PROMPT, warm_up_backend  # noqa: E402

from flash_rt.hardware.blackwell import hybrid_sm120 as hy  # noqa: E402
from flash_rt.models.ora.image_rtx import smart_resize  # noqa: E402

if __package__:
    from .fleet import OraFleetBackend  # noqa: E402
    from .media import LazyHost  # noqa: E402
    from .provider import DeviceFrame, FrameBatch, ora_model, plain_header  # noqa: E402
    from .session import OraFlashRtBackend  # noqa: E402
    from .targets import program_class, shared_observations  # noqa: E402
else:   # run as a file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # flashrt_nexus
    from fleet import OraFleetBackend  # noqa: E402
    from media import LazyHost  # noqa: E402
    from provider import DeviceFrame, FrameBatch, ora_model, plain_header  # noqa: E402
    from session import OraFlashRtBackend  # noqa: E402
    from targets import program_class, shared_observations  # noqa: E402

EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"


class _ParallelJpegServer(StreamingInferenceServer):
    """The official server with the cameras' JPEGs decoded concurrently (PIL releases the GIL while decoding): the
    official parsing runs unchanged and finds each image already decoded by the same function, byte for byte."""

    def __init__(self, *args, **kwargs):
        from concurrent.futures import ThreadPoolExecutor
        import ora.inference.streaming.server as srv

        super().__init__(*args, **kwargs)
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="jpeg")
        self._decoded = {}
        self._decode = srv.decode_jpeg_rgb
        decoded, decode = self._decoded, srv.decode_jpeg_rgb

        def lookup(payload, shape):
            hit = decoded.pop(id(payload), None)
            if hit is None or hit[0] is not payload or hit[1] != shape:
                return decode(payload, shape)
            if isinstance(hit[2], BaseException):
                raise hit[2]
            return hit[2]

        srv.decode_jpeg_rgb = lookup

    def _observation_from_message(self, message, camera_shapes=None):
        if message.get("image_encoding") == "jpeg":
            images = tuple(message.get("images") or ())
            shapes = self.config.camera_shapes if camera_shapes is None else camera_shapes
            if len(images) == len(shapes) and sum(h * w * c for h, w, c in shapes) <= self.config.max_message_size:
                futs = [self._pool.submit(self._decode, im, sh) for im, sh in zip(images, shapes)]
                for im, sh, f in zip(images, shapes, futs):
                    try:
                        self._decoded[id(im)] = (im, sh, f.result())
                    except BaseException as e:   # raised where the official parser decodes this image
                        self._decoded[id(im)] = (im, sh, e)
        try:
            return super()._observation_from_message(message, camera_shapes)
        finally:
            self._decoded.clear()


class _DeviceJpegServer(StreamingInferenceServer):
    """The official server with the cameras' JPEGs decoded on the GPU and left there: the model reads the frames
    without a host copy. Each image's header is checked by the official rule first (JPEG, RGB, the contract's size),
    then the pixels are decoded on the device.

    exact (the default): FlashRT's decoder, whose pixels are libjpeg's -- the official decoder's -- bit for bit
    (flash_rt.hardware.blackwell.jpeg_rgb); an image it does not take (not a plain baseline JPEG) goes to the official
    decoder, which decodes it or raises its own error.
    not exact: nvJPEG through torchvision, one batch per observation. Its chroma upsampling and IDCT are not
    libjpeg's: the pixels differ from the official decoder's (README, --jpeg).
    ahead: PIL opens an image for the header check only when its header is not the plain one (plain_header). With
    exact and a backend that has frames_ahead, the decode of an observation's frames is launched and handed to the
    backend at once: its worker finishes it and takes the frames to the vision tower while this thread admits the
    message (provider.FrameBatch). The same frame sent again is not decoded again."""

    def __init__(self, *args, exact: bool = True, ahead: bool = False, robots: int = 1, **kwargs):
        import ora.inference.streaming.server as srv

        super().__init__(*args, **kwargs)
        self._decoded = {}
        self._exact = exact
        self._lock = threading.Lock()
        self._stream = torch.cuda.Stream()
        if exact:
            from flash_rt.hardware.blackwell import jpeg_rgb
            shapes = self.config.camera_shapes
            self._jpeg = jpeg_rgb.JpegRgb(images=min(4, max(1, len(shapes))),
                                          max_pixels=max(1 << 20, max(h * w for h, w, _ in shapes)))
            if hasattr(self._jpeg, "reserve"):        # every robot's held frames, before serving: a request then
                # makes no device allocation (one beside a loaded card was seen to hold the whole server for seconds)
                self._jpeg.reserve([(h, w) for h, w, _ in shapes], frames=3 * max(1, robots))
        self._ahead = bool(ahead and exact and hasattr(self._backend, "frames_ahead"))
        self._plain = bool(ahead)                     # the official check only for a header that is not the plain one
        self._last = ()                               # the frames of the last observation launched
        decoded, decode = self._decoded, srv.decode_jpeg_rgb
        self._official_decode = decode

        def lookup(payload, shape):
            hit = decoded.pop(id(payload), None)
            if hit is None or hit[0] is not payload or hit[1] != shape:
                return decode(payload, shape)
            if isinstance(hit[2], BaseException):
                raise hit[2]
            return hit[2]

        srv.decode_jpeg_rgb = lookup

    @staticmethod
    def _header(payload, shape):
        """The official decoder's checks before it allocates pixels (ora.robot.protocol.decode_jpeg_rgb)."""
        from io import BytesIO

        from PIL import Image

        from ora.robot.protocol import ProtocolError
        try:
            with Image.open(BytesIO(payload), formats=("JPEG",)) as image:
                if image.mode != "RGB" or (image.height, image.width, 3) != tuple(shape):
                    raise ProtocolError(f"JPEG camera dimensions or mode differ from expected {shape} RGB")
        except (OSError, Image.DecompressionBombError) as exc:
            raise ProtocolError("Invalid observation JPEG") from exc

    def _frames(self, payloads):
        """Device frames [H, W, 3] uint8 of the payloads; None where the official decoder is to decode."""
        if self._exact:
            out, n = [], self._jpeg.n
            for i in range(0, len(payloads), n):
                out += self._jpeg.decode([bytes(p) for p in payloads[i:i + n]])
            return out
        from torchvision.io import ImageReadMode, decode_jpeg
        try:
            with torch.cuda.stream(self._stream):
                data = [torch.frombuffer(bytearray(p), dtype=torch.uint8) for p in payloads]
                frames = [t.permute(1, 2, 0).contiguous()
                          for t in decode_jpeg(data, device="cuda", mode=ImageReadMode.RGB)]
            self._stream.synchronize()
            return frames
        except RuntimeError:                     # nvJPEG refused one: the official decoder takes these images
            return [None] * len(payloads)

    def _chat_from_message(self, message, camera_shapes=None):
        self._in_chat = True                          # (its observation is no robot turn: decoded and waited for)
        try:
            return super()._chat_from_message(message, camera_shapes)
        finally:
            self._in_chat = False

    _in_chat = False

    def _launch(self, images, shapes) -> bool:
        """The frames of a robot's observation on their way through the decoder, and with the backend. False: not
        for this path (an image the official check has to look at)."""
        if len(images) > self._jpeg.n or not all(map(plain_header, images, shapes)):
            return False
        if len(self._last) == len(images) and all(f.payload == im and f.shape == tuple(sh)
                                                  for f, im, sh in zip(self._last, images, shapes)):
            frames = self._last                       # the frame sent again after a text turn
        else:
            official, device = self._official_decode, self._jpeg.device
            frames = FrameBatch(self._jpeg.begin(images), images, shapes,
                                lambda i: torch.from_numpy(official(images[i], shapes[i])).to(device)).frames
            self._last = frames
        self._backend.frames_ahead(frames)
        for im, sh, f in zip(images, shapes, frames):
            self._decoded[id(im)] = (im, sh, f)
        return True

    def _event_message(self, context, event):
        m = super()._event_message(context, event)
        if self._ahead and m["type"] == "error" and m["message"].startswith("ProtocolError: "):
            # the official decoder's refusal of an image, met on the worker: the client hears what it hears where the
            # image is decoded before the turn
            m.update(code="protocol_error", message=m["message"].removeprefix("ProtocolError: "))
            self._refused = True
        return m

    async def _close_after_flush(self, websocket, outgoing, sender, *, task_done: bool = False) -> None:
        refused, self._refused = self._refused, False
        if not refused:
            return await super()._close_after_flush(websocket, outgoing, sender, task_done=task_done)
        try:
            await self._wait_until_sent(outgoing, sender)
        finally:
            await websocket.close(code=1002, reason="streaming protocol error")

    _refused = False

    def _observation_from_message(self, message, camera_shapes=None):
        if message.get("image_encoding") == "jpeg":
            images = tuple(message.get("images") or ())
            shapes = self.config.camera_shapes if camera_shapes is None else camera_shapes
            fits = len(images) == len(shapes) and sum(h * w * c for h, w, c in shapes) <= self.config.max_message_size
            if fits and not (self._ahead and not self._in_chat and self._launch(images, shapes)):
                ok = []
                for im, sh in zip(images, shapes):
                    try:
                        if not (self._plain and plain_header(im, sh)):
                            self._header(im, sh)
                        ok.append((im, sh))
                    except BaseException as e:   # raised where the official parser decodes this image
                        self._decoded[id(im)] = (im, sh, e)
                if ok:
                    with self._lock:
                        frames = self._frames([im for im, _ in ok])
                    for (im, sh), t in zip(ok, frames):
                        if t is not None and tuple(t.shape) == tuple(sh):
                            self._decoded[id(im)] = (im, sh, DeviceFrame(t, bytes(im)))
        try:
            return super()._observation_from_message(message, camera_shapes)
        finally:
            self._decoded.clear()


def keep_awake(server, worker: int):
    """While a robot is connected, the cores of this thread (the event loop) and of the model's worker thread do not
    rest between its requests (flashrt_nexus/awake.py). What loading made is taken out of the interpreter's garbage
    collections: a full one goes through all of it, 75 ms and more on a desktop host, in the middle of a request."""
    import gc

    from flashrt_nexus.awake import Awake
    gc.collect()
    gc.freeze()
    awake, live, handle = Awake(), [0], server._handle_admitted_client
    awake.rest()
    for tid in (threading.get_native_id(), worker):
        awake.keep(tid)

    async def handled(websocket):
        live[0] += 1
        awake.up()
        if live[0] == 1 and awake.running() < 2:
            print("ORA_NATIVE_AWAKE this system does not let a process take the idle policy: the cores rest", flush=True)
        try:
            await handle(websocket)
        finally:
            live[0] -= 1
            if not live[0]:
                awake.rest()
    server._handle_admitted_client = handled
    return awake


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--drafter", type=Path, default=None)
    ap.add_argument("--camera", action="append", default=[], help="KEY=HEIGHTxWIDTH, in model order")
    ap.add_argument("--embodiment-id", default=EMBODIMENT)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=23171)
    ap.add_argument("--max-context-tokens", type=int, default=16384)
    ap.add_argument("--max-image-tokens", type=int, default=4096,
                    help="episodes may declare cameras within this; 0 keeps the exact --camera contract")
    ap.add_argument("--max-text-tokens", type=int, default=2048,
                    help="the most tokens of one reasoning turn or chat reply (the official servers' flag)")
    ap.add_argument("--action-temperature", type=float, default=0.05)
    ap.add_argument("--action-top-k", type=int, default=25)
    ap.add_argument("--text-temperature", type=float, default=0.0,
                    help="reasoning / chat text: 0 = greedy, above 0 = top-k samples at this temperature")
    ap.add_argument("--text-top-k", type=int, default=10)
    ap.add_argument("--startup-warmup-turns", type=int, default=3)
    ap.add_argument("--startup-warmup-prompt", default=None)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--no-speculate", action="store_true", help="no speculative turn for the re-sent frame")
    ap.add_argument("--serial-jpeg", action="store_true", help="decode the cameras' JPEGs one after another")
    ap.add_argument("--jpeg", choices=("device", "nvjpeg", "host"), default=None,
                    help="where the cameras' JPEGs are decoded. device (the default where the card's FlashRT library "
                         "has the decoder): on the GPU with libjpeg's pixels, the official decoder's bit for bit; "
                         "nvjpeg: nvJPEG on the GPU (pixels differ from the official decoder's); host: the official "
                         "decoder, the cameras concurrently")
    ap.add_argument("--frames-ahead", action="store_true",
                    help="an observation's frames go through the device's JPEG decoder and the vision tower while its "
                         "message is admitted, instead of before and after (one robot, --jpeg device); same values")
    ap.add_argument("--act-ahead", action="store_true",
                    help="the action program is launched as soon as its route is read, and the turn's bookkeeping "
                         "behind it (FlashRT OraRtx.host_ahead); same values")
    ap.add_argument("--awake", action="store_true",
                    help="while a robot is connected, keep the serving threads' cores from resting between its "
                         "requests: a process of idle priority per thread (a core each); and keep what loading made "
                         "out of the interpreter's garbage collections")
    ap.add_argument("--robots", type=int, default=1, help="concurrent episodes; > 1 (or --fleet): stage scheduler")
    ap.add_argument("--fleet", action="store_true", help="the fleet backend also for one robot")
    ap.add_argument("--no-batch", action="store_true", help="fleet: action turns never share their weight passes")
    ap.add_argument("--batch-observe", choices=("auto", "on", "off"), default="auto",
                    help="fleet: steady observations of robots that wait together run in shared weight passes "
                         "(auto: where the card's program gives each robot the bits of its own turn)")
    ap.add_argument("--budget-ms", type=float, default=100.0, help="an action chunk is due this long after its request")
    ap.add_argument("--phase-hold-ms", type=float, default=60.0,
                    help="a chunk without a deadline may be held this long to place the robot's phase (0: never)")
    ap.add_argument("--latency-trace", type=Path, default=None,
                    help="the official server's per-stage timestamps (JSON lines), as its own launcher writes them")
    a = ap.parse_args()
    if a.latency_trace is not None:
        from ora.inference.streaming.latency import configure_latency_trace
        configure_latency_trace(a.latency_trace)
    cams = a.camera or [f"{k}=450x600" for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")]
    keys, shapes = [], []
    for c in cams:
        k, hw = c.split("=", 1)
        h, w = (int(x) for x in hw.lower().split("x"))
        keys.append(k)
        shapes.append((h, w, 3))
    t0 = time.perf_counter()
    if not 0 < a.max_text_tokens < a.max_context_tokens:
        raise ValueError("--max-text-tokens must be positive and below --max-context-tokens")
    more, share_obs = {}, False
    if a.robots > 1 and not a.no_batch and a.batch_observe != "off":
        from flash_rt.models.ora.layout import OraLayout
        program = program_class(torch.cuda.get_device_capability(0))
        share_obs = shared_observations(a.batch_observe, program)
        if share_obs:
            # room in the prefill buffers for the observations of up to four robots (OraRtx.observe_batch); on a
            # card that does not share them the model is the one a single robot gets
            more["max_turn_rows"] = min(a.robots, 4) * program.turn_rows_for(OraLayout(a.policy), [s[:2] for s in shapes])
    model = ora_model(a.policy, a.drafter, camera_shapes=[s[:2] for s in shapes], max_seq=a.max_context_tokens,
                      action_temperature=a.action_temperature, action_top_k=a.action_top_k,
                      max_text_tokens=a.max_text_tokens, **more)
    if tuple(keys) != model.L.CAMERAS:
        raise ValueError(f"cameras must be {model.L.CAMERAS} in this order")
    model.set_text_sampling(a.text_temperature, a.text_top_k)       # an observation's own options override these
    if a.act_ahead:
        model.host_ahead = True
    robot = get_robot_config(a.embodiment_id)
    norm_stats = NormStatsRegistry.from_json(str(a.policy / "norm_stats.json")).get(a.embodiment_id)
    cfg = json.loads((a.policy / "ora_config.json").read_text())
    # the rows of an action chunk: the tokenizer's emitted horizon, where the official servers read it
    act = json.loads((a.policy / "action_config.json").read_text())
    horizon = int(act.get("emitted_action_horizon", act["action_horizon"]))
    if horizon != model.L.horizon:
        raise ValueError(f"this checkpoint emits {horizon} of its {model.L.horizon} action rows; the program serves "
                         f"checkpoints that emit all of them")
    fleet = a.fleet or a.robots > 1
    # the checkpoint's own adapter for chats with media and authored plans, built when the first one comes
    host = LazyHost(a.policy, keys, a.embodiment_id)
    backend = (OraFleetBackend(model, robots=a.robots, budget_ms=a.budget_ms, phase_hold_ms=a.phase_hold_ms,
                               speculate=not a.no_speculate, batch=not a.no_batch, batch_observe=share_obs,
                               host=host) if fleet
               else OraFlashRtBackend(model, speculate=not a.no_speculate, host=host))
    # the program's text sampler takes the top 1..k tokens up to this k: the hello message says so, and a request
    # outside it is refused where it arrives
    backend.text_top_k_max = int(hy.lib().frt_hy_text_sample_max_k())

    def adapter():   # the checkpoint's adapter (media chats, authored plans), loaded while the model warms up
        try:
            host.get()
        except Exception as e:
            backend.host = None      # the hello message then says these turns are not served
            print(f"ORA_NATIVE_ADAPTER unavailable ({type(e).__name__}: {e}): chats with media and authored plans "
                  f"are not served", flush=True)
    loading = threading.Thread(target=adapter, name="ora-adapter", daemon=True)
    loading.start()

    def image_tokens(shape):
        h, w = smart_resize(shape[0], shape[1], model.L.patch * model.L.merge)
        return (h // model.L.patch) * (w // model.L.patch) // model.L.merge ** 2

    async def warm(sh):
        await warm_up_backend(backend, camera_shapes=sh, state_dim=robot.state.dim, action_space_id=a.embodiment_id,
                              norm_stats=norm_stats, turns=a.startup_warmup_turns,
                              prompt=a.startup_warmup_prompt or DEFAULT_WARMUP_PROMPT)

    jpeg = a.jpeg
    if jpeg is None:
        from flash_rt.hardware.blackwell import jpeg_rgb
        jpeg = "device" if jpeg_rgb.available() else "host"
    if a.serial_jpeg:
        make_server = StreamingInferenceServer
    elif jpeg == "host":
        make_server = _ParallelJpegServer
    else:
        make_server = functools.partial(_DeviceJpegServer, exact=jpeg == "device", ahead=a.frames_ahead, robots=a.robots)
    server = make_server(
        backend,
        StreamingServerCfg(
            checkpoint_sha256=_sha256(a.policy / "model.safetensors"),
            config_sha256=_sha256(a.policy / "ora_config.json"),
            camera_keys=tuple(keys), camera_shapes=tuple(shapes), state_dim=robot.state.dim,
            action_space_id=a.embodiment_id, action_horizon=horizon,
            action_dim=robot.action.dim, replan_stride=int(cfg["trained_replan_stride"]),
            action_start_offset_steps=int(cfg["trained_action_start_offset_steps"]),
            max_context_tokens=a.max_context_tokens, host=a.host, port=a.port,
            max_image_tokens=a.max_image_tokens or None),
        image_tokens=image_tokens, warm_cameras=warm)
    if fleet:
        server._session_slot = asyncio.BoundedSemaphore(a.robots)   # the official server admits one episode

    async def serve():
        await warm(tuple(shapes))                       # eager pass: every kernel loaded, then capture the graphs
        if not a.no_graphs:
            loop = asyncio.get_running_loop()
            if fleet:
                await loop.run_in_executor(None, backend.capture)
            else:
                await loop.run_in_executor(backend.ex, model.capture_all)
            await warm(tuple(shapes))
        await asyncio.get_running_loop().run_in_executor(None, loading.join)   # the adapter, loaded meanwhile
        if a.awake:
            keep_awake(server, backend.worker())
        print(f"ORA_NATIVE_READY load+warm {time.perf_counter() - t0:.1f} s, "
              f"allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
        await server.run()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
