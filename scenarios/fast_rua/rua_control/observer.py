"""Nexus live camera lane. No access to simulator geometry, fixture or task labels."""

import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .tickets import Planner

clock = time.monotonic


def change(a, b):
    d = np.abs(a - b)
    mask = np.max(d, axis=2) > 45
    # Reject scattered JPEG / renderer noise. A few dozen connected pixels suffice.
    squares = mask.reshape(32, 8, 32, 8).sum((1, 3))
    y, x = np.nonzero(mask)
    if len(x):
        x0, x1 = int(x.min()), int(x.max() + 1)
        y0, y1 = int(y.min()), int(y.max() + 1)
        span = max(x1 - x0, y1 - y0)
        density = round(len(x) / ((x1 - x0) * (y1 - y0)), 4)
    else:
        x0 = y0 = x1 = y1 = span = density = 0
    return dict(
        valid=True,
        changed=int(mask.sum()),
        peak=int(squares.max()),
        box=[x0, y0, x1, y1],
        span=span,
        density=density,
    )


def thumb(im):
    return np.asarray(im.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.int16)


class Watch:
    def __init__(self, feed, agent):
        self.feed = feed
        self.agent = agent
        self.tag = agent.pipe.key
        self.out = Path(os.environ["RT_LOG"])
        self.stop = threading.Event()
        self.lane = Planner()
        self.lock = threading.Lock()
        self.epoch = 0
        self.open = False
        self.cuts = 0
        self.pending = None
        self.latched = False
        self.merged = 0
        self.last_change = -100.0
        self.seq = 0
        self.last = None
        self.step = 0
        self.cooldown = -1.0
        self.path = Path(os.environ["RUA_RUN"]) / "work" / (self.tag + ".jpeg")
        self.thread = threading.Thread(target=self.observe, daemon=True)
        self.thread.start()

    def log(self, kind, **kw):
        with (self.out / "monitor.jsonl").open("a") as f:
            print(json.dumps(dict(t=clock(), kind=kind, **kw)), file=f)

    def begin(self, n):
        with self.lock:
            self.epoch += 1
            step = self.agent.session.step
            if step != self.step:
                self.cooldown = clock() + 0.23
                self.step = step
            self.ref = self.last
            self.notice = None
            self.streak = 0
            self.open = True
            self.latched = False
            self.log("armed", epoch=self.epoch, turn=n)

    def latch(self):
        with self.lock:
            self.open = False
            self.latched = self.notice is None and self.step == 0
            return self.notice is None

    def boundary(self, messages):
        with self.lock:
            # Read-only tools may straddle an external change. Fold the newest
            # observation directly into their feedback while KV is live.
            self.latched = False
            item, self.pending = self.pending, None
            if item is None:
                return messages
            if self.agent.session.step != self.step:
                self.log("motion_superseded", epoch=self.epoch)
                return messages
            self.notice = item
            self.merged += 1
            self.last_change = item[1]
            wire = self.replace(True)
            self.log("merged", epoch=self.epoch, seen=item[1], step=self.step)
            self.notice = None
            return wire

    def observe(self):
        p = self.out / "live.jpg"
        stamp = None
        self.failure = None
        try:
            while not self.stop.wait(0.004):
                if not p.exists():
                    continue
                with p.open("rb") as f:
                    new = os.fstat(f.fileno()).st_mtime_ns
                    if new == stamp:
                        continue
                    stamp = new
                    t = clock()
                    raw = f.read()
                photo = Image.open(io.BytesIO(raw)).convert("RGB")
                small = thumb(photo)
                with self.lock:
                    self.seq += 1
                    self.last = small
                    if not self.open and not self.latched:
                        continue
                    if self.ref is None:
                        self.ref = small
                        continue
                    ref = self.ref
                    epoch = self.epoch
                self.lane.start(epoch, change, ref, small)
                info, ok = self.lane.consume(epoch)
                assert ok
                with self.lock:
                    if (not self.open and not self.latched) or self.epoch != epoch:
                        continue
                    self.log("vision", epoch=epoch, seen=t, **info)
                    if self.cuts >= 2 or t - self.last_change < 0.85:
                        continue
                    if t < self.cooldown:
                        self.ref = small
                        self.log("settling", epoch=epoch)
                        continue
                    if info["changed"] < 105 or info["peak"] < 25:
                        self.streak = 0
                        continue
                    compact = info["span"] <= 86 and info["density"] >= 0.15
                    if not compact:
                        self.ref = small
                        self.streak = 0
                        self.log("wide", epoch=epoch)
                        continue
                    self.streak += 1
                    if info["peak"] < 48 and self.streak < 2:
                        continue
                    if self.latched:
                        # No action is cancelled here: this is an inter-request merge.
                        if self.agent.session.step == self.step:
                            self.pending = (photo, t, info)
                            self.ref = small
                            (self.out / ("boundary%d.jpg" % epoch)).write_bytes(raw)
                            self.log(
                                "between",
                                epoch=epoch,
                                seen=t,
                                sha=hashlib.sha256(raw).hexdigest(),
                                **info,
                            )
                        continue
                    self.last_change = t
                    self.open = False
                    self.cuts += 1
                    self.notice = (photo, t, info)
                    (self.out / ("change%d.jpg" % epoch)).write_bytes(raw)
                    tmp = self.path.with_suffix(".tmp")
                    tmp.write_bytes(raw)
                    tmp.replace(self.path)
                    self.log(
                        "revoke", epoch=epoch, seen=t, sha=hashlib.sha256(raw).hexdigest(), **info
                    )
        except BaseException as e:
            self.failure = e

    def close(self):
        self.stop.set()
        self.thread.join()
        self.log("shutdown", stats=self.lane.ctrl.stats(), frames=self.seq)
        self.lane.close()
        if self.failure:
            raise self.failure

    def replace(self, merged=False):
        assert self.notice is not None
        photo, t, info = self.notice
        if self.path.exists():
            self.path.unlink()
        c = self.agent.conv
        w, h = photo.size
        x0, y0, x1, y1 = info["box"]
        side = min(w, h, 32 * ((max(224, int(info["span"] * max(w, h) / 256) + 112) + 31) // 32))
        left = max(0, min(w - side, int((x0 + x1) * w / 512) - side // 2))
        top = max(0, min(h - side, int((y0 + y1) * h / 512) - side // 2))
        if self.step == 0 and side * side < w * h * 0.6:
            update = photo.crop((left, top, left + side, top + side))
            label = f"Updated crop of agentview, original {w}x{h}. Add ({left},{top}) to crop pixel coordinates for original pixels. Outside the crop is unchanged."
        else:
            update = photo
            label = "Updated agentview. Use this view for current positions."
        self.log(
            "delta",
            wh=update.size,
            original=photo.size,
            origin=[left, top] if update != photo else [0, 0],
        )
        pic = c.picture(np.asarray(update), label)
        c.user(
            "Scene changed during observation. Re-measure affected objects before moving."
            if merged
            else "Scene changed. No interrupted action ran. Re-measure moved objects using the live tools before moving.",
            [pic],
        )
        hint = self.agent.ahead.inspect()
        if hint:
            c.user(hint, [])
        c.trim()
        self.log("replan", epoch=self.epoch, seen=t)
        return c.wire()
