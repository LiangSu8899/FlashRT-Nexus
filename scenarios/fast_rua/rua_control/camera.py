"""Observe a read-only JPEG mailbox. Pin one frame for each decision."""

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

tok = Tokenizer.from_file(str(Path(os.environ["RUA_MODEL"]) / "tokenizer.json"))


@dataclass(frozen=True)
class Frame:
    seq: int
    pixels: np.ndarray
    captured: float


class Feed:
    def __init__(self):
        self.latest = None
        self.stop = threading.Event()
        self.started = threading.Event()
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()
        if not self.started.wait(4):
            self.shutdown()
            raise RuntimeError("Missing live LIBERO frames")

    @property
    def last_seq(self):
        return self.latest.seq if self.latest else 0

    def read(self):
        path = Path(os.environ["RT_LOG"]) / "live.jpg"
        stamp = None
        while not self.stop.wait(0.008):
            try:
                with path.open("rb") as f:
                    current = os.fstat(f.fileno()).st_mtime_ns
                    if stamp == current:
                        continue
                    when = time.monotonic()
                    pixels = np.asarray(Image.open(f).convert("RGB"), dtype=np.int16)
            except FileNotFoundError:
                continue
            self.latest = Frame(self.last_seq + 1, pixels, when)
            stamp = current
            self.started.set()

    def stable(self, anchor):
        frame = self.latest
        if time.monotonic() - frame.captured > 0.55 or frame.pixels.shape != anchor.pixels.shape:
            return False
        if frame is anchor:
            return True
        height, width = frame.pixels.shape[:2]
        radius = max(4, min(height, width) // 24)
        for y in range(48, height, 80):
            for x in range(48, width, 80):
                patch = np.s_[
                    max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1
                ]
                if np.abs(frame.pixels[patch] - anchor.pixels[patch]).mean() >= 0.08 * 255:
                    return False
        return True

    def shutdown(self):
        self.stop.set()
        self.thread.join()
