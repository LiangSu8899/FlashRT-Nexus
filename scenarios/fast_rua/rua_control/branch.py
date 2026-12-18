"""LIBERO only. Independent cached hypothetical continuations, selected by live feedback."""

import ast
import json
import math
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np

from .tickets import Planner

clock = time.monotonic


def signed(name, *args):
    return (
        isinstance(name, ast.Attribute)
        and isinstance(name.value, ast.Name)
        and name.value.id == "robot"
        and name.attr in args
    )


def validate(code, goal, mode):
    # Only a single non-descending transfer and camera refresh, or refresh alone.
    try:
        seq = []
        for node in ast.parse(code).body:
            if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
                return False
            n = node.value
            if (
                isinstance(n.func, ast.Name)
                and n.func.id == "print"
                and len(n.args) == 1
                and not n.keywords
            ):
                n = n.args[0]
            if not isinstance(n, ast.Call):
                return False
            if signed(n.func, "goto") and not n.keywords and len(n.args) == 1:
                v = ast.literal_eval(n.args[0])
                if (
                    not isinstance(v, (list, tuple))
                    or len(v) != 3
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in v)
                ):
                    return False
                if math.dist(v[:2], goal[:2]) > 0.052 or v[2] < goal[2] - 0.02 or v[2] > 0.36:
                    return False
                seq.append("carry")
            elif (
                signed(n.func, "look")
                and len(n.args) == 1
                and ast.literal_eval(n.args[0]) == "all"
                and all(k.arg == "tile" and ast.literal_eval(k.value) is True for k in n.keywords)
            ):
                seq.append("view")
            else:
                return False
        return seq == (["carry", "view"] if mode == "carry" else ["view"])
    except (ValueError, SyntaxError, TypeError, OverflowError, RecursionError):
        return False


class BranchSession:
    def __init__(self, agent):
        self.agent = agent
        self.path = Path(os.environ["RT_LOG"]) / "predict.jsonl"
        self.lane = Planner()
        self.used = False
        self.pending = False
        self.site = None
        self.current = ""
        self.invalid = False
        self.client = httpx.Client(base_url=os.environ["RUA_API"], trust_env=False, timeout=1.65)
        self.words = agent.session.facts.get("instruction", "").lower().strip(" .")

    def note(self, kind, **kw):
        with self.path.open("a") as f:
            print(json.dumps(dict(kind=kind, t=clock(), **kw)), file=f)

    def remember(self, host, obj):
        if self.used or not getattr(obj, "found", False) or obj.center_xyz is None:
            return
        label = obj.label.lower().strip()
        if not label or not re.search(
            r"\b(?:in|on|into|onto|inside)\s+(?:the |a )?" + re.escape(label) + r"$", self.words
        ):
            return
        if not host._views or not obj.top or obj.warning:
            return
        view = host._views[1].get("agentview")
        if view is None:
            return
        try:
            px = np.array(view.camera.pixel(obj.center_xyz), float)[:2]
            x, y = map(round, px)
            if not (24 < x < view.image.shape[1] - 24 and 24 < y < view.image.shape[0] - 24):
                return
            patch = view.image[y - 24 : y + 24, x - 24 : x + 24].copy()
        except Exception:
            return
        self.site = (obj.id, label, tuple(obj.center_xyz), float(obj.top), x, y, patch)
        self.note("landmark", id=obj.id, label=label, center=obj.center_xyz, top=obj.top, xy=[x, y])

    def close(self):
        self.finished = True
        if self.pending or getattr(self, "drain", False):
            self.lane.consume(self.turn)
        self.note("drain", stats=self.lane.ctrl.stats())
        self.lane.close()
        self.client.close()
