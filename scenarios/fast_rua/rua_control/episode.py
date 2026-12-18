"""One isolated Fast-RUA episode. Only the bundled LIBERO simulator is supported."""

import hashlib
import json
import os
import runpy
import time
from pathlib import Path

import httpx
from rua_harness.benches import session as sess
from rua_harness.benches.armhost import ArmHost
from rua_harness.benches.libero.session import LiberoSession
from rua_harness.runtime.episode import Episode

from . import controller

out = Path(os.environ["RT_LOG"])
key = "rua-" + hashlib.sha256(str(out).encode()).hexdigest()
orig = sess.server_env


def env(*args, **kwargs):
    e = orig(*args, **kwargs)
    e["PYTHONPATH"] = os.environ["PYTHONPATH"]
    if os.getenv("DISTURB"):
        e["DISTURB"] = os.environ["DISTURB"]
        e["SHIFT_TICK"] = os.environ.get("SHIFT_TICK", "8")
    return e


sess.server_env = env
LiberoSession.server_module = "rua_harness.benches.rua_realtime"
views = ArmHost.views


def fresh(self, *a, **kw):
    t = time.monotonic()
    if t - getattr(self, "_stamp", 0) > 0.16:
        self._views = None
        self._stamp = t
    return views(self, *a, **kw)


ArmHost.views = fresh
base = Episode._loop
guidance = """Real-time control: use concise Python directly, without a prose preamble. Plan one useful phase per call. Batch independent measurements. When the geometry is clear, use variables from them immediately and chain compatible movements in one cell. Check each move's .ok and the grasp's .holding before dependent motion. Stop at uncertainty, obstruction or a missed grasp and show a fresh targeted view. Avoid repeated state prints or images that cannot change the next decision. Reuse measured static targets. No blind retries."""
from concurrent.futures import ThreadPoolExecutor

from rua_harness.runtime import card

oldsetup = Episode._setup


def setup(self):
    # Compute the static, task-independent prefix inside the timed reset. No future observations.
    system = (
        card.system_prompt(self.session.prompt_folder(), variant=self.session.prompt_variant())
        + "\n\n"
        + guidance
    )
    tools = self.session.tools()

    def run():
        t = time.monotonic()
        obj = dict(
            model="rua",
            messages=[dict(role="system", content=system), dict(role="user", content=".")],
            tools=tools,
            tool_choice="auto",
            cache_salt=key,
            max_tokens=1,
            temperature=0,
            stream=False,
        )
        r = httpx.post(
            os.environ["RUA_API"] + "/v1/chat/completions", json=obj, timeout=12, trust_env=False
        )
        r.raise_for_status()
        return dict(kind="prefix", begin=t, done=time.monotonic(), usage=r.json()["usage"])

    with ThreadPoolExecutor(1) as bg:
        job = bg.submit(run)
        oldsetup(self)
        ts = time.monotonic()
        log = job.result()
        assert self.conv.messages[0]["content"] + "\n\n" + guidance == system
        log["wait"] = time.monotonic() - ts
        self.rec.event(log)


Episode._setup = setup


def loop(self):
    self.conv.messages[0]["content"] += "\n\n" + guidance
    (out / "policy.txt").write_text(guidance)
    self.rec.event(dict(kind="policy", guidance=guidance))
    self.session.call("rt_start")
    from .wire import Pipe

    pipe = Pipe(self, key)
    prev = self.gateway.body
    self.gateway.body = lambda *a, **kw: dict(prev(*a, **kw), cache_salt=key)
    ask = self.gateway.ask

    def timed(*a, **kw):
        start = time.monotonic()
        label = "requests"
        try:
            return ask(*a, **kw)
        except Exception:
            label = "invalidated"
            raise
        finally:
            with (out / (label + ".jsonl")).open("a") as f:
                print(json.dumps([start, time.monotonic()]), file=f)

    self.gateway.ask = timed
    try:
        controller.loop(self, base)
    finally:
        pipe.close()
        (out / "loopend").write_text(str(time.monotonic()))


Episode._loop = loop
runpy.run_module("rua_harness.benches.run", run_name="__main__")
