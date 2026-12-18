"""Real-time simulation only. Streaming tool chunks run only in the original restricted worker."""

import ast
import json
import os
import queue
import re
import time
from concurrent.futures import ThreadPoolExecutor

from rua_harness.kernel.host import CellResult
from rua_harness.runtime.llm import _Pieces

from .camera import Feed, tok
from .observer import Watch
from .recovery import Ahead
from .tickets import Planner
from .wire import Revoked

now = time.monotonic
action_names = {
    "goto",
    "gripper",
    "measure",
    "find",
    "look",
    "state",
    "to_world",
    "to_pixel",
    "wait",
    "home",
}


def safe_line(s):
    try:
        nodes = ast.parse(s).body
        if len(nodes) != 1:
            return
        n = nodes[0]
        if isinstance(n, ast.Assign):
            if len(n.targets) != 1 or not isinstance(n.targets[0], (ast.Name, ast.Tuple)):
                return
            if any(
                isinstance(x, ast.Name)
                and (x.id in ("robot", "np", "print") or x.id.startswith("_"))
                for x in ast.walk(n.targets[0])
            ):
                return
        elif not (
            isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Call)
            and (
                isinstance(n.value.func, ast.Name)
                and n.value.func.id == "print"
                or isinstance(n.value.func, ast.Attribute)
                and n.value.func.attr in action_names
            )
        ):
            return
        ops = []
        for x in ast.walk(n):
            if isinstance(
                x,
                (
                    ast.NamedExpr,
                    ast.Lambda,
                    ast.comprehension,
                    ast.Starred,
                    ast.JoinedStr,
                    ast.Await,
                    ast.Yield,
                    ast.YieldFrom,
                ),
            ):
                return
            if (
                isinstance(x, ast.Name)
                and x.id.startswith("_")
                or isinstance(x, ast.Attribute)
                and x.attr.startswith("_")
            ):
                return
            if isinstance(x, ast.Call):
                f = x.func
                if isinstance(f, ast.Name) and f.id in (
                    "print",
                    "round",
                    "len",
                    "float",
                    "int",
                    "abs",
                    "min",
                    "max",
                ):
                    continue
                if not isinstance(f, ast.Attribute) or not isinstance(f.value, ast.Name):
                    return
                if f.value.id == "np" and f.attr in ("array", "asarray", "round"):
                    continue
                if f.value.id != "robot" or f.attr not in action_names:
                    return
                ops.append(f.attr)
        return ops if len(ops) <= 1 else None
    except (SyntaxError, ValueError, RecursionError):
        return


def chunk(q):
    v = q.get(timeout=68)
    return dict(valid=True, part=v)


def getcode(reply):
    if not reply.calls:
        return ""
    f = reply.calls[0]["function"]
    if f["name"] != "python":
        return ""
    return json.loads(f["arguments"])["code"].strip()


import threading

import numpy as np
from flash_rt.runtime.rtc import AsyncChunkRunner, CallablePolicyAdapter, RTCConfig
from rua_harness.benches.armhost import ArmHost
from rua_harness.kernel.host import CallFailed

MOVES = ("goto", "gripper", "home", "wait")


class Forecast:
    """Commit a tool plan only after checking the completed code and the real motion reply."""

    def __init__(self, future, source, epoch):
        self.future, self.source, self.epoch = future, source, epoch
        self.parts = []
        self.report = {}
        self.done = threading.Event()
        self.rtc = AsyncChunkRunner(
            CallablePolicyAdapter(self.plan),
            RTCConfig(target_hz=20, action_horizon=1, start_next_at=0, miss_policy="block"),
        )
        self.rtc.reset("current")
        self.rtc.next_action("future")

    def plan(self, obs):
        if obs != "future":
            return np.array([[self.epoch, -1, 0, 0]])
        code = getcode(self.future.result())
        if not (code == self.source.rstrip() or code.startswith(self.source)):
            return np.array([[self.epoch, 0, 0, 0]])
        tail = code.strip()[len(self.source.rstrip()) :].lstrip("\r\n")
        self.tail = tail
        try:
            tree = ast.parse(tail)
        except SyntaxError:
            return np.array([[self.epoch, 0, 0, 0]])
        self.report["planned"] = now()
        walk = list(ast.walk(tree))
        calls = [
            x
            for x in walk
            if isinstance(x, ast.Call)
            and isinstance(x.func, ast.Attribute)
            and isinstance(x.func.value, ast.Name)
            and x.func.value.id == "robot"
        ]
        self.report["candidates"] = [x.func.attr for x in calls if x.func.attr in MOVES]
        # Split only at complete top-level motion boundaries, leave branches intact.
        lines = tail.splitlines(keepends=True)
        cursor = 0
        for node in tree.body:
            line = "".join(lines[node.lineno - 1 : node.end_lineno])
            ops = safe_line(line)
            if ops is None:
                break
            if ops and ops[0] in MOVES:
                self.parts.append("".join(lines[cursor : node.end_lineno]))
                cursor = node.end_lineno
        if cursor < len(lines):
            self.parts.append("".join(lines[cursor:]))
        assert "".join(self.parts) == tail
        return np.array([[self.epoch, 1, len(self.parts), len(self.report["candidates"])]])

    def collect(self):
        self.done.set()
        try:
            row = self.rtc.next_action(None)
            assert row[0] == self.epoch and row[1] == 1 and row[2] == len(self.parts)
            self.report["swaps"] = self.rtc.stats.swaps
            return self
        finally:
            self.rtc.close()


def guards(agent):
    dispatch = ArmHost.dispatch
    call0 = ArmHost._call

    def watched(host, op, **kwargs):
        if op == "goto":
            kwargs["watch_grasp"] = bool(host.holding and host.hold_gap is None)
        agent.ahead.before(host, op, kwargs)
        reply = call0(host, op, **kwargs)
        if reply.get("rtc_abort"):
            agent.rec.event(dict(kind="interrupt", reason="lost_grasp", turn=agent.turns))
            host.holding = False
            host.dropped = True
            raise CallFailed(
                "RobotError",
                "Grasp lost during transport. Motion interrupted. Look again and replan from the current pose.",
            )
        return reply

    ArmHost._call = watched
    answer = agent._answer_inner
    seen = 0

    def gated(host, name, args, kwargs):
        result = dispatch(host, name, args, kwargs)
        agent.ahead.after(host, name, result)
        if (
            name == "goto"
            and not result.dry_run
            and (host.dropped or (result.blocked and result.err_mm > 32))
        ):
            agent.rec.event(
                dict(
                    kind="cancel",
                    reason="slip" if host.dropped else "blocked",
                    turn=agent.turns,
                    step=agent.session.step,
                    err_mm=result.err_mm,
                )
            )
            raise CallFailed(
                "RobotError",
                str(result)
                + "; motion interrupted. Remaining moves cancelled. Observe the scene and replan from the measured pose.",
            )
        return result

    def check(call):
        nonlocal seen
        if (
            call["function"]["name"] == "finish"
            and not seen
            and agent.turns < agent.s.max_turns
            and not agent.session.over
        ):
            seen += 1
            agent.rec.event(dict(kind="recheck", turn=agent.turns))
            agent.session.dispatch("look", ("agentview",), {})
            return "Verify the goal against this fresh camera view. If misaligned, correct it before finishing. Otherwise finish."
        feedback = answer(call)
        if agent.ahead.pending and "Traceback" in str(feedback):
            agent.ahead.invalid = True
        # On contact failure don't spend another full inference just to request the current view.
        if (
            not agent.session.over
            and isinstance(feedback, str)
            and (
                "Object identity conflict" in feedback
                or "Grasp lost during transport" in feedback
                or "Remaining moves cancelled" in feedback
            )
            and not agent.turn_pictures
        ):
            agent.session.dispatch("look", ("agentview",), {})
            agent.rec.event(dict(kind="contact_refresh", turn=agent.turns))
        return agent.ahead.chain_feedback(feedback)

    ArmHost.dispatch = gated
    agent._answer_inner = check
    return dispatch, call0


def loop(self, original):
    assert self.session.bench == "libero" and self.s.api_base == os.environ["RUA_API"] + "/v1"
    g = self.gateway
    ask, body = g.ask, g.body
    g.body = lambda *a, **kw: dict(body(*a, **kw), return_token_ids=True)

    self.ahead = Ahead(self)
    old = guards(self)
    model = ThreadPoolExecutor(1)
    motion = Planner()
    vision = Planner()
    feed = Feed()
    watch = Watch(feed, self)
    raw = self.kernel.run
    pending = []

    def finish(code):
        self.ahead.current = code
        if not pending:
            return raw(code)
        prefix, results, images, plan, log = pending.pop()
        self.turn_pictures.extend(images)
        assert code.strip().startswith(prefix)
        rest = code.strip()[len(prefix) :].lstrip("\r\n")
        if rest.strip() and not (results[-1].error or results[-1].stopped or results[-1].restarted):
            if plan and plan.tail == rest:
                assert "".join(plan.parts) == rest
                count = 0
                for part in plan.parts:
                    if not part.strip():
                        continue
                    if self.session.over:
                        break
                    results.append(raw(part))
                    count += 1
                    if results[-1].error or results[-1].stopped or results[-1].restarted:
                        break
                self.rec.event(
                    dict(
                        kind="commit",
                        epoch=log["epoch"],
                        applied=count,
                        prepared=len(plan.parts),
                        invalid=bool(results[-1].error),
                    )
                )
            else:
                results.append(raw(rest))
        last = results[-1]
        return CellResult(
            "".join(r.output for r in results),
            last.error,
            last.stopped,
            last.restarted,
            sum(r.elapsed for r in results),
            [call for r in results for call in r.calls],
        )

    self.kernel.run = finish
    epoch = 0

    def attempt(*args, **kw):
        nonlocal epoch
        assert not pending
        epoch += 1
        self.ahead.current = ""
        watch.begin(epoch)
        start = now()
        anchor = feed.latest
        log = dict(
            kind="dual", epoch=epoch, step0=self.session.step, segments=[], overlap_s=0.0, tickets=0
        )
        q = queue.Queue()

        class Parser(_Pieces):
            def __init__(me):
                super().__init__()
                me.ids = []
                me.sent = 0
                me.done = False

            def add(me, data):
                problem = super().add(data)
                if problem or me.done:
                    return problem
                for choice in json.loads(data).get("choices", []):
                    ids = choice.get("token_ids") or []
                    if not ids or choice.get("index", 0) != 0:
                        continue
                    me.ids.extend(ids)
                    raw_text = tok.decode(me.ids, skip_special_tokens=False)
                    if "\n" not in raw_text:
                        continue
                    m = re.search(r"<function=python>\s*<parameter=code>\s*", raw_text)
                    if not m or raw_text.count("<tool_call>") != 1:
                        continue
                    source = raw_text[m.end() :].split("</parameter>")[0]
                    if "</parameter>" in raw_text[m.end() :] and not source.endswith("\n"):
                        source += "\n"
                    last = source.rfind("\n")
                    if last < me.sent:
                        continue
                    cut = me.sent
                    for line in source[me.sent : last + 1].splitlines(True):
                        if not line.endswith("\n"):
                            break
                        cut += len(line)
                        if not line.strip():
                            continue
                        ops = safe_line(line)
                        if ops is None or line[0].isspace() or line.rstrip().endswith("\\"):
                            me.done = True
                            q.put(None)
                            break
                        if ops:
                            q.put((source[:cut], ops[0]))
                            me.sent = cut
                            if ops[0] in ("goto", "gripper", "home", "wait"):
                                me.done = True
                                q.put(None)
                                break
                return problem

        g.pieces = Parser

        def generate():
            try:
                return ask(*args, **kw)
            finally:
                log["reply_s"] = now() - start
                q.put(None)

        # Vision lane owns the current frame's freshness check. No RPC to physics in the producer.
        def check(camera_anchor):
            return dict(valid=feed.stable(camera_anchor), seq=feed.last_seq)

        future = model.submit(generate)
        motion.start(epoch, chunk, q)
        partial = ""
        plan = None
        results = []
        before_images = self.turn_pictures
        self.turn_pictures = []
        while True:
            rec, valid = motion.consume(epoch)
            log["tickets"] += 1
            if not valid:
                raise RuntimeError("expired action ticket")
            if epoch == 1 and not watch.cuts:
                break
            if rec["part"] is None or future.done() or self.session.over:
                break
            source, op = rec["part"]
            if not source.startswith(partial):
                raise RuntimeError("changed source")
            code = source[len(partial) :].strip()
            if not results:
                vision.start(epoch, check, anchor)
                frame, ok = vision.consume(epoch)
                log.update(anchor=anchor.seq, current=frame["seq"])
                if not ok:
                    log["defer_changed"] = True
                    break
            if future.done() or not watch.latch():
                break
            # Next prefix may arrive while the official worker is blocked on perception or a move.
            motion.start(epoch, chunk, q)
            b = now() - start
            step = self.session.step
            if op in MOVES and "dry_run" not in code:
                self.ahead.arm_future = future
                plan = Forecast(future, source, epoch)
            res = raw(code)
            self.ahead.arm_future = None
            e = now() - start
            if plan:
                plan.collect()
                log["forecast"] = dict(
                    plan.report,
                    completed=e + start,
                    before_feedback=plan.report["planned"] < e + start,
                )
            results.append(res)
            partial = source
            log["segments"].append(
                dict(op=op, begin=b, finish=e, step0=step, step1=self.session.step)
            )
            if res.error or res.stopped or res.restarted:
                future.result()
                motion.consume(epoch)
                log["tickets"] += 1
                break
        try:
            reply = future.result()
        except Revoked:
            self.turn_pictures = before_images
            assert not results and not watch.latch()
            raise
        if not watch.latch():
            assert not results
            self.turn_pictures = before_images
            raise Revoked()
        images = self.turn_pictures
        self.turn_pictures = before_images
        if results:
            complete = getcode(reply)
            ast.parse(complete)
            clean = partial.rstrip()
            if not (complete == clean or complete.startswith(partial)):
                raise RuntimeError("invalidated prefix")
            if not self.session.over:
                pending.append((clean, results, images, plan, log))
            if self.session.step != log["step0"]:
                self.rec.frames(f"early{epoch:03d}", self.session.frames())
            log.update(verified=True, step1=self.session.step, op=log["segments"][-1]["op"])
            for v in log["segments"]:
                v["overlap_s"] = max(0, min(v["finish"], log["reply_s"]) - v["begin"])
                if v["step1"] > v["step0"]:
                    log["overlap_s"] += v["overlap_s"]
        self.rec.event(log)
        return reply

    def parallel(messages, tools, **kw):
        nonlocal epoch
        if self.turns + watch.cuts >= self.s.max_turns:
            from rua_harness.runtime.llm import GatewayError

            raise GatewayError("attempt limit", "time")
        # Retire superseded inter-request frames before gating the next grasp.
        # Same-step changes still revoke. Require a new RGB-D check at the actual pose.
        if (
            self.ahead.pending
            and self.ahead.phase == "grasp"
            and watch.pending is not None
            and self.session.step != watch.step
        ):
            self.ahead.note("advance", prev=watch.step, step=self.session.step)
            messages = watch.boundary(messages)
        cached = self.ahead.accept(watch)
        messages = watch.boundary(messages)
        if cached:
            epoch += 1
            self.rec.event(
                dict(
                    kind="dual",
                    epoch=epoch,
                    step0=self.session.step,
                    segments=[],
                    overlap_s=0.0,
                    tickets=0,
                    reply_s=cached.seconds,
                    predicted=True,
                )
            )
            self.rec.event(dict(kind="branch_use", turn=epoch, usage=cached.usage))
            return cached
        while True:
            try:
                return attempt(messages, tools, **kw)
            except Revoked:
                messages = watch.replace()
                self.rec.event(dict(kind="revoked", epoch=epoch, executed=0, turn=self.turns + 1))
                epoch_fix()
                if self.turns + watch.cuts >= self.s.max_turns:
                    from rua_harness.runtime.llm import GatewayError

                    raise GatewayError("attempt limit", "time")

    def epoch_fix():
        nonlocal epoch
        epoch -= 1

    g.ask = parallel
    try:
        original(self)
        assert not pending
    finally:
        model.shutdown()
        watch.close()
        self.ahead.close()
        feed.shutdown()
        self.rec.event(dict(kind="camera", frames=feed.last_seq))
        self.rec.event(dict(kind="nexus", stats=motion.ctrl.stats(), vision=vision.ctrl.stats()))
        ArmHost.dispatch, ArmHost._call = old
        motion.close()
        vision.close()
