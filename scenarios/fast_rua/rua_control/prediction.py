"""LIBERO simulation. Identity-aware speculative tools with a single nonblocking Nexus lane."""

import ast
import ctypes
import json
import math

import numpy as np
from rua_harness.kernel.host import CallFailed
from rua_harness.runtime.llm import Reply, read_usage

from . import identity as sense
from .admission import budget
from .branch import BranchSession, clock, signed, validate


def tokens(code):
    return ast.dump(ast.parse(code))


def calls_in(code):
    return sorted(
        (
            n
            for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.Call) and signed(n.func, "gripper", "goto", "arc", "home", "wait")
        ),
        key=lambda n: (n.lineno, n.col_offset),
    )


def template(x, y, z, lift):
    return f"""m = robot.goto(({x},{y},{z}))
print(m)
if m.ok:
    g = robot.gripper('close')
    print(g)
    if g.holding:
        print(robot.goto(({x},{y},{lift})))
robot.look('all',tile=True)"""


def admissible(code, p, top):
    try:
        q = calls_in(code)
        if len(q) != 3:
            return False
        x, y, z = ast.literal_eval(q[0].args[0])
        u, v, h = ast.literal_eval(q[2].args[0])
        if not all(type(b) in (int, float) and math.isfinite(b) for b in (x, y, z, u, v, h)):
            return False
        if tokens(code) != tokens(template(x, y, z, h)):
            return False
        return (
            math.dist([x, y], p[:2]) <= 0.025
            and 0.43 * top <= z <= 0.85 * top
            and 0.028 <= z <= 0.115
            and 0.23 <= h <= 0.335
            and h - z >= 0.12
        )
    except Exception:
        return False


class Prediction(BranchSession):
    def __init__(self, agent):
        super().__init__(agent)
        self.name = sense.subject(self.words)
        self.handled = False
        self.arm_future = None
        self.track = None
        self.named = None
        self.stationary = None
        self.initial = None
        self.veto = False
        self.contact = None
        self.hover_tried = False
        self.want_grip = False
        self.requested = False
        self.future_miss = False
        self.phase = None
        self.last_step = -1
        self.source_frame = None
        self.gpu = None
        self.sent_once = False
        if self.name:
            self.initial = agent.session.host.views().get("agentview")
            self.note("source", label=self.name)
            try:
                v = ctypes.CDLL("libnvidia-ml.so.1")
                handle = ctypes.c_void_p()
                if not v.nvmlInit_v2() and not v.nvmlDeviceGetHandleByIndex_v2(
                    0, ctypes.byref(handle)
                ):
                    self.gpu = (v, handle)
            except Exception:
                pass

    def fresh(self, h):
        h._views = None
        return h.views()["agentview"]

    def inspect(self):
        if not self.initial or self.agent.session.step or self.handled:
            return ""
        h = self.agent.session.host
        try:
            new = self.fresh(h)
            track = sense.changed(self.initial, new)
            if not track:
                return ""
            self.handled = True
            sense.identify(track, new, h, self.name)
            self.track = track
            self.note("track", **{k: v for k, v in track.items() if k not in ("area", "depth")})
            xy = track["xy"]
            named = (
                "Name mask agrees."
                if track["named"]
                else "Identity uncertain. Verify the item in the live view."
            )
            return f" RGB-D motion track in current agentview: pixel {track['pixel']}, estimated XY {xy}, top z={track['top']:.3f} m, apparent XY spans {track['extent']}. {named} Check that it is the requested {self.name} before grasping. Do not use a stale detection."
        except Exception as e:
            self.note("sensor_error", error=str(e)[:180])
            return ""

    def remember(self, h, obj):
        super().remember(h, obj)
        if not self.name or not obj.found or obj.center_xyz is None or not obj.top or obj.warning:
            return
        if sense.clean(obj.label) != sense.clean(self.name):
            return
        if not obj.size or obj.size[0] > 0.18:
            return
        self.named = dict(
            id=int(obj.id),
            xy=sense.rounded(obj.center_xyz[:2]),
            top=float(obj.top),
            size=sense.rounded(obj.size),
            round=bool(obj.round),
        )
        self.note("named", **self.named)
        self.stationary = None
        if not self.track and h._views:
            v = h._views[1].get("agentview")
            if v is None:
                return
            pixel = v.camera.pixel(obj.center_xyz)
            if pixel is None:
                return
            x, y = map(round, pixel)
            region = np.zeros(v.depth.shape, bool)
            region[max(y - 42, 0) : y + 43, max(x - 42, 0) : x + 43] = 1
            q, ys, xs = sense.points(v, region & v.valid() & ~v.robot)
            near = (
                (q[:, 2] > 0.018)
                & (q[:, 2] < obj.top + 0.012)
                & (np.linalg.norm(q[:, :2] - obj.center_xyz[:2], axis=1) < 0.035)
            )
            ys, xs = ys[near], xs[near]
            if len(ys) > 55:
                self.stationary = dict(
                    xy=self.named["xy"],
                    top=self.named["top"],
                    extent=self.named["size"][:2],
                    area=(ys, xs),
                    depth=v.depth[ys, xs].copy(),
                    named=True,
                    sim=1.0,
                )

    def identity(self, p):
        m = self.named
        t = self.track
        near = m and math.dist(m["xy"], p[:2]) < 0.053
        if t:
            gap = math.dist(t["xy"], p[:2])
            if gap > 0.068:
                return "conflict"
            if gap < 0.052 and (t["named"] or near):
                return "matched"
            if gap < 0.047 and t["sim"] >= 0.36:
                return "motion_only"
            return "uncertain"
        return "matched" if near else "uncertain"

    def audit_hand(self, h, p):
        state = self.identity(p)
        self.note("identity", choice=state, pose=sense.rounded(p), step=h.session.step)
        if state == "conflict" and not self.veto and not h.holding and self.track["sim"] > 0.18:
            self.veto = True
            self.invalid = True
            self.note("blocked", pose=sense.rounded(p), xy=self.track["xy"])
            raise CallFailed(
                "RobotError",
                f"Object identity conflict before closure. Still open. The recently moving object was at XY {self.track['xy']}, top {self.track['top']}. Compare the two objects using updated views. Confirm the requested item and replan.",
            )
        return state

    def candidate(self, base, tools, key, info, phase, p, top, goal):
        info = (
            "Use only current measured state for positions. Use the specified goal and the latest measured coordinates. "
            + info
        )
        if phase == "grasp":
            info += (
                f" Hypothesis: the open hand is at {p} aligned vertically above {self.name}. Measured top {top:.3f}. Pick a safe contact z between {max(0.028, 0.43 * top):.3f} and {min(0.115, 0.85 * top):.3f} and a secure lift height h between 0.25 and 0.31 m. Return exactly the following Python cell, replacing Z and H with numeric literals. Do not change XY. No prose.\n"
                + template(p[0], p[1], "Z", "H")
            )
        else:
            info += f" Hypothesis: grasp confirmed, lift complete and secure. Choose a safe XYZ hover waypoint over that destination for transfer, at least {goal[2]:.3f} m high but no higher than 0.36. No descent or release yet. Output one Python cell, substituting your own numeric coordinates for x,y,z. No other actions or prose:\nprint(robot.goto((x,y,z)))\nrobot.look('all',tile=True)"
        body = dict(
            model="rua",
            messages=base + [dict(role="user", content=info)],
            tools=tools,
            cache_salt=key,
            temperature=0,
            tool_choice="auto",
            max_tokens=136,
            stream=False,
        )
        start = clock()
        self.sent_once = True
        self.note("submit", phase=phase, t0=start)
        r = self.client.post("/v1/chat/completions", json=body)
        r.raise_for_status()
        d = r.json()
        choice = d["choices"][0]
        msg = choice["message"]
        calls = msg.get("tool_calls") or []
        code = ""
        if len(calls) == 1 and calls[0]["function"]["name"] == "python":
            code = json.loads(calls[0]["function"]["arguments"])["code"]
        usage = read_usage(d["usage"])
        good = choice["finish_reason"] != "length" and (
            admissible(code, p, top) if phase == "grasp" else validate(code, goal, "carry")
        )
        elapsed = clock() - start
        self.note(
            "decoded",
            mode=phase,
            start=start,
            seconds=elapsed,
            usage=usage,
            ok=bool(good),
            code=code,
            obs=info,
        )
        if not good:
            return
        return Reply(
            text=msg.get("content") or "",
            calls=calls,
            usage=usage,
            finish_reason=choice["finish_reason"],
            raw_message=msg,
            seconds=elapsed,
        )

    def job(self, base, tools, key, phase, p, top, source, future):
        try:
            if future is not None:
                reply = future.result(timeout=5)
                if len(reply.calls) != 1:
                    return dict(valid=False)
                source = json.loads(reply.calls[0]["function"]["arguments"])["code"]
            calls = calls_in(source)
            goal = None
            expected = None
            if phase == "grasp":
                if len(calls) != 1 or calls[0].func.attr != "goto":
                    return dict(valid=False)
                if "dry_run" in source:
                    return dict(valid=False)
            else:
                j = next((n for n, x in enumerate(calls) if x.func.attr == "gripper"), -1)
                if j < 0 or j + 2 != len(calls) or calls[j + 1].func.attr != "goto":
                    return dict(valid=False)
                m = calls[j + 1]
                if len(m.args) == 1:
                    try:
                        expected = np.asarray(ast.literal_eval(m.args[0]), float)
                    except (ValueError, TypeError):
                        return dict(valid=False)
                elif len(m.keywords) == 1 and m.keywords[0].arg == "by":
                    try:
                        expected = np.asarray(p) + np.asarray(
                            ast.literal_eval(m.keywords[0].value), float
                        )
                    except (ValueError, TypeError):
                        return dict(valid=False)
                if expected is None or expected.shape != (3,) or not np.isfinite(expected).all():
                    return dict(valid=False)
                if expected[2] - p[2] < 0.09 or math.dist(expected[:2], p[:2]) > 0.05:
                    return dict(valid=False)
                z = max(0.26, self.site[3] + 0.135, float(expected[2]))
                if z > 0.36:
                    return dict(valid=False)
                goal = sense.rounded((*self.site[2][:2], z))
            if self.finished or self.invalid or not budget(self):
                return dict(valid=False)
            info = f"Target {self.name} at measured XY {p[:2]}. The open hand has already moved over it. No further measurements. "
            if expected is not None:
                info = f"Transfer destination {self.site[1]}: center {self.site[2]}, top {self.site[3]}. Grasp position {p}. Planned lift to {sense.rounded(expected)}."
            ans = self.candidate(base, tools, key, info, phase, p, top, goal)
            return dict(valid=bool(ans), reply=ans, lift=expected)
        except Exception as e:
            self.note("error", mode=phase, error=repr(e)[:190])
            return dict(valid=False)

    def launch(self, phase, p, top, during):
        a = self.agent
        self.phase = phase
        self.point = p
        self.invalid = False
        self.confirmed = None
        self.lift = False
        self.last_lift = None
        self.finished = False
        self.clean = False
        self.arrived = not during
        self.started = clock()
        self.turn = a.turns + int(not self.current)
        self.pending = True
        self.note("begin", mode=phase, turn=self.turn, step=a.session.step, point=p, during=during)
        if phase == "carry":
            self.used = True
        else:
            self.hover_tried = True
        # Only the immutable system and instruction prefix is needed by the branch.
        # Copy text parts here so the background lane never reads mutable frames.
        snapshot = []
        for msg in a.conv.wire()[:2]:
            entry = msg.copy()
            if isinstance(entry.get("content"), list):
                entry["content"] = [
                    dict(part) for part in entry["content"] if part.get("type") == "text"
                ]
            snapshot.append(entry)
        self.lane.start(
            self.turn,
            self.job,
            snapshot,
            a.tools,
            a.pipe.key,
            phase,
            p,
            top,
            self.current,
            self.arm_future if not self.current else None,
        )

    def before(self, h, op, args):
        if not self.name or op not in ("goto", "gripper", "home", "arc", "wait"):
            return
        close = op == "gripper" and args["opening"] <= 0.05
        if close:
            p = sense.rounded(h._tcp()[:3, 3])
            self.note("closure", pose=p)
            self.contact = p
            status = self.audit_hand(h, p)
        if self.pending:
            if self.phase == "carry" and close and self.confirmed is None:
                if math.dist(p, self.point) > 0.02 or status != "matched":
                    self.invalid = True
            elif (
                self.phase == "carry"
                and op == "goto"
                and self.confirmed
                and not self.lift
                and not args.get("dry_run")
                and args.get("grip") is None
            ):
                self.lift = True
            else:
                self.invalid = True
            return
        if (
            self.agent.turns >= self.agent.s.max_turns - 1
            or h.holding
            or self.used
            or getattr(self, "drain", False)
        ):
            return
        if not self.current and not self.arm_future:
            return
        if close:
            if status == "matched" and self.site and math.dist(self.site[2][:2], p[:2]) > 0.12:
                self.launch("carry", p, 0.0, False)
            return
        if op != "goto" or args.get("dry_run") or not self.site:
            return
        pose = np.asarray(args["pose"])
        p = sense.rounded(pose[:3, 3])
        if self.identity(p) != "matched" or math.dist(self.site[2][:2], p[:2]) < 0.12:
            return
        if args["grip"] is not None and args["grip"] < 0.7:
            return
        ref = self.track or self.stationary
        top = self.track["top"] if self.track else self.named["top"]
        if p[2] <= min(top + 0.015, 0.135) and h._tcp()[2, 3] - p[2] > 0.05:
            self.launch("carry", p, top, True)
        elif (
            not self.hover_tried
            and ref
            and (ref["named"] or self.named)
            and ref["sim"] >= 0.2
            and 0.063 <= top <= 0.179
            and 0.065 < p[2] - top < 0.225
            and abs(pose[2, 0]) > 0.95
            and math.dist(p[:2], ref["xy"]) < 0.024
            and min(ref["extent"]) < 0.068
        ):
            self.launch("grasp", p, top, True)

    def after(self, h, name, res):
        if name == "measure":
            self.remember(h, res)
        if not self.pending:
            return
        if name == "gripper":
            self.confirmed = bool(h.holding)
            self.note("gripped", holding=self.confirmed)
        elif name == "goto":
            pos = h._tcp()[:3, 3]
            ok = bool(res.ok and not res.blocked and not h.dropped and not res.dry_run)
            if not self.arrived:
                self.arrived = True
                self.invalid |= not ok or math.dist(pos, self.point) > 0.012
                self.note("arrived", valid=not self.invalid, position=pos.tolist())
            elif self.phase == "carry" and self.lift:
                self.clean = bool(ok and h.holding)
                self.last_lift = pos.copy()
                self.note("lifted", valid=self.clean, position=pos.tolist())

    def deny(self, reason):
        self.note("discard", mode=self.phase, reason=reason)

    def accept(self, watch):
        if not self.pending:
            return
        self.finished = True
        self.pending = False
        if not self.lane.w.ready:
            self.drain = True
            return self.deny("late")
        job, ok = self.lane.consume(self.turn)
        a = self.agent
        h = a.session.host
        if (
            not ok
            or self.invalid
            or watch.pending is not None
            or a.turns != self.turn
            or a.session.over
            or not self.arrived
        ):
            return self.deny("state")
        if self.identity(self.point) != "matched":
            return self.deny("identity")
        if self.phase == "grasp":
            if h.holding or math.dist(h._tcp()[:3, 3], self.point) > 0.012:
                return self.deny("hover")
            frame = self.fresh(h)
            ref = self.track or self.stationary
            if ref is None:
                return self.deny("no geometry")
            ratio = sense.residual(ref, frame)
            self.note("check", mode="grasp", stationary=ratio)
            if ratio is None or ratio < 0.58:
                return self.deny("changed")
        else:
            if not (
                self.confirmed
                and self.clean
                and h.holding
                and not h.dropped
                and self.last_lift is not None
                and math.dist(self.last_lift, job["lift"]) < 0.013
            ):
                return self.deny("lift")
            ident, label, center, top, x, y, patch = self.site
            target = next((o for o in h.scene.things() if o.id == ident), None)
            if (
                not target
                or not target.found
                or target.center_xyz is None
                or math.dist(target.center_xyz, center) > 0.007
            ):
                return self.deny("destination")
            frame = self.fresh(h)
            mismatch = float(
                np.mean(
                    np.max(
                        abs(frame.image[y - 24 : y + 24, x - 24 : x + 24].astype(float) - patch),
                        axis=2,
                    )
                    > 42
                )
            )
            ref = self.track or self.stationary
            ratio = sense.residual(ref, frame) if ref else None
            self.note("check", mode="carry", mismatch=mismatch, stationary=ratio)
            if mismatch > 0.14 or (ratio is not None and ratio > 0.60):
                return self.deny("object still visible or goal changed")
        self.note("selected", mode=self.phase, turn=a.turns + 1, step=a.session.step)
        return job["reply"]

    def close(self):
        super().close()
        if self.gpu:
            self.gpu[0].nvmlShutdown()
