"""Real-time LIBERO adapter. Both clients speak the same wire protocol."""

import json
import os
import select
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from rua_harness.benches import armserver as arm
from rua_harness.benches.libero import protocol as P
from rua_harness.benches.libero.server import Server
from rua_harness.benches.libero.sim import LiberoSim

assert abs(P.STEP_S - 0.05) < 1e-6
clock = time.monotonic
folder = Path(os.environ["RT_LOG"])
ticks = open(folder / "ticks.jsonl", "w", buffering=1)

from rua_harness.benches.libero.control import Robot

physical_step = Robot.step
goto = Server.op_goto


def check(robot, *a, **kw):
    alive = physical_step(robot, *a, **kw)
    if alive and getattr(robot, "watch_grasp", False):
        gap = float(robot.sim.finger_width())
        robot.empty_frames = robot.empty_frames + 1 if gap < 0.0035 else 0
        if robot.empty_frames >= 2:
            robot.watch_grasp = False
            robot.lost = True
            return False
    return alive


def motion(server, watch_grasp=False, **kwargs):
    robot = server.robot
    robot.watch_grasp = bool(
        watch_grasp and kwargs.get("grip") is None and not kwargs.get("dry_run")
    )
    robot.empty_frames = 0
    robot.lost = False
    try:
        reply = goto(server, **kwargs)
        if robot.lost:
            with (Path(os.environ["RT_LOG"]) / "interrupt.jsonl").open("a") as f:
                print(
                    json.dumps(dict(t=time.monotonic(), step=server.sim.steps, reason="grasp")),
                    file=f,
                )
            reply["rtc_abort"] = True
        return reply
    finally:
        robot.watch_grasp = False


Robot.step = check
Server.op_goto = motion

orig_recv = arm.wire.recv
orig_step = LiberoSim.step
s = Server()
begin = None
n = 0


def pace():
    left = begin + (n + 1) * 0.05 - clock()
    if left > 0:
        time.sleep(left)


def relocate(sim):
    # Test fixture only. Nothing from this function goes into the policy or detector.
    import mujoco

    m, d = sim.model, sim.data
    objects = {}
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == 0:
            nm = m.body(int(m.jnt_bodyid[j])).name
            objects[nm] = int(m.jnt_qposadr[j])
    pat = "alphabet_soup cream_cheese salad_dressing bbq_sauce ketchup tomato_sauce butter milk chocolate_pudding orange_juice".split()[
        int(os.environ["DISTURB"].split("_t")[-1])
    ]
    name = next((k for k in objects if pat in k.lower()), None)
    if not name:
        raise RuntimeError(str(objects))
    i = objects[name]
    old = d.qpos[i : i + 2].copy()
    others = [d.qpos[j : j + 2] for j in objects.values() if j != i]
    dirs = [np.array([np.cos(t), np.sin(t)]) for t in np.arange(8) * np.pi / 4]

    def gap(x):
        return min([np.linalg.norm(x - y) for y in others] + [0.33 - abs(x[0]), 0.33 - abs(x[1])])

    dest = max((old + u * (0.055 if n == 13 else 0.075) for u in dirs), key=gap)
    d.qpos[i : i + 2] = dest
    mujoco.mj_forward(m, d)
    (folder / "disturb.json").write_text(
        json.dumps(
            dict(
                time=clock(),
                step=n,
                name=name,
                old=old.tolist(),
                new=dest.tolist(),
                clearance=gap(dest),
            )
        )
    )


def record(sim, kind):
    global n
    n += 1
    if os.environ.get("DISTURB") and n == int(os.environ["SHIFT_TICK"]):
        relocate(sim)
    stamp = clock()
    tcp = sim.tcp()[:3, 3]
    row = [
        n,
        round(stamp, 6),
        kind,
        sim.steps,
        round(float(sim.data.time), 6),
        int(sim.success),
        *[round(float(v), 6) for v in tcp],
        round(float(sim.finger_width()), 5),
    ]
    ticks.write(json.dumps(row) + "\n")
    if (
        n % 4 == 0
        or n == 1
        or (os.environ.get("DISTURB") and n == int(os.environ["SHIFT_TICK"]))
        or sim.over
    ):
        a = sim.picture("agentview")[::-1]
        tmp = folder / "next.jpg"
        Image.fromarray(a).save(tmp, quality=86)
        tmp.replace(folder / "live.jpg")
        if n in (1, int(os.environ.get("SHIFT_TICK", "8"))):
            (folder / ("camera%d.jpg" % n)).write_bytes((folder / "live.jpg").read_bytes())


def step(sim, action):
    if sim.over:
        return False
    pace()
    ok = orig_step(sim, action)
    record(sim, 1)
    return ok


LiberoSim.step = step


def idle():
    r = s.robot
    arm6 = r.arm_command(r.hold, r.hold, r.hold)
    sim = s.sim
    sim.env.step(np.asarray(r.action(arm6, r._grip_sign()), dtype=np.float64))
    if sim.env.check_success():
        sim.success = True
    record(sim, 0)


def recv(sock):
    global begin
    while begin is not None and s.sim and not s.sim.over:
        left = begin + (n + 1) * 0.05 - clock()
        if left > 0 and select.select([sock], [], [], left)[0]:
            break
        idle()
    request = orig_recv(sock)
    if request.get("op") == "rt_start":
        s.sim.rs.horizon = 10000
        s.sim.rs.ignore_done = True
        start = clock()
        (folder / "start.json").write_text(json.dumps([start, float(s.sim.data.time)]))
        begin = start
        request = {"op": "state", "args": {}}
    return request


arm.wire.recv = recv
arm.main(sys.argv[1:], s)
