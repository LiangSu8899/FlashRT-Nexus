"""LIBERO only. Re-localize before descent. No action substitution."""

import math

import numpy as np
from rua_harness.kernel.host import CallFailed

from . import identity
from .prediction import Prediction


class Ahead(Prediction):
    def __init__(self, agent):
        super().__init__(agent)
        self.rejected = []
        self.relock = None
        self.placed_over = False
        self.had_object = False

    def relocalize(self, h, p, phase):
        # Invalidating a speculative branch never executes an alternate motion.
        # Ask the original policy to generate the new trajectory.
        try:
            view = self.fresh(h)
            masks = h.scene.segment(view, text=self.name, min_score=0.03, max_masks=5)
            chosen = identity.locate(self.track, view, masks)
        except Exception as exc:
            self.note("sensor_error", phase="relocalize", error=repr(exc)[:180])
            return
        self.note("relocalize", phase=phase, rejected=p, match=chosen)
        if not chosen:
            return
        self.relock = chosen
        self.invalid = True
        self.veto = True
        self.rejected.append(p[:2])
        self.note("blocked", phase=phase, pose=p, xy=chosen["xy"])
        xy = chosen["xy"]
        hover = round(max(0.235, chosen["top"] + 0.096), 3)
        contact = round(min(chosen["top"] * 0.80, chosen["top"] - 0.026), 3)
        raise CallFailed(
            "RobotError",
            f"Object identity conflict. Cancelled before {phase}. Do not retry XY {p[:2]}. "
            f"Fresh {self.name} mask, depth and motion agree at agentview pixel {chosen['pixel']}, "
            f"world XY {xy}, top {chosen['top']} m. Discard older detections. "
            f"Clear obstacles vertically first if low. Approach ({xy[0]},{xy[1]},{hover}) "
            f"pitch=90 with open gripper. If confirmed, descend there to about z={contact}, "
            f"close only after a successful move and lift only if holding.",
        )

    def before(self, h, op, args):
        if (
            op == "goto"
            and self.track
            and not self.had_object
            and not h.holding
            and not args.get("dry_run")
            and self.site
            and not self.pending
        ):
            pose = np.asarray(args["pose"])
            p = tuple(round(float(x), 4) for x in pose[:3, 3])
            # Inspection waypoints and transverse motions remain untouched.
            if (
                abs(pose[2, 0]) > 0.95
                and len(self.rejected) < 2
                and identity.low_conflict(self.track, p, float(h._tcp()[2, 3]))
            ):
                self.relocalize(h, p, "descent")
        return super().before(h, op, args)

    def audit_hand(self, h, p):
        if (
            not h.holding
            and not self.had_object
            and self.identity(p) == "conflict"
            and identity.supported(self.track)
        ):
            self.note("recheck", pose=p, step=h.session.step)
            self.relocalize(h, p, "closure")
            if any(math.dist(p[:2], xy) < 0.055 for xy in self.rejected):
                self.invalid = True
                self.note("retry_blocked", pose=p, step=h.session.step)
                raise CallFailed(
                    "RobotError",
                    f"Object identity conflict. Same rejected region. No closure. "
                    f"Retreat vertically and refresh the {self.name} mask before approaching "
                    f"the last verified world XY {self.relock['xy']}.",
                )
        result = super().audit_hand(h, p)
        if result == "matched" and self.relock:
            self.note("retargeted", pose=p, step=h.session.step)
        return result

    def identity(self, p):
        result = super().identity(p)
        if result == "motion_only" and self.relock and math.dist(self.relock["xy"], p[:2]) < 0.032:
            return "matched"
        return result

    def candidate(self, base, tools, key, info, phase, p, top, goal):
        # Tall objects frequently stop the open fingertips short of a deep
        # approach. Prefer the upper body within the existing AST safety limits.
        ref = self.track
        if (
            phase == "grasp"
            and ref
            and 0.13 <= top <= 0.16
            and max(ref["extent"]) < 0.065
            and identity.supported(ref)
        ):
            z = min(0.115, math.floor(top * 0.81 * 1000) / 1000)
            info += f" Tall narrow object. Prefer Z={z:.3f} m on its upper body to avoid bottoming out. "
        return super().candidate(base, tools, key, info, phase, p, top, goal)

    def after(self, h, name, res):
        super().after(h, name, res)
        if name not in ("goto", "gripper", "home", "arc", "wait"):
            return
        if h.holding:
            self.had_object = True
        self.placed_over = False
        if (
            name != "goto"
            or not h.holding
            or h.dropped
            or not self.site
            or not res.ok
            or res.blocked
            or res.dry_run
            or self.pending
        ):
            return
        ident, label, center, top, *_ = self.site
        if label != "basket" or not self.name:
            return
        point = h._tcp()[:3, 3]
        if math.dist(center[:2], point[:2]) > 0.027 or point[2] < top + 0.085:
            return
        current = next((o for o in h.scene.things() if o.id == ident), None)
        if (
            current
            and current.found
            and current.center_xyz is not None
            and math.dist(current.center_xyz, center) < 0.007
        ):
            self.placed_over = True

    def chain_feedback(self, feedback):
        # Only a hint to the next main request. The policy must still decide
        # whether to descend and release, using its current images.
        if not self.placed_over:
            return feedback
        self.placed_over = False
        h = self.agent.session.host
        if (
            self.agent.session.over
            or not h.holding
            or h.dropped
            or not isinstance(feedback, str)
            or "Traceback" in feedback
        ):
            return feedback
        _, label, center, top, *_ = self.site
        self.note("handoff", step=h.session.step, center=center, top=top)
        return (
            feedback + f"\nHolding over {label}, last measured center {center}, rim z={top:.3f}. "
            "Check current view. If aligned, combine any needed verification, descent and "
            "release in one cell. Release only after reaching the intended position."
        )
