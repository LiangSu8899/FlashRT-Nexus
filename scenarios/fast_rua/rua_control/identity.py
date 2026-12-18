"""Online cross-checks from calibrated RGB-D, public instruction and on-frame segmentation."""

import math
import re

import cv2
import numpy as np


def subject(text):
    m = re.search(
        r"\b(?:pick up|pick|put|place|take|move|grab)\s+(?:the |a |an )?(.+?)\s+(?:and |in |into |on |onto |inside |to )",
        text.lower(),
    )
    return m.group(1) if m else ""


def clean(s):
    return " ".join(re.findall("[a-z0-9]+", s.lower()))


def points(v, mask):
    y, x = np.nonzero(mask)
    return v.back_project(x, y, v.depth[y, x].astype(float)), y, x


def rounded(seq):
    return tuple(round(float(v), 4) for v in seq)


def changed(old, new):
    if not np.allclose(old.camera.pose, new.camera.pose, atol=1e-4):
        return
    mask = old.valid() & new.valid() & ~old.robot & ~new.robot
    diff = old.depth - new.depth

    def blob(delta, v):
        m = (mask & (delta > 0.017)).astype("uint8")
        if m.sum() < 60 or m.sum() > 0.08 * m.size:
            return
        n, c, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        j = 1 + stats[1:, 4].argmax()
        if stats[j, 4] < 42 or stats[j, 4] < m.sum() * 0.31:
            return
        u, y, x = points(v, c == j)
        return u, y, x

    src, dst = blob(-diff, old), blob(diff, new)
    if src is None or dst is None:
        return
    u, y, x = dst
    # Recover the near surface common to both projections. Ignore table and arm pixels.
    upper = np.percentile(u[:, 2], 96)
    if not 0.027 < upper < 0.26:
        return
    margin = 32
    box = np.zeros_like(mask)
    box[
        max(y.min() - margin, 0) : y.max() + margin + 1,
        max(x.min() - margin, 0) : x.max() + margin + 1,
    ] = 1
    q, yy, xx = points(new, box & new.valid() & ~new.robot)
    middle = np.median(u[:, :2], 0)
    keep = (
        (q[:, 2] > 0.016)
        & (q[:, 2] < upper + 0.012)
        & (np.linalg.norm(q[:, :2] - middle, axis=1) < 0.065)
    )
    if keep.sum() < 60:
        return
    q = q[keep]
    ys = yy[keep]
    xs = xx[keep]
    lo, hi = np.percentile(q[:, :2], [3, 97], axis=0)
    pos = (lo + hi) * 0.5
    top = float(np.percentile(q[:, 2], 98))
    if max(hi - lo) > 0.122 or min(hi - lo) < 0.009:
        return
    if np.linalg.norm(np.median(src[0][:, :2], 0) - pos) > 0.19:
        return

    def hist(v, y, x):
        rgb = v.image[y, x].astype(int) // 64
        h = np.bincount(rgb[:, 0] * 16 + rgb[:, 1] * 4 + rgb[:, 2], minlength=64)
        return h / max(h.sum(), 1)

    similarity = float(np.minimum(hist(old, *src[1:]), hist(new, y, x)).sum())
    return dict(
        xy=rounded(pos),
        top=round(top, 4),
        extent=rounded(hi - lo),
        pixel=[int(np.median(xs)), int(np.median(ys))],
        sim=round(similarity, 3),
        n=len(q),
        area=(ys, xs),
        depth=new.depth[ys, xs].copy(),
        named=False,
    )


def identify(track, v, host, name):
    if not name or not host.scene:
        return
    segs = host.scene.segment(v, text=name, min_score=0.03, max_masks=5)
    ys, xs = track["area"]
    evidence = []
    for m in segs:
        if m.mask.shape != v.depth.shape:
            continue
        hit = int(m.mask[ys, xs].sum())
        cover = hit / len(ys)
        jaccard = hit / max(float(m.mask.sum()) + len(ys) - hit, 1)
        evidence.append([round(float(m.score), 4), round(cover, 3), round(jaccard, 3)])
        if cover > 0.32 and jaccard > 0.16 and m.score >= 0.05:
            track["named"] = True
    track["masks"] = evidence


def residual(track, v):
    ys, xs = track["area"]
    valid = v.valid()[ys, xs] & ~v.robot[ys, xs]
    n = int(valid.sum())
    if n < max(len(ys) * 0.15, 24):
        return None
    return round(float((abs(v.depth[ys, xs][valid] - track["depth"][valid]) < 0.014).mean()), 3)


def supported(track):
    # A low-confidence label by itself is insufficient. Require its mask to
    # tightly agree with a persistent 3-D track and the original appearance.
    if not track or track.get("sim", 0.0) < 0.78:
        return False
    return any(
        score >= 0.04 and cover >= 0.76 and iou >= 0.56
        for score, cover, iou in track.get("masks", ())
    )


def low_conflict(track, point, hand_z):
    return bool(
        supported(track)
        and 0.03 <= point[2] <= 0.16
        and hand_z - point[2] >= 0.045
        and math.dist(track["xy"], point[:2]) >= 0.09
    )


def locate(track, view, segments):
    """Return a newly measured, masked 3-D contact region if evidence agrees."""
    if not supported(track):
        return
    ys, xs = track["area"]
    valid = view.valid() & ~view.robot
    stable = valid[ys, xs] & (abs(view.depth[ys, xs] - track["depth"]) < 0.012)
    if stable.sum() < max(60, len(xs) * 0.53):
        return
    # The target may be second in a class list. Score by spatial agreement.
    candidates = []
    for seg in segments:
        if seg.mask.shape != valid.shape or seg.score < 0.03:
            continue
        mask = valid & seg.mask.astype(bool)
        hit = int((mask[ys, xs] & stable).sum())
        iou = hit / max(1, int(mask.sum()) + int(stable.sum()) - hit)
        if hit > 0.7 * stable.sum() and iou > 0.43:
            candidates.append((iou, mask, float(seg.score)))
    if not candidates:
        return
    iou, mask, score = max(candidates, key=lambda m: m[0])
    y, x = np.nonzero(mask)
    xyz = view.back_project(x, y, view.depth[y, x].astype(float))
    keep = (xyz[:, 2] > 0.015) & (xyz[:, 2] < track["top"] + 0.017)
    keep &= np.linalg.norm(xyz[:, :2] - track["xy"], axis=1) < 0.055
    q = xyz[keep]
    if len(q) < 50:
        return
    low, high = np.percentile(q[:, :2], [3, 97], axis=0)
    center = (low + high) / 2
    top = float(np.percentile(q[:, 2], 98))
    if (
        math.dist(center, track["xy"]) > 0.018
        or abs(top - track["top"]) > 0.016
        or not 0.055 < top < 0.185
        or min(high - low) < 0.009
        or max(high - low) > 0.098
    ):
        return
    return dict(
        xy=tuple(round(float(c), 4) for c in center),
        top=round(top, 4),
        pixel=(int(np.median(x[keep])), int(np.median(y[keep]))),
        score=round(score, 4),
        iou=round(iou, 3),
        stationary=round(float(stable.mean()), 3),
        extent=tuple(round(float(c), 4) for c in high - low),
    )
