"""Decline speculative work when a parent was replaced or vision needs the GPU."""

import ctypes
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path


def identifier(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


@lru_cache(maxsize=1)
def admission():
    fn = ctypes.CDLL(os.environ["RUA_ADMISSION"]).rua_admit
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_uint64] * 10
    return fn


def resident(work, salt):
    parent = json.loads((work / "parent.json").read_bytes())
    record = json.loads((work / "residency.json").read_bytes())
    # An internal vLLM request may carry its engine suffix.
    rid = parent["parent"]
    if (
        parent["salt"] != salt
        or record["salt"] != salt
        or not (record["parent"] == rid or record["parent"].startswith(rid + "-"))
        or record["at"] < parent["since"]
    ):
        return False, 0, 0, 0
    hit, pages, refund = (record[q] for q in ("hit", "free", "refundable"))
    if any(type(x) is not int or not 0 <= x < 2**32 for x in (hit, pages, refund)):
        return False, 0, 0, 0
    now = time.monotonic()
    if not 0 <= now - record["at"] < 7:
        return False, 0, 0, 0
    ok = admission()(
        identifier(salt),
        identifier(rid),
        identifier(record["salt"]),
        identifier(record["parent"][: len(rid)]),
        int(now * 1000),
        int(record["at"] * 1000),
        hit,
        pages,
        refund,
        108,
    )
    return bool(ok), hit, pages, refund


def budget(lane):
    context = lane.agent.pipe.used
    free = None
    if lane.gpu:
        mem = (ctypes.c_ulonglong * 3)()
        if lane.gpu[0].nvmlDeviceGetMemoryInfo(lane.gpu[1], ctypes.byref(mem)) == 0:
            free = mem[1] // (1 << 20)
    try:
        ok, hit, pages, refund = resident(Path(os.environ["RUA_RUN"]) / "work", lane.agent.pipe.key)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        ok, hit, pages, refund = False, 0, 0, 0
    # The parent retains its 16K budget. Optional siblings consume at most 136 tokens.
    ceiling = 10300
    if free is not None and free >= 464:
        ceiling = 12300
    if pages + refund >= 115 and free is not None and free >= 434:
        ceiling = 13650
    # Prefer the second (carry) job only if the previous protected pages can be handed off.
    if lane.sent_once and refund == 0 and pages < 115:
        ceiling = min(ceiling, 11400)
    allowed = ok and free is not None and free >= 340 and 0 < context <= ceiling
    lane.note(
        "budget",
        pages=pages,
        refundable=refund,
        resident=hit,
        free_mib=free,
        context=context,
        limit=ceiling,
        allowed=bool(allowed),
        repeated=bool(lane.sent_once),
    )
    return allowed
