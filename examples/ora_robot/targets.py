"""The cards FlashRT serves Ora on: one row per GPU architecture with its program, its kernel library and the
checkpoint pairs measured on it. `provider.ora_model` loads the row's program; a launcher or a setup script asks from
the shell which library to build and which checkpoints to serve:

  python targets.py 9.0        ->  sm90 fp8 mixed        (library, then the precisions: the default first)
  python targets.py 10.0       ->  sm100 mixed fp8 bf16

Only the standard library is imported here.
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    capability: tuple          # CUDA compute capability (major, minor)
    cards: str
    library: str               # FlashRT csrc/hybrid_<library> -> flash_rt/libflashrt_hybrid_<library>.so
    module: str
    program: str
    precisions: tuple          # fp8: Ora-FP8 + Ora-DFlash2-FP8; mixed: Ora-NVFP4 + Ora-DFlash2-NVFP4;
                               # bf16: Ora-BF16 + Ora-DFlash2-BF16, the unquantized release. Which pair a directory
                               # holds the program reads from the checkpoint: serve.py takes no precision


TARGETS = (
    Target((12, 0), "RTX 50 series, RTX PRO 6000 Blackwell", "sm120", "flash_rt.models.ora.program_rtx", "OraRtx",
           ("mixed",)),
    Target((11, 0), "Jetson AGX Thor", "sm110", "flash_rt.models.ora.pipeline_thor", "OraThor", ("mixed",)),
    Target((10, 0), "B200", "sm100", "flash_rt.models.ora.pipeline_sm100", "OraSm100", ("mixed", "fp8", "bf16")),
    Target((9, 0), "H100, H200", "sm90", "flash_rt.models.ora.pipeline_rtx_sm90", "OraRtxSm90", ("fp8", "mixed")),
    Target((8, 0), "A100, A800", "sm80", "flash_rt.models.ora.pipeline_rtx_sm80", "OraRtxSm80", ("mixed",)),
)


def target_for(capability) -> Target:
    """The row of a compute capability, exactly (the libraries are built for sm_120a, sm_110a, sm_100a, sm_90a and sm_80,
    not for their neighbours); RuntimeError names the supported ones otherwise."""
    cap = (int(capability[0]), int(capability[1]))
    for t in TARGETS:
        if t.capability == cap:
            return t
    have = ", ".join(f"SM {t.capability[0]}.{t.capability[1]} ({t.cards})" for t in TARGETS)
    raise RuntimeError(f"no FlashRT Ora program for SM {cap[0]}.{cap[1]}; there is one for {have}")


def program_class(capability):
    t = target_for(capability)
    return getattr(importlib.import_module(t.module), t.program)


def shared_observations(mode: str, program) -> bool:
    """Does `serve.py --batch-observe <mode>` share the robots' steady observations on a card with this program
    class? "on": wherever the program has them (`observe_batch`). "auto": where the class itself says that a shared
    observation gives every robot the bits of its own turn (`observe_batch_exact = True` on the class; a program
    for which that depends on the build is left as it is, and so is the model made for it)."""
    if mode not in ("on", "auto") or not hasattr(program, "observe_batch"):
        return False
    return mode == "on" or getattr(program, "observe_batch_exact", False) is True


if __name__ == "__main__":
    major, _, minor = sys.argv[1].partition(".")
    try:
        row = target_for((int(major), int(minor or 0)))
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    print(row.library, *row.precisions)
