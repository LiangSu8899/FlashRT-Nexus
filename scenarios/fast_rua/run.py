"""Run a single, local, real-time Fast-RUA LIBERO episode or an explicit suite."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEXUS = HERE.parents[1]
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def starts():
    for seed in (17, 18):
        for i in range(10):
            yield f"libero_object_t{i}", seed, 13 if seed == 17 else 15
    for seed in (19, 20):
        for name in ("goal_t0", "goal_t5", "goal_t7", "object_t0", "object_t7", "spatial_t2"):
            yield "libero_" + name, seed, None
    for i in range(1, 5):
        yield f"libero_goal_t{i}", 27, None


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "flashrt",
        "harness",
        "libero",
        "libero-pro",
        "sam3",
        "sam-checkpoint",
        "model",
        "draft",
        "engine-python",
        "run",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    cache = p.add_mutually_exclusive_group()
    cache.add_argument(
        "--flashinfer-cache", type=Path, help="copy a trusted matching FlashInfer cache"
    )
    cache.add_argument(
        "--flashinfer-workspace",
        type=Path,
        help="reuse a private FlashInfer build directory",
    )
    p.add_argument("--port", type=int, default=23483)
    p.add_argument("--task", default="libero_object_t0")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--suite", action="store_true", help="all 36 fixed starts")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--check", action="store_true", help="build and verify imports only")
    a = p.parse_args()
    if not 1 <= a.repeat <= 5 or not 1024 <= a.port <= 65534:
        p.error("repeat must be 1..5 and port 1024..65534")
    a.jobs = list(starts()) if a.suite else [s for s in starts() if s[:2] == (a.task, a.seed)]
    if not a.jobs:
        p.error("Choose a task/seed from starts()")
    for name, value in vars(a).items():
        if isinstance(value, Path):
            # Keep the venv entry point even when it is a symlink.
            v = value.expanduser().absolute()
            if name not in ("run", "flashinfer_workspace") and not v.exists():
                p.error(f"{name} not found: {v}")
            setattr(a, name, v)
    return a


def prepare(a):
    producer = a.flashrt / "examples/blackwell/fast_rua"
    if not all((producer / name).is_file() for name in ("server.py", "vision.py")):
        raise FileNotFoundError(
            "This scenario needs the archived vLLM reference at FlashRT d0ea145. "
            "See scenarios/fast_rua/README.md for the isolated checkout."
        )
    if not __debug__ or os.getenv("CUDA_VISIBLE_DEVICES", "0") != "0":
        raise RuntimeError("Use physical GPU 0 with Python assertions enabled")
    root = a.run
    if len(os.fsencode(root / "work/duplex.sock")) >= 108:
        raise ValueError("Shorten --run to fit the Unix socket")
    root.mkdir(parents=True, mode=0o700)
    for d in ("logs", "tmp", "cache", "work", "libero", "home"):
        (root / d).mkdir()
    if a.flashinfer_cache:
        shutil.copytree(a.flashinfer_cache, root / "home/.cache/flashinfer")
    staged = root / "harness"
    shutil.copytree(
        a.harness, staged, ignore=shutil.ignore_patterns("__pycache__", ".git", ".venv")
    )
    shutil.copyfile(
        HERE / "sim/rua_realtime.py", staged / "src/rua_harness/benches/rua_realtime.py"
    )
    lr = a.libero_pro / "liberopro/liberopro"
    paths = dict(
        benchmark_root=lr,
        bddl_files=lr / "bddl_files",
        init_states=lr / "init_files",
        datasets=a.libero / "libero/datasets",
        assets=lr / "assets",
    )
    for name, path in paths.items():
        if name != "datasets" and not path.is_dir():
            raise FileNotFoundError(path)
    (root / "libero/config.yaml").write_text(json.dumps(paths, default=str))
    private = dict(
        HOME=str(root / "home"),
        XDG_CACHE_HOME=str(root / "cache"),
        TMPDIR=str(root / "tmp"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(
            map(str, [HERE, NEXUS, a.flashrt, staged / "src", a.libero_pro, a.libero, a.sam3])
        ),
        LIBERO_CONFIG_PATH=str(root / "libero"),
        LIBERO_PRO_ASSET_PATH=str(lr / "assets"),
        LIBERO_TYPE="pro",
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        CUDA_VISIBLE_DEVICES="0",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        RUA_RUN=str(root),
        RUA_MODEL=str(a.model),
        RUA_HARNESS=str(staged),
        RUA_API=f"http://127.0.0.1:{a.port}",
        HF_HUB_OFFLINE="1",
        HF_HOME=str(root / "cache/hf"),
        TRANSFORMERS_OFFLINE="1",
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
        NUMBA_CACHE_DIR=str(root / "cache/numba"),
        CUDA_CACHE_PATH=str(root / "cache/cuda"),
        TRITON_CACHE_DIR=str(root / "cache/triton"),
        NEXUS_LIB=str(root / "build/libcapsule_nexus.so"),
        RUA_ADMISSION=str(root / "work/libadmit.so"),
        OPENAI_API_KEY="local-offline",
        RUA_HARNESS_API_KEY="local-offline",
    )
    env = {
        k: os.environ[k]
        for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "LANG", "LC_ALL")
        if k in os.environ
    }
    env.update(private)

    def call(*args):
        subprocess.run(args, env=env, cwd=root, check=True)

    call("cmake", "-S", NEXUS, "-B", root / "build", "-DCMAKE_BUILD_TYPE=Release")
    call("cmake", "--build", root / "build", "-j4", "--target", "capsule_nexus")
    call(
        "c++",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-O2",
        "-I",
        NEXUS,
        HERE / "admission.cpp",
        "-o",
        env["RUA_ADMISSION"],
    )
    call(
        sys.executable,
        "-c",
        "from rua_control import controller,admission,tickets; admission.admission(); p=tickets.Planner(); p.start(1,lambda:dict(valid=True)); assert p.consume(1)[1]; p.close(); import mujoco,robosuite, sam3, mink",
    )
    call(
        a.engine_python,
        "-c",
        "import importlib.metadata as m; assert m.version('vllm').split('+')[0]=='0.32.0'",
    )
    return producer, env


def request(port, path="/health", method="GET"):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
    with HTTP.open(req, timeout=5) as r:
        return r.read()


@contextmanager
def service(root, env, port, name, cmd):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    log = root / "logs" / (name + ".log")
    print("Launching", name, log, flush=True)
    with log.open("w") as out:
        proc = subprocess.Popen(
            cmd, cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            end = time.monotonic() + 1200
            while proc.poll() is None and time.monotonic() < end:
                try:
                    request(port)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError(f"{name} did not start. See {log}")
            yield
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def episode(a, env, task, seed, tick, index):
    out = a.run / "results" / str(index) / f"{task}_{seed}"
    out.mkdir(parents=True)
    child = dict(env, RT_LOG=str(out))
    if tick:
        child.update(DISTURB=task, SHIFT_TICK=str(tick))
    settings = [
        "responses=false",
        "stream=true",
        "api=openai",
        "api_base=" + env["RUA_API"] + "/v1",
        "model=rua",
        f"sam3_url=http://127.0.0.1:{a.port + 1}",
        "reasoning_effort=",
        "depth=true",
        "max_turns=12",
        "max_tokens=512",
        "budget_s=150",
        "images_max=6",
        "images_low=4",
        "request_timeout_s=60",
    ]
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "rua_control.episode",
        "--bench",
        "libero",
        "--task",
        task,
        "--seed",
        str(seed),
        "--python",
        sys.executable,
        "--egl",
        "0",
        "--out",
        out,
        "--profile",
        "libero",
    ]
    for s in settings:
        cmd.extend(["--set", s])
    with (out / "client.log").open("w") as f:
        r = subprocess.run(
            cmd, cwd=a.run, env=child, stdout=f, stderr=subprocess.STDOUT, timeout=225
        )
    files = list(out.glob("*/result.json"))
    health = json.loads(request(a.port + 1))
    if not health["ok"] or health["counts"].get("errors", 0) or len(files) != 1:
        raise RuntimeError(f"Invalid episode. Inspect {out} and service logs")
    data = json.loads(files[0].read_bytes())
    if tick and json.loads((out / "disturb.json").read_bytes())["step"] != tick:
        raise RuntimeError("Missing scheduled disturbance")
    row = {
        key: data[key] for key in ("task", "seed", "success", "seconds", "turns", "end", "errors")
    }
    row.update(repeat=index, exit_code=r.returncode, tick=tick)
    with (a.run / "episodes.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    print(json.dumps(row), flush=True)
    if r.returncode or row["errors"]:
        raise RuntimeError(f"Controller error. Inspect {out}")
    return row


def main():
    os.umask(0o077)
    a = options()
    producer, env = prepare(a)
    if a.check:
        print("Host and simulator imports OK. No GPU episode requested.")
        return
    print(f"Requested {len(a.jobs) * a.repeat} episodes", flush=True)
    engine = [
        a.engine_python,
        producer / "server.py",
        "--model",
        a.model,
        "--draft",
        a.draft,
        "--run",
        a.run,
        "--port",
        str(a.port),
    ]
    sam = [
        sys.executable,
        "-u",
        producer / "vision.py",
        "--port",
        str(a.port + 1),
        "--checkpoint",
        a.sam_checkpoint,
        "--slack-mb",
        "128",
    ]
    engine_env = env.copy()
    if a.flashinfer_workspace:
        workspace = a.flashinfer_workspace
        workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = workspace.stat()
        if info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValueError("Use a private FlashInfer workspace owned by the current user")
        engine_env["FLASHINFER_WORKSPACE_BASE"] = str(workspace)
    with (
        service(a.run, engine_env, a.port, "engine", engine),
        service(a.run, env, a.port + 1, "vision", sam),
    ):
        request(a.port, "/rua/open", "POST")
        rows = [episode(a, env, *job, i + 1) for i in range(a.repeat) for job in a.jobs]
        print(
            f"{sum(r['success'] for r in rows)}/{len(rows)} successful, "
            f"mean episode time {statistics.mean(r['seconds'] for r in rows):.3f}s"
        )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
