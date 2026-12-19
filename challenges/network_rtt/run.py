"""Launch from the responder. The CPU smoke check needs no remote host or GPU."""

import argparse
import concurrent.futures as cf
import ctypes as c
import hashlib
import ipaddress
import json
import os
import random
import secrets
import shlex
import shutil
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
# Requests per block, randomized rounds, rate of the exponential waiting time.
SCHEDULES = {
    "smoke": (1000, 2, 20000),
    "cpu": (5000, 2, 20000),
    "pilot": (40000, 2, 20000),
    "million": (25000, 40, 20000),
    "sparse": (24, 4, 3),
}


def cpus(key, count=None):
    values = [int(x) for x in os.environ[key].split(",")]
    if (
        (count is not None and len(values) != count)
        or len(set(values)) != len(values)
        or min(values) < 0
    ):
        raise ValueError(f"{key} must list distinct CPU numbers")
    return values


def endpoints(smoke):
    if smoke:
        available = sorted(os.sched_getaffinity(0))
        if len(available) < 5:
            raise RuntimeError("The loopback check needs five available logical CPUs")
        loop = socket.gethostbyname("localhost")
        if not ipaddress.ip_address(loop).is_loopback:
            raise RuntimeError("Expected IPv4 loopback")
        return loop, loop, available[:3], available[3:5]
    witness = str(ipaddress.IPv4Address(os.environ["POE_WITNESS_IP"]))
    responder = str(ipaddress.IPv4Address(os.environ["POE_RESPONDER_IP"]))
    if witness == responder:
        raise ValueError("Choose different witness and responder addresses")
    return witness, responder, cpus("POE_WITNESS_CPUS", 3), cpus("POE_RESPONDER_CPUS", 2)


def command(smoke, args):
    if smoke:
        return ["build/witness", *args]
    # The binary is already installed on the CPU host. Only control data and
    # timing records use this channel. Ping traffic uses a single UDP flow.
    remote = [os.environ["POE_WITNESS_BIN"], *args]
    if "POE_WITNESS_NUMA" in os.environ:
        remote = ["numactl", "--membind=" + str(int(os.environ["POE_WITNESS_NUMA"])), *remote]
    return [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oClearAllForwardings=yes",
        "--",
        os.environ["POE_WITNESS_SSH"],
        shlex.join(remote),
    ]


def measure(
    path, cfg, witness, responder, *, library=ROOT / "build/responder.so", record="server.bin"
):
    lib = c.CDLL(str(library))
    lib.serve.argtypes = [
        c.c_int,
        c.c_char_p,
        c.c_char_p,
        c.c_int,
        c.c_int,
        c.c_int,
        c.c_int,
        c.c_char_p,
        c.c_char_p,
        c.c_uint64,
        c.c_char_p,
        c.c_char_p,
    ]
    lib.serve.restype = c.c_int
    args = [cfg["per"], cfg["order"], cfg["hz"], *cfg["witness"], witness, responder]
    cmd = command(cfg["schedule"] == "smoke", list(map(str, args)))
    control, server = socket.socketpair()
    with (
        cf.ThreadPoolExecutor(1) as pool,
        control,
        server,
        subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as peer,
    ):
        control.settimeout(60)
        try:
            (port,) = struct.unpack("<H", peer.stdout.read(2))
            seed = secrets.randbits(64)
            keys = secrets.token_bytes(64)
            task = pool.submit(
                lib.serve,
                server.fileno(),
                responder.encode(),
                witness.encode(),
                port,
                *cfg["responder"],
                cfg["per"],
                cfg["order"].encode(),
                b"tagged" if cfg["inference"] else b"cpu",
                seed,
                keys,
                os.fsencode(path / record),
            )
            bound = control.recv(2, socket.MSG_WAITALL)
            if len(bound) != 2:
                raise RuntimeError("responder initialization failed")
            peer.stdin.write(bound + struct.pack("<Q", seed) + keys)
            peer.stdin.flush()
            if peer.stdout.read(1) != b"D":
                raise RuntimeError("witness did not confirm every reply")
            with (path / "witness.bin").open("xb") as target:
                shutil.copyfileobj(peer.stdout, target, 1 << 20)
            if peer.wait(timeout=30) or task.result(timeout=30):
                raise RuntimeError("endpoint failure")
        finally:
            control.shutdown(socket.SHUT_RDWR)
            if peer.poll() is None:
                peer.terminate()


def with_inference(path, cfg, witness, responder, measurement=measure):
    load_cpus = set(cpus("POE_LOAD_CPUS"))
    if load_cpus.intersection(cfg["responder"]) or not load_cpus.issubset(os.sched_getaffinity(0)):
        raise ValueError("Use separate, allocated CPUs for inference")
    os.sched_setaffinity(0, load_cpus)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    import torch
    import transformers

    from workload import Workload

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Allocate exactly one visible GPU to this job")
    torch.set_num_threads(2)
    torch.manual_seed(9044)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.cuda.set_device(0)
    cfg.update(
        gpu_model=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        power_limit_w=os.environ.get("POE_POWER_LIMIT_W"),
    )
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        cf.ThreadPoolExecutor(1) as pool,
    ):
        work = Workload(
            SimpleNamespace(batch=4, prefix=256, steps=16, blocking_end=cfg.get("blocking_end", False))
        )
        with (path / "cycles.csv").open("x", buffering=1) as cycles:
            print("window,start,end,prefill_ms,decode_ms", file=cycles)
            for phase in ("before", "overlap", "after"):
                if phase == "overlap":
                    job = pool.submit(measurement, path, cfg, witness, responder)
                    while not job.done():
                        print(phase, *work.cycle(), sep=",", file=cycles)
                    job.result()
                else:
                    until = time.monotonic() + (7 if phase == "before" else 3)
                    while time.monotonic() < until:
                        print(phase, *work.cycle(), sep=",", file=cycles)
                work.check()


def run(schedule, path):
    witness, responder, w, r = endpoints(schedule == "smoke")
    if not set(r).issubset(os.sched_getaffinity(0)):
        raise ValueError("Use allocated responder CPUs")
    per, rounds, hz = SCHEDULES[schedule]
    generator = random.Random(274)
    order = "".join("".join(generator.sample("0123", 4)) for _ in range(rounds))
    gpu = schedule not in ("smoke", "cpu")
    job = os.getenv("POE_JOB_ID") or os.getenv("SLURM_JOB_ID")
    if gpu and not job:
        raise RuntimeError("Run in a scheduled GPU job and set POE_JOB_ID")
    cfg = {
        "schedule": schedule,
        "per": per,
        "order": order,
        "hz": hz,
        "n": per * len(order),
        "warm": 128,
        "skip": 16,
        "busy": 25,
        "witness": w,
        "responder": r,
        "inference": gpu,
        "job_id": job,
        "command": f"python run.py {schedule} {path.name}",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    # Private raw records and launch metadata stay under the scratch directory.
    if gpu:
        with_inference(path, cfg, witness, responder)
    else:
        measure(path, cfg, witness, responder)
    with (path / "run.json").open("x") as f:
        json.dump(cfg, f, indent=2)
    from summarize import summarize

    summarize(path, path / "summary")
    from reports.listeners import check_rows

    check_rows(path / "summary")
    print(f"{schedule}: verified {cfg['n']:,} measured replies and checked the summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", choices=SCHEDULES)
    parser.add_argument("label", nargs="?", help="fresh name under POE_SCRATCH")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if args.schedule == "smoke" and args.label is None:
        with tempfile.TemporaryDirectory() as work:
            run(args.schedule, Path(work))
        return
    if not args.label or not args.label.isidentifier():
        parser.error("Provide a fresh, simple label")
    path = Path(os.environ["POE_SCRATCH"]).resolve() / args.label
    path.mkdir(mode=0o700)
    run(args.schedule, path)


if __name__ == "__main__":
    main()
