"""Launch from a scheduled responder job. Keep raw records in private scratch."""

import argparse
import ctypes as c
import hashlib
import ipaddress
import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
sys.path.insert(0, str(HERE.parent))
import run as listener

# Measured requests per block, blocks, rate of exponential waits.
SCHEDULES = {
    "pilot": (1000, 1, 20000),
    "million": (25000, 40, 20000),
    "sparse": (24, 4, 3),
    "control": (10000, 10, 20000),
    "pause": (10000, 15, 20000),
}
MODES = {
    "udp": ("pilot", "million", "sparse"),
    "local": ("pilot", "million", "sparse"),
    "split": ("pilot", "control", "pause"),
    "remote": ("pilot", "control"),
}


def paused_interval(child, directory):
    """Test only the local GPU subprocess launched by this run."""
    time.sleep(3)
    if child.poll() is not None:
        raise RuntimeError("no live child to pause")
    task = Path("/proc") / str(child.pid) / "task"

    def stopped_threads():
        states = []
        for item in task.iterdir():
            status = (item / "status").read_text().splitlines()
            states.append(
                next(line.split()[1] for line in status if line.startswith("State:"))
            )
        return len(states) if states and all(s == "T" for s in states) else 0

    try:
        child.send_signal(signal.SIGSTOP)
        deadline = time.monotonic() + 1
        while not (threads := stopped_threads()):
            if time.monotonic() > deadline:
                raise RuntimeError("child did not fully stop")
            time.sleep(0.001)
        start = time.monotonic_ns()
        time.sleep(2)
        end = time.monotonic_ns()
        if stopped_threads() != threads:
            raise RuntimeError("thread state changed during pause")
    finally:
        child.send_signal(signal.SIGCONT)
    record = {"start_ns": start, "end_ns": end, "stopped_threads": threads}
    (directory / "pause.json").write_text(json.dumps(record, indent=2) + "\n")


def split(path, cfg, witness, responder):
    n = str(cfg["n"])
    args = [n, witness, responder, str(cfg["hz"]), str(cfg["witness"][0])]
    if cfg["mode"] == "remote":
        cmd = listener.command(False, args)
    else:
        cmd = [BUILD / "rc_witness", *args]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as w:
        try:
            # The CPU witness must have initialized its endpoint before we
            # launch the GPU child. Never echo setup bytes to the terminal.
            poll = select.poll()
            poll.register(w.stdout, select.POLLIN)
            state = poll.poll(20000)
            if not state or not state[0][1] & select.POLLIN:
                w.stdin.close()
                raise RuntimeError(
                    f"Witness not ready, exit status {w.wait(timeout=10)}"
                )
            gpu = [
                BUILD / "rc_gpu",
                n,
                responder,
                witness,
                path,
                str(cfg["responder"][0]),
            ]
            with subprocess.Popen(gpu, stdin=w.stdout, stdout=w.stdin) as child:
                w.stdout.close()
                w.stdin.close()
                try:
                    if cfg["schedule"] == "pause":
                        paused_interval(child, path)
                    if child.wait(timeout=310) or w.wait(timeout=10):
                        raise RuntimeError("RC endpoint failure")
                finally:
                    if child.poll() is None:
                        child.terminate()
        finally:
            if w.poll() is None:
                w.terminate()


def measure(path, cfg, witness, responder):
    if cfg["mode"] == "udp":
        listener.measure(
            path, cfg, witness, responder, library=BUILD / "udp.so", record="gpu.bin"
        )
    elif cfg["mode"] == "local":
        lib = c.CDLL(str(BUILD / "local.so"))
        lib.inference_trial.argtypes = [
            c.c_char_p,
            c.c_int,
            c.c_int,
            c.c_char_p,
            c.c_int,
        ]
        lib.inference_trial.restype = c.c_int
        status = lib.inference_trial(
            os.fsencode(path),
            cfg["n"],
            cfg["hz"],
            responder.encode(),
            cfg["responder"][0],
        )
        if status:
            raise RuntimeError(f"Local RC trial failed with status {status}")
    else:
        split(path, cfg, witness, responder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("schedule", choices=SCHEDULES)
    parser.add_argument("label", help="fresh name under POE_SCRATCH")
    args = parser.parse_args()
    mode, schedule = args.mode, args.schedule
    if not args.label.isidentifier() or schedule not in MODES[mode]:
        parser.error(f"Choose a fresh identifier and one of {MODES[mode]} for {mode}")
    job = os.getenv("POE_JOB_ID") or os.getenv("SLURM_JOB_ID")
    if not job:
        parser.error("Use a scheduled GPU job and set POE_JOB_ID")
    local = str(ipaddress.IPv4Address(os.environ["POE_RESPONDER_IP"]))
    peer = local
    if mode in ("udp", "remote"):
        peer = str(ipaddress.IPv4Address(os.environ["POE_WITNESS_IP"]))
        if peer == local:
            parser.error("Supply different interface addresses for a two-host trial")
    r = listener.cpus("POE_RESPONDER_CPUS", 2 if mode == "udp" else 1)
    w = (
        listener.cpus("POE_WITNESS_CPUS", 3 if mode == "udp" else 1)
        if mode != "local"
        else []
    )
    cpus = r + w if mode == "split" else r
    if len(set(cpus)) != len(cpus) or not set(cpus).issubset(os.sched_getaffinity(0)):
        parser.error("Choose distinct allocated local CPUs")
    per, blocks, hz = SCHEDULES[schedule]
    cfg = {
        "mode": mode,
        "schedule": schedule,
        "n": per * blocks,
        "per": per,
        "blocks": blocks,
        "hz": hz,
        "warm": 128,
        "skip": 16 if mode == "udp" else 0,
        "order": "3" * blocks,
        "witness": w,
        "responder": r,
        "inference": schedule in ("million", "sparse"),
        "job_id": job,
        "power_limit_w": os.getenv("POE_POWER_LIMIT_W"),
        "command": f"python3 trial.py {mode} {schedule} {args.label}",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    path = Path(os.environ["POE_SCRATCH"]).resolve() / args.label
    path.mkdir(mode=0o700)
    if cfg["inference"]:
        listener.with_inference(path, cfg, peer, local, measurement=measure)
    else:
        cfg.update(
            gpu_model=os.environ["POE_GPU_MODEL"], cuda=os.environ["POE_CUDA_VERSION"]
        )
        measure(path, cfg, peer, local)
    (path / "run.json").write_text(json.dumps(cfg, indent=2) + "\n")
    from reduce_trial import reduce_trial

    reduce_trial(path, path / "summary", cfg)
    print(f"Verified {cfg['n']:,} measured replies")


if __name__ == "__main__":
    main()
