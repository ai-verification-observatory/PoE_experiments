"""Run one RTT follow-up in an allocation. Live records stay in POE_SCRATCH."""

import argparse
import concurrent.futures as cf
import ctypes as c
import hashlib
import ipaddress
import json
import os
import random
import secrets
import select
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = HERE / "build"
sys.path.insert(1, str(ROOT))
import run as listener

# The witness and responder must agree on every transition and exclusion.
COPIES = {
    "pilot": (5000, 2, 20000, "012345"),
    "full": (25000, 40, 20000, "0123"),
    "paced": (10000, 8, 20000, "0453"),
    "sparse": (24, 4, 3, "0453"),
}
SETTINGS = {
    "sparse": (700, 5, 250, [0, 1, 8, 64, 65]),
    "sparse-b": (800, 5, 250, [0, 1, 65, 2049, 2113]),
    "polling": (3500, 5, 5000, [0, 1, 65, 512, 1024, 2048, 2049, 2113]),
    "stress": (25000, 6, 20000, [0, 1, 65, 2049, 2113]),
}
SEND = {"tiny": 256, "defer": 256, "wrap": 70000, "dense": 1000000, "sparse": 96}
CHAIN = {"pilot": 12, "idle": 180, "qwen": 240, "prepared": 300}


def plan(mode, name):
    cfg = {"mode": mode, "schedule": name, "warm": 128, "hz": 20000, "inference": True}
    if mode in ("nic", "nic-gpu", "scan", "pcie"):
        if mode == "pcie":
            per, rounds, hz, arms = COPIES[name]
            rng = random.Random(274)
            loads = "".join("".join(rng.sample(arms, len(arms))) for _ in range(rounds))
            cfg.update(loads=loads)
            count = len(loads)
        elif mode == "scan":
            cfg["blocking_end"] = {"original": False, "blocking": True}[name]
            per, count, hz = 25000, 40, 20000
        else:
            per, count, hz = {
                "pilot": (256, 2, 20000),
                "dense": (25000, 40, 20000),
                "sparse": (24, 4, 3),
            }[name]
        cfg.update(per=per, order="3" * count, n=per * count, skip=16, hz=hz)
    elif mode == "send":
        cfg.update(
            n=SEND[name],
            hz=3 if name == "sparse" else 20000,
            delay_us=2000 if name == "defer" else 0,
            inference=name in ("dense", "sparse"),
        )
    elif mode == "rc":
        cfg["n"] = {"pilot": 256, "dense": 1000000}[name]
    elif mode == "settings":
        per, rounds, hz, masks = SETTINGS[name]
        rng = random.Random(517)
        order = [x for _ in range(rounds) for x in rng.sample(masks, len(masks))]
        cfg.update(
            hz=hz,
            order=order,
            n=(per + 128) * len(order),
            block=per + 128,
            inference=name != "polling",
        )
    elif mode == "one_round":
        cfg.update(
            n=CHAIN[name],
            hz=3,
            inference=name in ("qwen", "prepared"),
            prepared=name == "prepared",
        )
    elif mode == "cpu":
        cfg.update(n={"smoke": 1000, "control": 200000}[name], inference=False)
    else:
        raise KeyError(mode)
    return cfg


def single(path, cfg, witness, responder):
    """Use one outstanding stream of scheduled sends, with no retries."""
    n = cfg["n"]
    busy = 0 if cfg["mode"] == "settings" else 25
    prepared = int(cfg.get("prepared", False))

    def spec(cpus):
        return ",".join(
            map(str, [cpus[0], cfg.get("block", n), cpus[1], *cfg.get("order", [0])])
        )

    os.environ["SERVER_PLAN"] = spec(cfg["responder"])
    mode = {"settings": "tagged", "one_round": "one_round", "cpu": "cpu"}[cfg["mode"]]
    lib = c.CDLL(str(BUILD / "single.so"))
    I, B = c.c_int, c.c_char_p
    lib.serve.argtypes = [I, B, B, I, I, I, I, B, c.c_uint64, B, B, I]
    lib.serve.restype = I
    args = list(
        map(
            str,
            [
                n,
                cfg["hz"],
                busy,
                prepared,
                spec(cfg["witness"]),
                int(mode == "one_round"),
                witness,
                responder,
            ],
        )
    )
    cmd = (
        [BUILD / "single_witness", *args]
        if cfg["schedule"] == "smoke"
        else listener.command(False, args)
    )
    control, server = socket.socketpair()
    with (
        cf.ThreadPoolExecutor(1) as pool,
        control,
        server,
        subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as w,
    ):
        control.settimeout(60)
        try:
            (port,) = struct.unpack("<H", w.stdout.read(2))
            seed, keys = secrets.randbits(64), secrets.token_bytes(64)
            task = pool.submit(
                lib.serve,
                server.fileno(),
                responder.encode(),
                witness.encode(),
                port,
                cfg["responder"][0],
                busy,
                n,
                mode.encode(),
                seed,
                keys,
                os.fsencode(path / "server.bin"),
                prepared,
            )
            bound = control.recv(2, socket.MSG_WAITALL)
            if len(bound) != 2:
                raise RuntimeError("responder initialization")
            w.stdin.write(bound + struct.pack("<Q", seed) + keys)
            w.stdin.flush()
            if prepared:
                if w.stdout.read(1) != b"W":
                    raise RuntimeError("missing warmup")
                cfg["baseline_begin"] = time.monotonic_ns()
                time.sleep(15)
                cfg["baseline_end"] = time.monotonic_ns()
                w.stdin.write(b"G")
                w.stdin.flush()
            if w.stdout.read(1) != b"D":
                raise RuntimeError("incomplete trial")
            control.sendall(b"D")
            with (path / "witness.bin").open("xb") as output:
                shutil.copyfileobj(w.stdout, output)
            if w.wait(timeout=30) or task.result(timeout=60):
                raise RuntimeError("trial failed")
        finally:
            control.shutdown(socket.SHUT_RDWR)
            if w.poll() is None:
                w.terminate()


def send(path, cfg, witness, responder):
    """Two local processes on one adapter. Start only after the witness is ready."""
    cmd = [
        BUILD / "ud_witness",
        str(cfg["n"]),
        str(cfg["hz"]),
        witness,
        responder,
        str(cfg["delay_us"]),
        str(cfg["witness"][0]),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as w:
        try:
            poll = select.poll()
            poll.register(w.stdout, select.POLLIN)
            event = poll.poll(20000)
            if not event or not event[0][1] & select.POLLIN:
                raise RuntimeError("no local timestamped UD queue")
            lib = c.CDLL(str(BUILD / "ud.so"))
            lib.respond.argtypes = [
                c.c_int,
                c.c_int,
                c.c_char_p,
                c.c_char_p,
                c.c_int,
                c.c_char_p,
            ]
            lib.respond.restype = c.c_int
            rc = lib.respond(
                w.stdout.fileno(),
                w.stdin.fileno(),
                responder.encode(),
                witness.encode(),
                cfg["n"] + cfg["warm"],
                os.fsencode(path / "pairs.bin"),
            )
            w.stdin.close()
            if rc or w.wait(timeout=10):
                raise RuntimeError("UD trial failed")
        finally:
            if w.poll() is None:
                w.terminate()


def measure(path, cfg, witness, responder):
    mode = cfg["mode"]
    if mode in ("one_round", "settings", "cpu"):
        return single(path, cfg, witness, responder)
    if mode == "send":
        return send(path, cfg, witness, responder)
    if mode == "rc":
        lib = c.CDLL(str(BUILD / "detail.so"))
        lib.inference_trial.argtypes = [c.c_char_p, c.c_int, c.c_int]
        lib.inference_trial.restype = c.c_int
        if lib.inference_trial(os.fsencode(path), cfg["n"], cfg["hz"]):
            raise RuntimeError("local RC trial failed")
        return
    if mode == "pcie":
        os.environ.update(
            PCIE_ORDER=cfg["loads"], PCIE_PER=str(cfg["per"]), PCIE_RESULTS=str(path)
        )
    library = {"pcie": BUILD / "load.so", "nic-gpu": ROOT / "direct/build/udp.so"}.get(
        mode, ROOT / "build/responder.so"
    )
    if mode == "scan" and "POE_TAP_CPU" in os.environ:
        library = BUILD / "observer.so"
        os.environ.update(
            TAP_OUT=str(path / "tap.bin"),
            TAP_COUNT=str(cfg["warm"] + cfg["n"] + len(cfg["order"]) * cfg["skip"]),
        )
    listener.measure(path, cfg, witness, responder, library=library)
    if mode in ("nic", "nic-gpu"):
        # A software witness has a different record width. Never reinterpret its clocks.
        binary = path / "witness.bin"
        if binary.stat().st_size != 16 * (
            cfg["warm"] + len(cfg["order"]) * (cfg["per"] + cfg["skip"])
        ):
            raise ValueError("install the NIC witness binary")
        binary.rename(path / "pairs.bin")


def configure(cfg, loopback):
    mode = cfg["mode"]
    if mode in ("send", "rc"):
        addr = (
            "local"
            if mode == "rc"
            else str(ipaddress.IPv4Address(os.environ["POE_RESPONDER_IP"]))
        )
        w = listener.cpus("POE_WITNESS_CPUS", 1) if mode == "send" else []
        r = listener.cpus("POE_HELPER_CPU", 1)
        if mode == "rc":
            os.environ["POE_RDMA_DEVICE"]
            int(os.environ["POE_GID_INDEX"])
            if "POE_TAP_CPU" in os.environ:
                r += listener.cpus("POE_TAP_CPU", 1)
        witness = responder = addr
        reserved = r + w
    elif loopback:
        if mode != "scan":
            raise ValueError("--loopback applies to scan runs")
        witness = responder = socket.gethostbyname("localhost")
        if not ipaddress.ip_address(witness).is_loopback:
            raise RuntimeError("expected loopback")
        w = listener.cpus("POE_WITNESS_CPUS", 3)
        r = listener.cpus("POE_RESPONDER_CPUS", 2)
        cfg.update(schedule="smoke", loopback=True)
        reserved = w + r
    else:
        witness, responder, w, r = listener.endpoints(cfg["schedule"] == "smoke")
        reserved = list(r)
        if mode == "pcie":
            reserved += listener.cpus("POE_H2D_CPU", 1) + listener.cpus(
                "POE_D2H_CPU", 1
            )
    if mode == "scan":
        if "POE_TAP_CPU" in os.environ:
            reserved += listener.cpus("POE_TAP_CPU", 1)
        if "POE_OBSERVER_CPU" in os.environ:
            reserved += listener.cpus("POE_OBSERVER_CPU", 1)
        if loopback:
            count = (
                (100 if "POE_TAP_CPU" in os.environ else 40)
                if cfg["blocking_end"]
                else 80
            )
            cfg.update(n=count * cfg["per"], order="3" * count)
    if cfg["inference"]:
        reserved += listener.cpus("POE_LOAD_CPUS")
    if len(set(reserved)) != len(reserved) or not set(reserved) <= os.sched_getaffinity(
        0
    ):
        raise ValueError("use distinct, allocated local CPUs")
    cfg.update(responder=r, witness=w)
    return witness, responder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "cpu",
            "nic",
            "nic-gpu",
            "pcie",
            "send",
            "rc",
            "scan",
            "settings",
            "one_round",
        ],
    )
    parser.add_argument("schedule")
    parser.add_argument("label")
    parser.add_argument("--loopback", action="store_true", help="local scan comparison")
    args = parser.parse_args()
    if args.label in ("", ".", "..") or Path(args.label).name != args.label:
        parser.error("use a new directory name")
    try:
        cfg = plan(args.mode, args.schedule)
    except KeyError:
        parser.error("invalid schedule for this mode, see RUNNING.md")
    job = os.getenv("POE_JOB_ID") or os.getenv("SLURM_JOB_ID")
    if args.mode != "cpu" and not job:
        parser.error("run GPU trials in an allocated job")
    path = Path(os.environ["POE_SCRATCH"]).resolve() / args.label
    os.chdir(ROOT)
    witness, responder = configure(cfg, args.loopback)
    cfg.update(
        job_id=job,
        command=sys.argv,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        power_limit_w=os.getenv("POE_POWER_LIMIT_W"),
        python=sys.version,
    )
    if not cfg["inference"] and args.mode != "cpu":
        cfg.update(
            gpu_model=os.environ["POE_GPU_MODEL"], cuda=os.environ["POE_CUDA_VERSION"]
        )
    path.mkdir(mode=0o700)
    (path / "plan.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if cfg["inference"]:
        listener.with_inference(path, cfg, witness, responder, measure)
    else:
        measure(path, cfg, witness, responder)
    (path / "run.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
