"""GPU telemetry and clock control (vendored from our timing harness, `poe_timing/gpu.py`, which is not published;
unchanged except that the sidecar process now runs this file directly).

Two jobs.

**Telemetry.** Sampling SM clock, memory clock, power, temperature and -- most
importantly -- the *throttle-reason bits* alongside every run. On a rented cloud pod the
host is shared even when the GPU is not, so a slow stretch of steps could be our own
thermal ramp, a power cap, or a neighbour saturating the chassis. Without throttle
reasons logged, "irreducible deployment noise" silently includes the provider and the
number cannot be defended.

**Clock control.** The adversary's cheapest counter to timing verification is not
overclocking: it is running detuned by default and spending the reserve when hiding work.
Measuring step time against a locked SM clock converts Delta into "MHz of headroom",
which is the number that decides whether the channel closes cheaply. Locking frequently
fails in unprivileged containers, so `can_lock_clocks()` probes first and the clock arm
is skipped rather than silently producing a meaningless sweep.

Run as a sidecar:

    python common/nvml_sidecar.py --sidecar --out results/cell/nvml.jsonl --hz 50
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

# Throttle-reason bit names, resolved defensively: NVML renamed this family from
# "ClocksThrottleReason*" to "ClocksEventReason*" and not every binding has both.
_THROTTLE_BITS = (
    "GpuIdle",
    "ApplicationsClocksSetting",
    "SwPowerCap",
    "HwSlowdown",
    "SyncBoost",
    "SwThermalSlowdown",
    "HwThermalSlowdown",
    "HwPowerBrakeSlowdown",
    "DisplayClockSetting",
)


class NvmlUnavailable(RuntimeError):
    pass


@dataclass(slots=True)
class GpuSample:
    t_host_mono_ns: int
    sm_clock_mhz: int | None = None
    mem_clock_mhz: int | None = None
    power_w: float | None = None
    temp_c: int | None = None
    gpu_util_pct: int | None = None
    mem_util_pct: int | None = None
    throttle_reasons: list[str] = field(default_factory=list)
    mem_used_mib: int | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


class NvmlSampler:
    """Thin NVML wrapper. Constructing it initialises NVML; use as a context manager."""

    def __init__(self, device_index: int | None = None) -> None:
        try:
            import pynvml  # type: ignore
        except ImportError as exc:
            raise NvmlUnavailable(
                "pynvml missing: pip install 'poe-timing[gpu]' (nvidia-ml-py)"
            ) from exc
        self._nvml = pynvml
        try:
            pynvml.nvmlInit()
        except Exception as exc:
            raise NvmlUnavailable(f"nvmlInit failed: {exc}") from exc

        if device_index is None:
            # Respect CUDA_VISIBLE_DEVICES so the sidecar samples the GPU we are using.
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
            device_index = int(visible) if visible.isdigit() else 0
        self.device_index = device_index
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

        self._reason_map: dict[int, str] = {}
        for name in _THROTTLE_BITS:
            for prefix in ("nvmlClocksThrottleReason", "nvmlClocksEventReason"):
                bit = getattr(pynvml, prefix + name, None)
                if bit is not None:
                    self._reason_map[int(bit)] = name
                    break

        self._reasons_fn = (
            getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
            or getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
        )

    def __enter__(self) -> "NvmlSampler":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass

    def device_name(self) -> str:
        name = self._nvml.nvmlDeviceGetName(self._handle)
        return name.decode() if isinstance(name, bytes) else str(name)

    def sample(self) -> GpuSample:
        n, h = self._nvml, self._handle
        s = GpuSample(t_host_mono_ns=time.monotonic_ns())

        def _try(fn, *args):
            try:
                return fn(*args)
            except Exception:
                return None

        s.sm_clock_mhz = _try(n.nvmlDeviceGetClockInfo, h, n.NVML_CLOCK_SM)
        s.mem_clock_mhz = _try(n.nvmlDeviceGetClockInfo, h, n.NVML_CLOCK_MEM)
        mw = _try(n.nvmlDeviceGetPowerUsage, h)
        s.power_w = mw / 1000.0 if mw is not None else None
        s.temp_c = _try(n.nvmlDeviceGetTemperature, h, n.NVML_TEMPERATURE_GPU)
        util = _try(n.nvmlDeviceGetUtilizationRates, h)
        if util is not None:
            s.gpu_util_pct = util.gpu
            s.mem_util_pct = util.memory
        mem = _try(n.nvmlDeviceGetMemoryInfo, h)
        if mem is not None:
            s.mem_used_mib = int(mem.used // (1024 * 1024))

        if self._reasons_fn is not None:
            bits = _try(self._reasons_fn, h)
            if bits is not None:
                s.throttle_reasons = [
                    name
                    for bit, name in self._reason_map.items()
                    # GpuIdle is not interference; it just means nothing was running.
                    if (bits & bit) and name != "GpuIdle"
                ]
        return s


# --------------------------------------------------------------------------------------
# Clock control
# --------------------------------------------------------------------------------------


def _nvidia_smi(*args: str, timeout: float = 20.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["nvidia-smi", *args], capture_output=True, text=True, timeout=timeout
    )


def can_lock_clocks() -> tuple[bool, str]:
    """Probe whether this container may lock SM clocks.

    Unprivileged containers on RunPod/Vast usually cannot. Returns (ok, reason) so the
    caller can skip the clock arm with an explanation instead of collecting a sweep in
    which the clock never actually changed.
    """
    try:
        probe = _nvidia_smi("--query-gpu=clocks.max.sm", "--format=csv,noheader")
    except FileNotFoundError:
        return (False, "nvidia-smi not on PATH")
    except Exception as exc:
        return (False, f"nvidia-smi failed: {exc}")
    if probe.returncode != 0:
        return (False, f"nvidia-smi query failed: {probe.stderr.strip()}")

    max_mhz = probe.stdout.strip().splitlines()[0].split()[0]
    attempt = _nvidia_smi("-lgc", f"{max_mhz},{max_mhz}")
    if attempt.returncode != 0:
        msg = (attempt.stderr or attempt.stdout).strip().splitlines()
        return (False, msg[-1] if msg else "clock lock rejected")
    _nvidia_smi("-rgc")
    return (True, f"clock locking permitted (max SM {max_mhz} MHz)")


def supported_sm_clocks() -> list[int]:
    """Supported SM clock values in MHz, descending. Empty if the query is unavailable."""
    try:
        res = _nvidia_smi(
            "--query-supported-clocks=graphics", "--format=csv,noheader,nounits"
        )
    except Exception:
        return []
    if res.returncode != 0:
        return []
    out: list[int] = []
    for line in res.stdout.splitlines():
        tok = line.strip().split()
        if tok and tok[0].isdigit():
            out.append(int(tok[0]))
    return sorted(set(out), reverse=True)


def lock_sm_clock(mhz: int) -> None:
    res = _nvidia_smi("-lgc", f"{mhz},{mhz}")
    if res.returncode != 0:
        raise RuntimeError(
            f"could not lock SM clock to {mhz} MHz: "
            f"{(res.stderr or res.stdout).strip()}"
        )


def reset_clocks() -> None:
    _nvidia_smi("-rgc")


@contextmanager
def locked_clock(mhz: int | None) -> Iterator[None]:
    """Lock the SM clock for the duration of a run, then always reset.

    `mhz=None` is a no-op, so callers need no branching for the unlocked arm.
    """
    if mhz is None:
        yield
        return
    lock_sm_clock(mhz)
    try:
        yield
    finally:
        reset_clocks()


# --------------------------------------------------------------------------------------
# Sidecar
# --------------------------------------------------------------------------------------


class Sidecar:
    """Spawns the telemetry sampler as a separate process.

    Separate process rather than a thread on purpose: a sampling thread inside the
    measurement process would contend for the GIL with the decode loop and inject
    exactly the host-side jitter we are trying to characterise.
    """

    def __init__(self, out_path: str | Path, *, hz: float = 50.0) -> None:
        self.out_path = Path(out_path)
        self.hz = hz
        self._proc: subprocess.Popen | None = None

    def __enter__(self) -> "Sidecar":
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._proc = subprocess.Popen(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--sidecar",
                "--out",
                str(self.out_path),
                "--hz",
                str(self.hz),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        return self

    def __exit__(self, *exc) -> None:
        if self._proc is None:
            return
        self._proc.send_signal(signal.SIGINT)
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        self._proc = None


def _sidecar_main(out: str, hz: float) -> int:
    try:
        sampler = NvmlSampler()
    except NvmlUnavailable as exc:
        print(f"nvml unavailable, sidecar exiting: {exc}", file=sys.stderr)
        return 0  # not fatal to the experiment; the run just has no telemetry

    period = 1.0 / hz if hz > 0 else 0.02
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    stop = False

    def _handle(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)

    with sampler, path.open("w", buffering=1 << 16) as fh:
        next_t = time.monotonic()
        while not stop:
            fh.write(json.dumps(sampler.sample().to_json_dict(), separators=(",", ":")) + "\n")
            next_t += period
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.monotonic()  # fell behind; resynchronise
        fh.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPU telemetry sidecar / clock probe")
    ap.add_argument("--sidecar", action="store_true", help="run the sampling loop")
    ap.add_argument("--out", default="nvml.jsonl")
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--probe-clocks", action="store_true")
    args = ap.parse_args(argv)

    if args.probe_clocks:
        ok, reason = can_lock_clocks()
        print(f"clock locking: {'YES' if ok else 'NO'} -- {reason}")
        clocks = supported_sm_clocks()
        if clocks:
            print(f"supported SM clocks (MHz): {clocks[:8]} ... {clocks[-3:]}")
        return 0

    if args.sidecar:
        return _sidecar_main(args.out, args.hz)

    with NvmlSampler() as s:
        print(s.device_name())
        print(json.dumps(s.sample().to_json_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
