"""Launch a child and bound each change in its process-wide NUMA scan sequence."""

import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

C = time.monotonic_ns
SCAN = re.compile(rb"mm->numa_scan_seq\s*:\s*(\d+)")


def main():
    directory = Path(sys.argv[1])
    out = directory / "scans.csv"
    if out.exists():
        raise FileExistsError(out)
    cpu = int(os.environ["POE_OBSERVER_CPU"])
    if cpu not in os.sched_getaffinity(0):
        raise ValueError("observer needs a separate allocated CPU")
    job = subprocess.Popen(sys.argv[2:])
    os.sched_setaffinity(0, {cpu})
    proc = Path("/proc") / str(job.pid)
    with out.open("x", buffering=1) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["seq", "prior_before", "prior_after", "before", "after", "samples"]
        )
        prev = None
        last = 0
        count = 0
        fd = None
        try:
            fd = os.open(proc / "sched", os.O_RDONLY)
            while job.poll() is None:
                begin = C()
                data = os.pread(fd, 8192, 0)
                end = C()
                m = SCAN.search(data)
                if m is None:
                    if not data:
                        break
                    time.sleep(0.00005)
                    continue
                seq = int(m[1])
                count += 1
                if prev is None or seq != prev[0]:
                    writer.writerow(
                        [seq, *(prev[1:] if prev else (begin, end)), begin, end, count]
                    )
                    count = 0
                    last = begin
                prev = (seq, begin, end)
                if not 990_000_000 < end - last < 1_020_000_000:
                    time.sleep(0.00003)
        except (ProcessLookupError, FileNotFoundError):
            pass
        finally:
            if fd is not None:
                os.close(fd)
    return job.wait()


if __name__ == "__main__":
    sys.exit(main())
