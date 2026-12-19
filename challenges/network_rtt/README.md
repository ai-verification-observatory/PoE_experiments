# How long is a round trip to a busy GPU on another server?

**Concurrent CPU listeners feeding a persistent GPU kernel gave the shortest measured round trips**, both for occasional challenges and for a rapid sequence. The alternative let the GPU drive the UDP queue. Both paths fetched the requested bytes on the GPU while it ran inference.

## What the witness NIC measured

The witness CPU sent one authenticated challenge at a time and verified the reply. Its NIC used the same hardware clock for request transmission and reply arrival. **RTT includes both network traversals and all responder work**, including the GPU read. It excludes witness preparation, reply pickup and verification. The servers needed no clock synchronization.

- **Listeners** used two CPU readers on one UDP socket at each end. Either responder reader could submit the read and send the reply.
- **GPU queue** used a persistent GPU warp to submit and collect socket operations. A Linux kernel thread still handled network I/O.

Times are **µs**. Brackets give the range of block medians. Median and p99 use pooled nearest ranks. Each row links to its duration histogram.

<!-- nic -->

The witness sent a 40-byte request over 100 GbE and verified a 72-byte reply. Each challenge selected 32 bytes from a synthetic 1 GiB GPU allocation. The H100 NVL ran Qwen3-4B BF16 inference with 4 sequences, 256 prefill positions and 16 decode steps. The power limit recorded for these NIC runs was 400 W.

The dense schedule waited an average of 50 µs after a verified reply. Sparse runs targeted 3 challenges/s. Both excluded 128 initial exchanges and 16 transitions per block.

| Responder · schedule | Measured | Blocks | Median [range] | p99 | Maximum | >100 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Listeners · dense](measurements/results/nic-dense.csv) | 1,000,000 | 40 | 14.210 [14.186–14.298] | 19.646 | 124.258 | 5 |
| [GPU queue · dense](measurements/results/nic-gpu-dense.csv) | 1,000,000 | 40 | 38.850 [38.566–39.046] | 70.094 | 880.386 | 3,677 |
| [Listeners · sparse](measurements/results/nic-sparse.csv) | 96 | 4 | 43.642 [41.262–44.582] | — | 56.738 | 0 |
| [GPU queue · sparse](measurements/results/nic-gpu-sparse.csv) | 96 | 4 | 118.590 [116.614–119.218] | — | 148.618 | 84 |

<!-- /nic -->

For occasional challenges, the **sparse** rows give the more relevant medians. Those samples are too small to estimate p99. Dense runs give more chances to encounter interruptions and keep the system busier between challenges. The two paths ran in separate jobs. The largest warmed-up listener RTT remains unexplained. A witness CPU pause after reception cannot extend this interval.

### If the first challenge counts

<!-- starts -->

| Responder · schedule | Excluded | First request | Max excluded | Max including startup |
| --- | ---: | ---: | ---: | ---: |
| Listeners · dense | 768 | 2,842.842 | 2,842.842 | 2,842.842 |
| GPU queue · dense | 768 | 163.674 | 163.674 | 880.386 |
| Listeners · sparse | 192 | 2,165.126 | 2,165.126 | 2,165.126 |
| GPU queue · sparse | 192 | 158.758 | 158.758 | 158.758 |

<!-- /starts -->

The first listener request was slower than every warmed-up request in its run. A warmup policy changes the answer to “how slow was the worst reply?” None of these maxima bounds a future run.

The sparse listener launcher reported termination after recording completion. Independent checks confirmed all timestamp pairs, including warmup, and overlap with inference. The final process status remains unexplained.

## Which delay matters?

| Question | What the measurements show |
|---|---|
| [Can another listener cover a pause?](reports/listeners.md) | Under contention, a backup picked up queued packets while the primary lost its CPU. A pause after dequeue can still delay verification. |
| [Why did the responder stall?](reports/stalls.md) | Some recurring gaps coincided with kernel work or NUMA scans. The report separates these from socket tuning and unresolved cases. |
| [What if the PCIe link is busy?](reports/pcie.md) | Continuous copies raised typical latency. The slowest requests waited at different stages. |
| [What does a short lane chain cost?](reports/chain.md) | A single round without the final hash adds GPU work. Returning selected lane states cannot establish model residency. |
| [Can a GPU reply while its process is stopped?](direct/README.md) | Yes, using a local RoCE adapter and pinned host memory. The two-server GPU-controlled UDP path still needed the kernel. |
| [Can the NIC time a local RoCE exchange?](reports/roce.md) | The NIC timed SEND completions with a CPU helper. Separate checks found device-memory transfers that completed without changing the destination. |

The supporting UDP studies use **software timestamps** or application intervals. The RoCE studies used **one adapter**. Their times answer different questions. A two-server RoCE result remains open.

## Reproduce the results

From this directory, check every published RTT table with the Python standard library. Omit `--check` to print the tables.

```sh
python3 tables.py --check
```

- [Run a CPU loopback check or the listener experiment](RUNNING.md)
- [Run the hardware-timed comparison and diagnostics](measurements/RUNNING.md) · [Job index](measurements/results/jobs.csv) · [RTT and startup summaries](measurements/results/pairs.csv)
- [Run the GPU-controlled experiments](direct/README.md#running-it)

## Differences from the measured code

These are historical measurements of a synthetic probe. The public launchers take placement and device choices at runtime. The published rows omit absolute clocks and deployment identifiers. See the [listener](reports/listeners.md#differences-from-the-measured-code), [hardware timing and diagnostics](measurements/README.md#differences-from-the-measured-code) and [GPU-controlled](direct/README.md#differences-from-the-measured-code) notes for changes by experiment.
