# CPU-to-GPU round trips with concurrent UDP listeners

**Can an extra CPU reader prevent millisecond delays when a listener loses its CPU?** Under deliberate CPU contention, a second reader on the responder covered every measured request that arrived well inside a long primary polling gap. A second reader on the witness covered the same situation for replies. The distinction matters for a proof-of-exhaustion deadline.

- **For network RTT**, the witness uses Linux software timestamps. A late pickup on the responder extends the measured round trip.
- **For a verified answer**, the witness must also collect, authenticate and check the reply. A reply can sit in the receive queue long after the timestamp that ends RTT.
- **After dequeue**, the other reader cannot recover the packet. One pilot transaction took over a millisecond to verify even though both backups were active.

The **witness** ran on CPU only. The **responder** fetched nonce-selected bytes from a GPU while the same GPU ran continuous inference. The synthetic read measures transport, dispatch and scheduling with a small GPU operation. A full memory challenge would add different computational costs. These timings alone cannot establish that a prover holds the model in memory.

[Hardware RTT](../README.md) · [CPU stalls and settings](stalls.md) · [Run the comparison](../RUNNING.md)

## Reading the measurements

Times are in **µs**. Counts in the final columns are strict exceedances. The first listener count is on the witness and the second on the responder. The median is pooled across all requests in a configuration. Brackets give the minimum and maximum of its individual block medians. Quantiles use nearest ranks. A dash marks an omitted quantile for the small sparse sample.

| Metric | Interval |
|---|---|
| RTT | Request software TX to reply software RX, both on the witness |
| Verified | Before request encryption through successful authentication, nonce and byte checks on the witness |
| Adjusted RTT | RTT minus the entire responder GPU call, packet by packet |
| Adjusted responder time | Request software RX to reply software TX on the responder, minus that same call |
| Pickup | From the local software RX stamp to the first clock reading after the socket read |

The GPU call includes submission, waiting for the bytes and any host preemption during that interval. Subtracting it can remove scheduling delays as well as GPU work. A different packet can have the largest adjusted RTT. All durations use same-host differences.

## Results

<!-- listeners -->

The Qwen3-4B BF16 workload ran batches of 4 sequences, each with a 256-token prefill and 16 greedy decode steps. The probe returned 32 bytes from a 1 GiB allocation.

Each run discarded 128 initial warmups and 16 more pings per block. The socket busy-poll budget was 25 µs.

### Ordinary placement

40 rounds × 25,000 pings per configuration (1,000,000 total per configuration), 50 µs mean wait.

| Witness / responder | Median RTT [range] | p99 RTT | Max RTT | Max RTT minus call | Max verified | RTT >1 ms | Verified >1 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / 1 | 18.410 [18.330–18.500] | 26.670 | 316.262 | 314.472 | 324.282 | 0 | 0 |
| 1 / 2 | 17.950 [17.900–18.000] | 23.861 | 273.971 | 271.432 | 2,507.709 | 0 | 1 |
| 2 / 1 | 18.230 [18.150–18.361] | 26.441 | 319.962 | 290.391 | 326.102 | 0 | 0 |
| 2 / 2 | 17.630 [17.500–17.710] | 23.520 | 194.771 | 118.801 | 234.811 | 0 | 0 |

Subtracting the complete GPU call separately from each observation gives the following times.

| Witness / responder | Median adjusted RTT [range] | p99 adjusted RTT | Max adjusted RTT | Max adjusted responder time |
| --- | ---: | ---: | ---: | ---: |
| 1 / 1 | 15.861 [15.790–15.941] | 23.230 | 314.472 | 298.592 |
| 1 / 2 | 15.300 [15.230–15.390] | 20.250 | 271.432 | 260.912 |
| 2 / 1 | 15.600 [15.540–15.721] | 23.050 | 290.391 | 276.492 |
| 2 / 2 | 15.030 [14.901–15.110] | 19.980 | 118.801 | 107.731 |

The slowest verification here included 2,486.379 µs from the start of encryption until the send call returned. Its RTT was 19.460 µs. The send interval overlaps RTT.

### Deliberate CPU contention

40 rounds × 25,000 pings per configuration (1,000,000 total per configuration), 50 µs mean wait.

| Witness / responder | Median RTT [range] | p99 RTT | Max RTT | Max RTT minus call | Max verified | RTT >1 ms | Verified >1 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / 1 | 22.391 [22.220–22.560] | 31.121 | 2,863.386 | 2,860.486 | 2,871.596 | 12 | 24 |
| 1 / 2 | 23.700 [23.650–23.840] | 33.111 | 230.001 | 227.501 | 2,578.335 | 0 | 9 |
| 2 / 1 | 22.741 [22.500–22.910] | 33.510 | 2,609.775 | 2,607.125 | 2,617.615 | 8 | 8 |
| 2 / 2 | 23.881 [23.810–24.040] | 35.000 | 648.563 | 645.943 | 656.613 | 0 | 0 |

The middle columns count packets arriving inside long primary polling gaps with both readers enabled. The last column counts late pickups across all configurations.

| Endpoint | Long gaps | Packets inside | Taken by backup | Pickup >1 ms |
| --- | ---: | ---: | ---: | ---: |
| responder | 48 | 402 | 402 | 20 |
| witness | 47 | 375 | 375 | 21 |

### Infrequent challenges

4 rounds × 24 pings per configuration (96 total per configuration), about 3 pings/s.

| Witness / responder | Median RTT [range] | p99 RTT | Max RTT | Max RTT minus call | Max verified | RTT >1 ms | Verified >1 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / 1 | 58.821 [57.821–60.450] | — | 70.111 | 66.491 | 153.341 | 0 | 0 |
| 1 / 2 | 55.300 [51.930–56.260] | — | 67.590 | 65.050 | 159.521 | 0 | 0 |
| 2 / 1 | 60.130 [57.861–61.770] | — | 108.560 | 103.320 | 180.391 | 0 | 0 |
| 2 / 2 | 54.730 [54.320–56.020] | — | 70.761 | 65.761 | 162.301 | 0 | 0 |

The sparse sample is too small to characterize the tail. No measured packets arrived clearly inside a long primary gap.

### A stall after pickup in the contention pilot

With both backups active in the pilot, one reply took 1,323.976 µs to verify despite a 23.740 µs RTT. The witness spent 1,293.236 µs after pickup.

<!-- /listeners -->

## How to interpret the comparison

Each round shuffled all listener configurations on the same connected UDP flow. The witness kept a single challenge outstanding, with no retries. After checking the reply and collecting timestamps it waited for an exponentially distributed interval before the next measured request. The accelerated schedule gives more chances to encounter a stall. Sparse requests can see different latency.

For ordinary placement the listeners ran on separate cores with local memory placement. In the contention run we chose primary CPUs that had recently seen recurring kernel work on each host. We left the backup on another CPU. The observed exposure and memory locality varied between runs. Compare listener configurations within a run. The observed maxima give no guarantee about future delays.

Each extra reader occupies a polling CPU. For consistent CPU occupancy a disabled reader kept spinning without reading the socket. Either active reader could handle the whole transaction on its side. A separate witness thread sent requests. The responder serialized access to a single GPU mailbox through the request sequence. Concurrent outstanding requests would need different coordination.

A long gap spans more than half a millisecond between checks of the primary loop. We exclude arrivals within five microseconds of either edge. A gap can contain application work, and multiple gaps can occur in one stall. A blocked single reader limits the arrival count because the witness is waiting for its reply. The coverage counts describe the packets that arrived during this schedule. They do not estimate a future failure probability or identify a particular kernel callback.

## Reproduce the results

Run from the [RTT directory](../README.md). The first command checks all reports. The second prints the full pilot comparison.

```sh
python3 tables.py --check
python3 tables.py --trial results/pilot
```

## Files

- [run.py](../run.py), [workload.py](../workload.py) and [src/](../src/) implement the controller, offline inference, UDP endpoints and CUDA probe.
- [summarize.py](../summarize.py) checks the timing records and writes the portable rows. [reports/listeners.py](listeners.py) reconstructs the statistics for the [table checker](../tables.py).
- [results/](../results/) contains the workload parameters and separate records for [ordinary placement](../results/baseline/), [contention](../results/contention/), [sparse requests](../results/sparse/) and the [pilot](../results/pilot/). Each directory includes the plan, exact integer-nanosecond histograms, round medians, primary gaps and timing components for late answers. The histograms preserve marginal distributions. They omit the order and pairing of ordinary packets.

## Differences from the measured code

The portable launcher takes host-specific choices at runtime and uses a prebuilt witness. The measured launcher staged its CPU executable and selected primary CPUs with a separate worker observer. The release leaves CPU placement to the operator and omits that observer. The controller's startup affinity, library paths and CPU-only check have been adapted for portability. The CUDA probe keeps the measured persistent mailbox path. Unused launch, copy and graph modes have been removed.

The release counts all qualifying primary gaps across each trial. The original diagnostic additionally filtered for predicted worker activity. The two approaches gave identical backup pickup counts in the contention run. The published rows contain elapsed times and aggregate counts. Raw traces, absolute times, deployment details and machine identifiers stay outside the release. The tables describe the original measurements. The portable launcher was checked on CPU loopback and the CUDA probe was compiled separately.
