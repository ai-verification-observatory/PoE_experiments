# Can a GPU answer while its host process is stopped?

**Yes, on a single RoCE adapter.** The CPU witness kept receiving correct, authenticated GPU replies while every thread of the responder process was stopped. The NIC and GPU exchanged messages through a pinned host buffer. The witness still used a CPU. A two-host RoCE measurement remains open.

Across two hosts, the GPU also controlled a Linux UDP socket. A kernel thread still handled network I/O, and this route had higher median and tail latency than the [earlier CPU listeners](../reports/listeners.md). The [hardware-timed UDP comparison](../README.md) measures arrival at the witness NIC.

## What the times mean

All durations are **µs** and include the GPU work. A witness issues a fresh challenge only after verifying the previous reply. The workloads use synthetic data. They measure the cost of this protocol and do not establish that a prover holds the model in memory.

| Interval | Start and end |
|---|---|
| UDP witness | Linux software TX to software RX on the witness, before reply pickup |
| UDP verified | Witness immediately before sealing the request through authentication and checking returned data |
| RC witness | Before posting the first write through completion of the full reply read, including the witness's ready-flag polls |
| GPU answer | GPU observation of a completed receive or a new sequence through authentication, data access, reply construction and a system fence |
| GPU publish | Same GPU start through posting the ready sequence on RC or observing send completion on UDP |
| Stopped | RC witness intervals entirely inside the confirmed process stop |

Each interval uses a single clock. GPU publish includes GPU answer. Each row has its own distribution, so the maxima can belong to different requests. The brackets show the range of consecutive block medians within a trial. Quantiles use nearest ranks. The sparse samples are too small to characterize the tail.

## Measurements

<!-- direct -->

**The witness verified 28,543 replies during a 2.000134 s stop of all 4 responder threads.** Requests 27,438–55,980 began and ended inside the confirmed interval. Both processes used the same adapter. The GPU ran without added inference load.

![Witness completions and p99 around the responder process stop](pause.png)

### Local process stop

| Trial and interval | Replies | Median [block range] | p99 | Max | >100 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| control · witness | 100,000 | 19.311 [19.281–19.321] | 21.500 | 85.851 | 0 |
| pause · witness | 150,000 | 19.590 [19.561–19.600] | 22.270 | 86.151 | 0 |
| pause · stopped | 28,543 | 19.590 | 21.901 | 74.710 | 0 |

### During inference

Trials used an H100 NVL serving Qwen3-4B BF16. The listener rows are earlier two-host UDP measurements with both backups active. Only the UDP witness rows measure a two-host RTT.

**Dense** · 40 blocks of 25,000 · exponential waits with mean 50.0 µs after each reply.

| Trial and interval | Replies | Median [block range] | p99 | Max | >100 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| UDP listeners · witness | 1,000,000 | 17.630 [17.500–17.710] | 23.520 | 194.771 | 6 |
| udp-dense · witness | 1,000,000 | 42.580 [42.420–42.721] | 75.031 | 682.274 | 4,317 |
| udp-dense · verified | 1,000,000 | 48.170 [48.001–48.320] | 80.780 | 687.894 | 4,441 |
| udp-dense · answer | 1,000,000 | 13.536 [13.504–13.568] | 35.264 | 61.632 | 0 |
| udp-dense · publish | 1,000,000 | 24.480 [24.448–24.576] | 51.392 | 272.160 | 34 |
| rc-dense · witness | 1,000,000 | 22.370 [22.211–24.191] | 44.440 | 287.533 | 32 |
| rc-dense · answer | 1,000,000 | 10.848 [10.816–10.912] | 28.864 | 54.080 | 0 |
| rc-dense · publish | 1,000,000 | 12.672 [12.640–12.736] | 32.160 | 59.200 | 0 |

**Sparse** · 4 blocks of 24 · exponential waits with mean 333,333.3 µs after each reply.

| Trial and interval | Replies | Median [block range] | p99 | Max | >100 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| UDP listeners · witness | 96 | 54.730 [54.320–56.020] | — | 70.761 | 0 |
| udp-sparse · witness | 96 | 135.231 [134.121–136.131] | — | 164.281 | 88 |
| udp-sparse · verified | 96 | 192.101 [190.851–193.691] | — | 220.732 | 95 |
| udp-sparse · answer | 96 | 14.208 [14.016–14.752] | — | 43.936 | 0 |
| udp-sparse · publish | 96 | 41.376 [40.224–41.824] | — | 75.264 | 0 |
| rc-sparse · witness | 96 | 33.521 [33.260–33.661] | — | 75.061 | 0 |
| rc-sparse · answer | 96 | 12.096 [11.936–12.384] | — | 40.864 | 0 |
| rc-sparse · publish | 96 | 14.048 [13.824–14.272] | — | 45.696 | 0 |

### Protocol and checks

The witness sends 40 bytes. The GPU reads 32 bytes from a synthetic 1 GiB allocation and returns 72 bytes. We exclude 128 warmups per run and the first 16 requests of each UDP block.

The frame test verified 4,096 replies against libsodium and rejected 4,096 altered, replayed or wrong-key requests.

| Check | Outcome |
| --- | ---: |
| Two-host RoCE | The CPU witness found no usable RoCE v2 endpoint for the selected interface and exited with status 77 before launching the responder. |
| Ethernet packet queue | The driver denied queue creation. |
| NIC doorbell | Allocation succeeded. CUDA denied the GPU mapping. |
| UDP startup | Two early launches timed out before the first reply. Later runs waited for Linux to consume the first receive submission. |

<!-- /direct -->

## What kept running

**Reliable connection (RC) over RoCE.** The witness writes an authenticated request and then its sequence on the same connection. It waits for each completion. A persistent CUDA warp polls the mapped buffer, checks the sequence and authentication tag, reads nonce-selected bytes from device memory and seals the reply under a separate key. After fencing the writes it publishes the response sequence. The witness polls that flag with RDMA reads, fetches the reply and verifies the tag, nonce and exact bytes.

In the split-process control and pause trials, the GPU process sets up a passive endpoint and waits for the CUDA kernel. The launcher sends `SIGSTOP` only to its own local responder child. It checks every thread's stopped state through procfs at both ends of a monotonic interval before sending `SIGCONT`. Only these local processes share the clock used to select the stopped sample. The chart bins replies by completion time and omits the final partial bin. The headline also checks each start time.

In the loaded RC trials, a CPU witness and a passive endpoint use separate protection domains on the same NIC in the inference process. The application does no per-request work on the passive side. The host buffer holds messages only. The requested data stay in device memory. The [device-memory integrity checks](../reports/roce.md#did-the-transfer-actually-change-memory) explain why the experiments used host buffers.

**GPU-controlled UDP.** The host sets up a connected socket and predefines receives and sends in an `io_uring` queue. The GPU advances the submission tail and consumes completions. Linux polls the queue with `SQPOLL` and runs the socket stack. The application thread checks startup and waits for the GPU. A send completion is a local event and says nothing about when the witness receives the reply.

**Limitations.** The trials ran separately, without randomized interleaving between transports. The block ranges describe variation within each run. They do not measure repeatability across jobs. The earlier listener comparison uses the [ordinary placement](../results/baseline/) and [sparse](../results/sparse/) rows. Inference ran continuously during the loaded trials. The scheduler IDs and power cap were not recorded. The fixed-size AES-GCM code uses data-dependent lookup tables and is for benchmark interoperability only.

## Running it

Run from this directory. The standard library suffices for the published tables. Regenerating the figure also needs Matplotlib.

```sh
python3 tables.py
python3 tables.py --check
python3 pause_plot.py
```

For live trials, follow the [parent build, allocation, model cache and SSH instructions](../RUNNING.md). Use a scheduled job with a single GPU visible, one job per GPU. Set `POE_SCRATCH`, `POE_RESPONDER_IP`, `POE_JOB_ID` or the scheduler equivalent, and `POE_POWER_LIMIT_W` if known. For runs without inference, supply `POE_GPU_MODEL` and `POE_CUDA_VERSION` for the private run record. For loaded runs set the model cache and separate `POE_LOAD_CPUS`. Each command below takes a fresh output label.

Build the required targets with the CUDA compiler on the search path. Set `CUDA` for a nonstandard toolkit prefix, `ARCH` for the GPU target, and `VERBS` for a prefix containing the libibverbs development headers. The RC cases need user access to an active RoCE v2 endpoint on the first adapter port with a matching IPv4 address. The UDP case needs Linux headers and a kernel supporting `SQPOLL`, `NO_MMAP` and `NO_SQARRAY` with user-allocated queues. Allow sufficient locked memory for the mapped buffers.

```sh
make rc                 # Or make udp for the socket path alone
compute-sanitizer --error-exitcode 1 ./build/test_frames
```

Run a reduced pilot under Compute Sanitizer before timing a changed kernel. Stop on any GPU fault. The pilot has no inference load. The local process stop applies only to the split layout.

| Mode | CPU placement and witness |
|---|---|
| `split` | Set `POE_RESPONDER_CPUS` and `POE_WITNESS_CPUS` to distinct single local CPUs. The controller starts both executables. |
| `local` | Set `POE_RESPONDER_CPUS` to a single local CPU for the active RC witness. |
| `udp` | Use the parent two-host variables and its CPU-only `build/witness` on the peer. The responder CPU list gives the control CPU then the kernel polling CPU. |
| `remote` | Use the split CPU list sizes on separate hosts. Set the parent SSH and interface variables. Build `make build/rc_witness` in this directory on the witness and point `POE_WITNESS_BIN` to that executable. Both hosts need compatible RoCE endpoints. This path remains unmeasured. |

```sh
# Adjust the environment for each mode as described above.
compute-sanitizer --target-processes all --error-exitcode 1 python3 trial.py split pilot split_check
python3 trial.py split control split_control
python3 trial.py split pause split_pause

compute-sanitizer --error-exitcode 1 python3 trial.py local pilot rc_check
python3 trial.py local million rc_dense
python3 trial.py local sparse rc_sparse

make udp
compute-sanitizer --error-exitcode 1 python3 trial.py udp pilot udp_check
python3 trial.py udp million udp_dense
python3 trial.py udp sparse udp_sparse

# Optional, when a second RoCE endpoint is available
python3 trial.py remote pilot rc_remote

python3 tables.py --trial "$POE_SCRATCH/split_pause/summary"
python3 reduce_trial.py "$POE_SCRATCH/split_pause" "$POE_SCRATCH/recomputed"
diff -r "$POE_SCRATCH/split_pause/summary" "$POE_SCRATCH/recomputed"
```

## Files

- [trial.py](trial.py) launches the selected transport. It shares the [witness controller](../run.py) and [inference workload](../workload.py) with the listener experiment.
- [gpu.cu](gpu.cu), [gpu.hpp](gpu.hpp), [frame.cuh](frame.cuh) and [test.cpp](test.cpp) implement the persistent responder and the libsodium interoperability test.
- [verbs.hpp](verbs.hpp), [pair.cpp](pair.cpp) and [local.cpp](local.cpp) implement the RC endpoint, split executables and in-process control. [udp.cpp](udp.cpp) implements the socket path.
- [reduce_trial.py](reduce_trial.py) checks raw records, removes warmups and exports exact duration counts in integer nanoseconds plus block summaries. Keep the binary records, clock readings, CPU placement and private run metadata outside the repository.
- [results](results/) contains the anonymous plans, distributions, block medians, stop interval relative to the first measured request, [prerequisite checks](results/checks.csv) and [provenance](results/protocol.json). Job IDs are public trial aliases. Commands use those aliases and hashes refer to the measured launchers. [tables.py](tables.py) validates the rows and rebuilds the measurements above. [pause_plot.py](pause_plot.py) draws the figure from aggregate bins.

## Differences from the measured code

The release combines launchers, uses environment variables for placement and addresses, and starts prebuilt witnesses. It shares the parent experiment's portable witness and model workload. The shared RC loop now selects the local interface by address in both layouts, checks completion opcodes and draws waits individually. The measured in-process variant used a fixed device selection and precomputed waits. The release includes the working host-buffer paths and records the unsuccessful setup checks separately. It omits the failed device-memory prototype, local diagnostics, early UDP startup variants and untimed setup logs. The recorded timings predate these packaging changes.
