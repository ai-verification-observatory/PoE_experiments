# Running the RTT experiments

Start with `python3 tables.py --check` here for an offline check of all [reports](README.md). For new measurements, use the common host setup below and the guide for the desired clock and responder.

| Experiment | Instructions |
|---|---|
| CPU loopback and parallel UDP listeners with software timestamps | [This guide](#cpu-loopback-check) |
| NIC hardware timestamps, PCIe traffic, socket settings and lane chain | [Two-server UDP](measurements/RUNNING.md#two-server-udp) |
| CPU pauses and memory placement | [Worker controls](measurements/RUNNING.md#run-new-experiments) and [NUMA scans](measurements/RUNNING.md#observe-scans) |
| GPU-controlled UDP and the local process-stop test | [GPU-controlled trials](direct/README.md#running-it) |
| Local SEND, witness timing and memory integrity | [Local adapter experiments](measurements/RUNNING.md#local-adapter-experiments) |

## Parallel UDP listeners

Run the commands from this directory. Use Python 3.10 or later. The offline tables use only the standard library. The live benchmark additionally needs Linux on little-endian x86-64, a C++17 compiler, pthreads, libsodium with AES-256-GCM support, NumPy on the controller, and access to thread affinity, scheduler counters and Linux socket timestamping. The benchmark sets a socket busy-poll budget on each host. It stops if required socket options fail.

## CPU loopback check

```sh
make check
```

This builds both CPU endpoints, checks all published RTT tables, runs the [offline tests](measurements/test_rows.py) and verifies real UDP replies and histograms over loopback. It uses five available logical CPUs and a temporary directory. No SSH login, GPU, model or external service is needed. Set `PYTHON` for Make if the Python with NumPy is outside the default environment. If necessary, override `SODIUM` with the linker flag for the installed libsodium runtime.

## Two hosts

Build the CPU executable with `make build/witness` on the witness. Build `make cpu` on the responder. The controller runs on the responder and starts the installed witness using an existing authenticated, noninteractive SSH connection. The SSH session carries setup data, fresh per-direction keys and the witness timing records. The UDP test uses ephemeral ports between the two supplied IPv4 addresses. Both machines need a route and permission for the return traffic.

Set these variables in the controller's environment. Keep the actual values outside the repository.

| Variable | Value |
|---|---|
| `POE_SCRATCH` | Existing private directory for new runs |
| `POE_WITNESS_SSH` | Configured SSH destination with a known host key and a clean, noninteractive shell |
| `POE_WITNESS_BIN` | Path to the built witness on the CPU host |
| `POE_WITNESS_IP`, `POE_RESPONDER_IP` | Local data interface addresses of the corresponding endpoints |
| `POE_WITNESS_CPUS` | Comma-separated primary, backup and sender CPU numbers on the witness |
| `POE_RESPONDER_CPUS` | Comma-separated primary and backup CPU numbers on the responder |
| `POE_WITNESS_NUMA` | Optional witness memory node if using `numactl` |

Choose distinct physical cores within each allocation. To match the ordinary placement, use CPUs local to the data interface and bind memory locally on both hosts. The responder inherits the controller's memory policy. To study preemption, repeat the same schedule with the primaries on cores that experience recurring pauses. The experiment observes gaps. It does not create periodic kernel work. Use the actual gap counts to check whether the intended exposure occurred.

First check the two-host setup with the CPU reference replacing the GPU read.

```sh
python3 run.py cpu transport_check
python3 tables.py --trial "$POE_SCRATCH/transport_check/summary"
```

## Busy GPU responder

Use a scheduled job with a single allocated GPU visible to the controller. Build with a CUDA toolkit supporting system-scope PTX operations and asynchronous allocation. The CUDA runtime must be on the library search path. The probe uses mapped host memory, a nonblocking CUDA stream and a persistent polling block. Inference uses separate CUDA graphs for prefill and greedy decoding.

Install CUDA-enabled PyTorch, Transformers with Qwen3 and `StaticCache` support, and the tokenizer dependencies in the controller's Python environment. Cache the Qwen3-4B model and tokenizer ahead of time. The workload runs offline and checks graph output against eager inference before starting the trial and after each phase.

| Additional variable | Value |
|---|---|
| `POE_JOB_ID` | Scheduled job identifier, or use the scheduler's `SLURM_JOB_ID` |
| `POE_POWER_LIMIT_W` | Power limit in watts for local provenance, if available |
| `POE_MODEL_CACHE` | Model hub cache containing the Qwen3-4B snapshots |
| `POE_MODEL_REVISION` | Snapshot directory name when the cache contains multiple revisions |
| `POE_LOAD_CPUS` | Separate comma-separated CPUs allocated for inference |

```sh
make gpu
python3 run.py pilot trial_pilot
python3 run.py million trial_ordinary
python3 run.py sparse trial_sparse
```

Run jobs individually. To repeat the contention comparison, change the CPU selections before running `python3 run.py million trial_contention`. The Make variable `ARCH` overrides native CUDA compilation when cross-compiling. For a changed kernel, run a reduced validation under Compute Sanitizer before collecting timings.

## Checking new results

Each label creates a fresh private directory under `POE_SCRATCH`. The controller saves its local metadata, binary records, inference cycle timings when applicable and a separate summary. The binary records include local clock values and CPU assignments. Keep the raw run directory private.

```sh
python3 tables.py --trial "$POE_SCRATCH/trial_ordinary/summary"
python3 summarize.py "$POE_SCRATCH/trial_ordinary" "$POE_SCRATCH/recomputed"
diff -r "$POE_SCRATCH/trial_ordinary/summary" "$POE_SCRATCH/recomputed"
```

The reducer checks packet order, timestamp coverage, single-request serialization, enabled listeners and inference overlap. It constructs the output fields explicitly. Within each host the median difference between adjacent realtime and monotonic readings maps a packet arrival to its polling gap. This estimate is used only for overlap counts.

| Summary file | Contents |
|---|---|
| `plan.json` | Rounds, block size, pacing, discarded requests, socket budget and inference flag |
| `timings.csv` | Exact counts at each duration by metric and by witness × responder listener counts |
| `rounds.csv` | Nearest-rank block medians, backup pickups and threshold exceedances |
| `gaps.csv` | Long primary gap durations and measured arrivals by listener count, sorted by role and duration |
| `slow.csv` | Timing components of every transaction whose verified time exceeded a millisecond |

The GPU call and request pickup are inside RTT. Reply pickup and verification are on the witness after its software receive stamp. The send call may overlap RTT, so the columns of `slow.csv` are not additive.
