# Running hardware timing and latency diagnostics

## Check the archived measurements

Run from `challenges/network_rtt/measurements` with Python 3.10 or later.

```sh
python3 tables.py
python3 tables.py --check
make check
```

The tables require only the standard library. The binary fixture tests and the reducer for new trials require NumPy. Without it, the fixture tests are skipped. The [tests](test_rows.py) cover exact ranks, missing or unordered timestamps, block boundaries, excluded warmup, truncated polling logs and out-of-window controls.

The release contains no recorded clock origins. The [protocol](results/protocol.json) and [job index](results/jobs.csv) give the workload, public job labels, plan names, rate parameter, original measurement script digests, warmup and available version and power information. Blank fields mean unavailable or inapplicable. The job labels replace deployment identifiers. Commands below describe the portable launcher. Historical attempts, including failed integrity checks, remain separate from any new output.

| Row files in [results](results/) | What can be recomputed |
|---|---|
| `pairs.csv`, `pair_blocks.csv`, `nic-*.csv`, `send-*.csv` | Exact integer-nanosecond histograms by job, pooled ranks, threshold counts, maxima and range of block medians. Startup statistics include the discarded exchanges. |
| `copies.csv`, `copy_blocks.csv`, `stages.csv`, `copy_maxima.csv` | Transfer rates from total completed payload bytes divided by summed block durations, block ranges, pooled endpoints, the stage timings of each full-run maximum and the earlier gap classification. |
| `workers.csv`, `matched.csv`, `worker_live.csv`, `historical.csv` | Predicted windows relative to the first prediction, shifted controls, CPU-only comparisons, live placement and the attribution of late first attempts. In the historical rows, n counts only first attempts above the threshold. |
| `affinity.csv`, `mask.csv`, `policy.csv` | Sparse service and polling gaps, fixed versus movable thread and CPU memory-policy comparisons. The repeated legs a and b identify placements only within this series. |
| `scan.csv`, `scan_blocks.csv`, `overlap.csv`, `early.csv` | Poll gaps overlapping each scan bracket or shifted bracket, and long calls where the observer saw all words early. Zero means no matching gap. A blank shift falls outside the observation interval. |
| `settings.csv`, `setting_blocks.csv` | Within-flow polling and placement comparisons. A block starts with additional discarded transitions. |
| `chain.csv`, `chain_work.csv` | Individual host intervals, sampled CUDA intervals, event-free ranks and inference cycles per elapsed time. |
| `rc.csv`, `rc_slow.csv`, `integrity.csv` | Local RC trial statistics, every above-threshold witness interval with available observer evidence and the outcome of each memory check. |

The script checks counts, maxima and exceedances across blocks. A pooled percentile cannot be recovered by averaging block percentiles. Where individual durations or histograms are absent, we retain the pooled order statistics calculated on the original records. The reducer was checked against those records before export.

## Run new experiments

Use Linux on little-endian x86-64 with a C++17 compiler, pthreads, AES instructions and libsodium. See the [common setup](../RUNNING.md) for GPU dependencies, CPU allocation, offline model cache and witness transport. Run inside the approved allocation with one scheduled job per GPU. Keep model preparation outside the timed interval. For new or modified kernels run a reduced validation under Compute Sanitizer before a full trial. Stop on a GPU fault.

Set `POE_SCRATCH` to an existing private directory. Each launcher invocation needs a fresh label. Keep the resulting directory private. It contains original clocks, local configuration, software versions and possibly CPU assignments. Commands below are alternatives. Choose a matching witness binary for each.

```sh
make cpu
python3 launch.py cpu smoke local_check
python3 reduce.py "$POE_SCRATCH/local_check" "$POE_SCRATCH/local_rows"
```

The smoke check uses loopback, CPU reference data and a single listener. The original [dual-reader smoke check](../RUNNING.md) covers the concurrent case. To examine candidate CPUs concurrently, run `python3 check_cores.py --seconds 32 "$CPU_A" "$CPU_B"` with two distinct allocated cores and numactl available. The tool pins one spinning thread per candidate and records time gaps and scheduler waits. The worker's location and period can change. Select placements using current observations.

To compare a recurring polling pause with local worker runtime, save a CPU probe with `--save` and select a long gap from that job. Set `POE_OBSERVER_CPU` to another allocated CPU and use the gap's monotonic `begin_ns` from the same boot.

```sh
python3 worker_windows.py "$GAP_START_NS" "$CPU_A" "$CPU_B" --period-ms 10240 \
    --out "$POE_SCRATCH/worker_windows.csv"
```

This optional survey needs readable Linux worker scheduling counters. It reports aggregate CPU time by window on the selected CPUs. The historical survey covered the host. A missing candidate on the selected cores leaves open whether the work moved elsewhere.

### Two-server UDP

Build the designated witness on the CPU host and point `POE_WITNESS_BIN` to its absolute path there. The launcher runs on the responder. Configure `POE_WITNESS_SSH`, `POE_WITNESS_IP`, `POE_RESPONDER_IP`, `POE_WITNESS_CPUS` and `POE_RESPONDER_CPUS` per the [common setup](../RUNNING.md). The CPU lists contain three witness cores and two responder cores. The single-reader tests take the first core on each side and optionally use the second for placement. Memory binding is inherited locally. Set `POE_WITNESS_NUMA` for witness memory binding.

| Mode | Build on witness, relative to this directory | Responder build | Schedules |
|---|---|---|---|
| cpu | `make build/single_witness` | `make cpu` | control |
| nic, nic-gpu | `make build/nic_witness` | `make udp` | pilot, dense, sparse |
| pcie | `make -C .. build/witness` | `make udp` | pilot, full, paced, sparse |
| scan | `make -C .. build/witness` | `make udp` | blocking, original |
| settings | `make build/single_witness` | `make udp` | sparse, sparse-b, polling, stress |
| one_round | `make build/single_witness` | `make chain` | pilot, idle, qwen, prepared |

For GPU jobs provide `POE_JOB_ID` or `SLURM_JOB_ID` and one visible GPU. Set `POE_POWER_LIMIT_W` if known. Loaded jobs need `POE_LOAD_CPUS`, `POE_MODEL_CACHE` and the offline Qwen workload. For GPU jobs without inference set `POE_GPU_MODEL` and `POE_CUDA_VERSION` for provenance. Use distinct allocated physical cores. The defaults target the H100 instruction sets. Override `ARCH`, `CHAIN_ARCH`, `CUDA`, `SODIUM` or `VERBS` for the installed tools. The chain uses the [same kernel header](../../lane_chain/lane_chain_kernels.cuh) as the repository's lane-chain experiment.

The NIC modes require hardware TX and RX timestamping already enabled on the witness interface. They select only the raw hardware slot, match TX identifiers and validate strictly ordered serial pairs, including warmup. There is no software fallback. Use the plain witness for PCIe and scan trials. It logs software timestamps at both endpoints. Successful trials require all replies to authenticate and match the expected bytes.

```sh
python3 launch.py nic dense listener_dense
python3 reduce.py "$POE_SCRATCH/listener_dense" "$POE_SCRATCH/listener_rows"
python3 launch.py nic-gpu sparse gpu_sparse
python3 launch.py pcie full copy_trial
python3 launch.py settings sparse-b placement_trial
python3 launch.py one_round prepared chain_trial
```

- **Copies.** Provide `POE_H2D_CPU` and `POE_D2H_CPU` for the copy threads. The [interposer](src/copies.cpp) switches load during a discarded transition. Each stream has independent buffers. Byte totals count completions between the last excluded and last measured responder send in a block.
- **Settings.** For the nearby-core comparisons choose the second CPU on each end on the same last-level cache as the flow's incoming CPU, on a separate physical core. Check the process diagnostics after the run. Placement can change with the flow. The masks in [settings.hpp](src/settings.hpp) combine skipping responder stamps (1), a utilization floor (8), nearby placement (64) and blocking receive budgets of 2 ms (512), 25 µs (1024) or 20 ms (2048). The jobs named sparse here use a different rate from the NIC sparse jobs.
- **Lane chain.** The prepared job holds off measured requests after warmup. Ordinary jobs separately mark one CUDA-event sample per group of six requests. All replies are replayed from the same synthetic initialization. The historical full-chain comparison is supplied as rows. Its original transport and final hash are outside this launcher.
- **Memory policy.** Repeat `python3 launch.py cpu control LABEL` with a new label using default placement, then local `numactl --membind`, then binding with `--balancing` if supported. The portable control measures packet intervals. The historical per-iteration counters and worker matching were separate diagnostics.

### Observe scans

Use a separate allocated CPU in `POE_OBSERVER_CPU`. The [observer](observe.py) reads the child process's NUMA scan sequence from Linux scheduler counters. This field is kernel dependent. The optional `POE_TAP_CPU` enables a read-only observer of the GPU mailbox on another core. Both physical comparisons used the tap. For loopback add `--loopback` to the launch command and select all witness and responder CPUs locally. Loopback uses the parent directory's ordinary witness.

```sh
mkdir -m 700 "$POE_SCRATCH/counters"
python3 observe.py "$POE_SCRATCH/counters" python3 launch.py scan blocking scan_test
python3 reduce.py --scans "$POE_SCRATCH/counters/scans.csv" \
    "$POE_SCRATCH/scan_test" "$POE_SCRATCH/scan_rows"
```

Use a new label and counter directory for the original wait policy. The observer brackets each change between the start of the prior counter read and the end of the first new one. Counters are process-wide. Loopback uses the original filter on gaps associated with measured blocks. Physical runs count gaps throughout the interval, including those between requests.

### Local adapter experiments

These use only a local, approved RoCE device. The UDP studies require no RDMA access. The local tests need rdma-core development headers and libraries, CUDA and a compatible adapter. The SEND path also uses mlx5 direct verbs and timestamped completion queues. Build with `make rdma`. Use a separate CPU for `POE_HELPER_CPU`.

- **send** takes one local CPU in `POE_WITNESS_CPUS` and the local RoCE IPv4 address in `POE_RESPONDER_IP`. Use `python3 launch.py send tiny send_check`. Other schedules are wrap, defer, dense and sparse. The first three use no inference. The driver preconditions are checked at setup. The launcher uses the CPU doorbell helper throughout.
- **rc** takes `POE_RDMA_DEVICE` and `POE_GID_INDEX` for an authorized RoCE v2 GID on port 1. Run `python3 launch.py rc pilot rc_check` or use dense. Set `POE_TAP_CPU` to observe publication. The release captures the per-call scheduler counters directly. The original external scheduler trace remains represented by its measured wait durations.
- **Integrity.** The [probe](src/roce/probe.cpp) uses the same local GID selection and scratch memory in one process. Run the pinned-host control with `build/probe host write default ptr` in the allocated job. The operations are write, read, recv and send. The device variant selects gpu, sync or default, and zero or ptr address mode. Only use direct device mappings on a supported configuration. Stop on a GPU fault or a data mismatch. The independent perftest comparison is recorded as outcomes only.

## Packaging

Keep the whole [RTT directory](../README.md) together for the reports and shared table checks. The live lane-chain probe also needs the sibling kernel header. From the repository root a source-only archive can be made with the following command.

```sh
git archive --format=tar.gz --output="$POE_SCRATCH/rtt.tar.gz" HEAD -- \
    LICENSE LICENSE-CC-BY-4.0.md challenges/network_rtt \
    challenges/lane_chain/lane_chain_kernels.cuh
```
