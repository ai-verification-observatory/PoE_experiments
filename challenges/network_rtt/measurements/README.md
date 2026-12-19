# Hardware timing and latency diagnostics

[Read the two-server hardware RTT results](../README.md) · [Run the experiments](RUNNING.md) · [Find the row files](RUNNING.md#check-the-archived-measurements)

Use `python3 tables.py --check` here to validate the following reports. The [launcher](launch.py) selects a plan. The [reducer](reduce.py) converts new private measurements into summaries in a fresh directory.

| Result | Launcher mode | Implementation |
|---|---|---|
| [Witness NIC timestamps](../README.md#what-the-witness-nic-measured) | `nic`, `nic-gpu` | [Witness and listeners](../src/dual.cpp), [GPU-controlled UDP](../direct/udp.cpp) |
| [Competing transfers](../reports/pcie.md) | `pcie` | [Copy streams](src/copies.cpp) |
| [CPU stalls and NUMA scans](../reports/stalls.md) | `cpu`, `scan` | [Worker windows](worker_windows.py), [scan observer](observe.py), [mailbox observer](src/watch.cu) |
| [Socket settings](../reports/stalls.md#which-socket-settings-were-worth-keeping) | `settings` | [Single listener](src/single.cpp), [settings](src/settings.hpp) |
| [One lane-chain round](../reports/chain.md) | `one_round` | [CUDA probe](src/one_round.cu) |
| [Local RoCE](../reports/roce.md) | `send`, `rc`, standalone integrity check | [Queue and memory tests](src/roce/) |

## Differences from the measured code

- The release reuses the [portable controller](../run.py), [inference workload](../workload.py) and [frame implementation](../direct/frame.cuh). CPU assignments, addresses, memory policy and hardware selection are supplied at run time. The original launchers staged executables and observed host-specific worker placement.
- The hardware witness retains only raw NIC pairs in its private trace. The released [histograms](results/nic-dense.csv) retain exact integer durations and counts, without packet chronology. Other studies use block statistics, selected events and individual challenge durations. Absolute timestamps, raw logs, device identifiers, model paths and launcher environment are excluded.
- The portable single-reader program combines the settings and lane-chain paths. It takes an explicit nearby CPU. Original placement depended on the measured receive flow. The released prepared mode pauses after warmup under continuous inference. The archived prepared run also isolated initialization from model work and delayed replay until after the final control.
- The local RC and integrity tests share queue setup. The [portable worker survey](worker_windows.py) observes selected CPUs. The full survey and external scheduler sampling are preserved as reduced rows. Timing windows and placements were specific to those runs. [Running and checking the experiments](RUNNING.md) describes the portable diagnostics and remaining differences.
- The release keeps the settings combinations and lane-chain entry points used by the launcher. It omits unused socket switches and trace exports. SEND always uses the measured CPU helper. The [failed GPU doorbell mapping](../direct/results/checks.csv) remains in the record.
