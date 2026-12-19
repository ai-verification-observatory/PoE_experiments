# What can one RoCE adapter measure?

**The NIC timestamped the reply even when the witness deferred polling.** The SEND path needed a CPU helper. A separate [process-stop test](../direct/README.md) used a reliable connection and a passive responder.

[Hardware RTT](../README.md) · [Source](../measurements/src/roce/) · [Rows](../measurements/results/pairs.csv) · [Run the experiment](../measurements/RUNNING.md#local-adapter-experiments)

Times are **µs** unless marked otherwise. Run `python3 tables.py --check` from the [RTT directory](../README.md) to verify the tables.

## One SEND in each direction on one adapter

Both endpoints used the **same adapter**. The GPU polled a RoCE unreliable-datagram queue, checked the request, read device data, prepared the reply and advanced the queue. Messages and queues used pinned host memory. A CPU helper rang the NIC doorbell. The interval runs between the witness's send and receive **completion timestamps**. It differs from UDP wire timing. No two-host RoCE RTT or helper-free GPU send was measured.

<!-- send -->

The delayed-poll control slept for 2 ms before collecting completions. All jobs used a CPU helper for the outgoing doorbell.

| Job | Measured | Blocks | Median [range] | p99 | Maximum | >100 µs | Shortest gap to next send |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| send-wrap | 70,000 | 1 | 25.646 | 26.758 | 62.078 | 0 | 3.078 |
| send-defer | 256 | 1 | 25.730 | 26.658 | 29.426 | 0 | 2,015.358 |
| send-dense | 1,000,000 | 1 | 32.042 | 60.214 | 352.514 | 125 | 3.010 |
| send-sparse | 96 | 1 | 34.814 | — | 60.538 | 0 | 13,955.910 |

<!-- /send -->

The wrap and defer controls used no inference. Dense and sparse jobs ran inference. Delaying witness polling let the NIC timestamp the reply while the application slept. The short completion interval says nothing about when the witness finished verification.

## When the witness itself paused

The [earlier reliable-connection design](../direct/README.md#what-kept-running) needed multiple writes and reads per challenge. Here the witness CPU timed all those steps. The GPU interval runs from observing the challenge through publishing the answer. An observer on a different CPU provided an upper bound on when the answer was already visible. The final columns all refer to the request at the maximum.

<!-- rc -->

| Job | Measured | Median | p99 | Max | Request at max | GPU interval | Visible by | Witness wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rc-observed | 1,000,000 | 22.370 | 44.631 | 763.647 | 346025 | 11.264 | — | 0.0 |
| rc-tapped | 1,000,000 | 22.670 | 45.330 | 220.632 | 231696 | 27.584 | 37.290 | 164.73 |
| rc-confirm | 1,000,000 | 22.671 | 44.531 | 105.161 | 462043 | 28.768 | 38.441 | 0.0 |

<!-- /rc -->

In **rc-tapped**, the witness was waiting to run after the answer became visible. The larger **rc-observed** maximum had no recorded overlapping scheduler wait. Its cause is still open. The [observed job](../measurements/results/rc_slow.csv) used external counters. The other jobs also recorded per-request counters and watched the mailbox. The controls differ, so their maxima cannot establish an optimization.

## Did the transfer actually change memory?

An [early DMA-BUF check](../direct/results/checks.csv) found a mismatch after a completed write. The [local integrity test](../measurements/src/roce/probe.cpp) compared the destination bytes with a known pattern and checked an independently initialized source. Board labels distinguish devices only within this test. The [status column](../measurements/results/integrity.csv) gives the process exit code. The error pairs are verbs completion status and vendor error.

<!-- integrity -->

| Test | Board | Exit | Observed |
| --- | ---: | ---: | ---: |
| original | A | 1 | original mismatch |
| host_write | A | 0 | correct |
| gpu_write | A | 1 | unchanged |
| host_read | A | 0 | correct |
| gpu_read | A | 1 | error 11/137 |
| host_recv | A | 0 | correct |
| gpu_recv | A | 1 | unchanged |
| host_send | A | 0 | correct |
| gpu_send | A | 1 | error 4/81 |
| sync_write | A | 1 | unchanged |
| base_write | A | 1 | unchanged |
| other_write | B | 1 | unchanged |
| other_read | B | 1 | error 11/137 |
| sync_read | A | 1 | error 11/137 |
| base_read | A | 75 | idle guard skipped |
| base_read_retry | A | 1 | error 11/137 |
| independent_host | A | 0 | 8 reads completed |
| independent_gpu | A | 1 | first read failed 11/137 |

<!-- /integrity -->

The pinned host controls worked. Some device-memory writes and receives completed while leaving the target unchanged. Reads and sends also encountered errors. A local CUDA copy check passed. The independent read check used upstream perftest. The skipped case is retained separately from its completed retry. The tests do not establish which driver or mapping component caused the failure. The working protocols used host memory for message exchange.
