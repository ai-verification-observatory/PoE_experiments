# GPU memory accounting during Qwen3-32B serving

## Live vLLM inference and replay

A fresh worker reproduced **all 1,502 witness replies, 5,742 step commitments and 3,478,176 token records**
from the four timed live runs. The [full study](coverage_lab/DEMO.md) describes the checks. The
[offline report](results/coverage_demo/report.html) lets you inspect individual challenges. Download the HTML
and open it locally if your browser shows the source.

Prefill and decode ran separately with FP8 weights and KV on one NVIDIA H100 NVL at 400 W (board c).
Each role used two interleaved pairs of stock and live runs. Throughput is forward tokens per serving second.
Changes relative to stock show the paired median [min, max]. The witness sent challenges at a mean rate of 4 Hz.

| Role | Throughput change | Replies | Wait to start, p99 / max | Full reply, p99 / max |
|---|---:|---:|---:|---:|
| Prefill | +4.45% [+4.23%, +4.67%] | 601 | 159.3 / 262.0 µs | 2.966 / 3.690 ms |
| Decode | −8.20% [−8.29%, −8.12%] | 901 | 150.8 / 293.2 µs | 2.359 / 2.639 ms |

The wait starts when the prover receives a challenge. Full reply time includes both local endpoints and
the GPU computation. The maxima describe the sample. See the [job IDs and rows](coverage_lab/DEMO.md#runs-and-source-records)
and [timing definitions](coverage_lab/DEMO.md#clocks-and-labels).

**What replay establishes.** The verifier reconstructed the declared worker's outputs and memory in plaintext.
None of the 48 complete decode sequences matched stock. A [control with the same attention settings](coverage_lab/DEMO.md#decode-controls)
reproduced every live token with accounting disabled. Output quality remains unmeasured. Both roles used prepared
host KV, with the witness on the same machine. The experiment leaves network handoff and zero-knowledge verification open.

Run the following command from `accounting_protocol/` with the [live dependencies](live/README.md#run-locally)
to check the public rows on CPU. Recomputing model outputs and challenge responses requires the private inputs.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=live:src python coverage_lab/demo_tables.py
```

| To investigate | Start here |
|---|---|
| Why some replies took longer | [Challenge timing and pause delays](answer_time/README.md) and [interactive reply and block timelines](results/answer_time/report.html) |
| Serving costs and the time spent hashing KV | [Measured intervals](coverage_lab/DEMO.md#where-the-time-went), [commitment timings](commit_time/README.md#timing-the-commitment-calls) and [record microbenchmarks](interrupt_lab/README.md#imported-and-new-records) |
| Where inference can pause | [Kernel trace](commit_time/README.md#every-serving-kernel), [interruption benchmarks](interrupt_lab/README.md) and [integrated schedule](coverage_lab/README.md) |
| How the worker evolved | [First live runs](live/README.md), [combined experiment](live/COMBINED.md) and [rare delays](tails/README.md) |
| How to check the results | [Verification procedure](coverage_lab/DEMO.md#how-verification-works) and [reproduction commands](coverage_lab/DEMO.md#reproducing-the-results) |

## Earlier emulation and vLLM traces

The remaining sections describe the original harness. Its estimates and scope apply to that experiment.

## Question
Can a prover that serves Qwen3-32B on one GPU give a verifiable account of all of that GPU's memory, under the seven
requirements of `REQUIREMENTS.md`? **R1** every class of memory has its own answer (weights, active KV, inactive KV,
KV headroom, the activation workspace, the rest); **R2** the prover has no choice in how it answers or what it reads
or leaves out; **R3** provable in zero knowledge in three stages (setup; online commitments and challenges; offline
claims each checkable on its own, without the whole history); **R4** low online overhead; **R5** low storage for
evidence and metadata; **R6** the timed part is one challenge and one response; **R7** challenges do not depend on the
witness knowing the GPU's state online. The same file lists the checks of the research document's section 4.3
(C1–C5), the coverage metric (M), two gaming risks (G1, G2), the 30-minute trace (T) and three practical questions
(P1–P3). The protocol is specified in `SPEC.md`.

The original harness excluded compression, construction of the proof system, retroactive inference verification,
engine integration (row D), the choice of challenge rate and challenges across a whole NVLink domain.
P1 (KV moved off the GPU) and P3 (reply deadlines across boards) were parked on 2026-12-15.

This is an emulation. The protocol runs in a standalone harness that holds vLLM's memory image: the real weights and
a KV pool in vLLM's layout. It replays the engine steps recorded from vLLM, but its KV bytes and forward pass are
stand-ins. vLLM itself was observed, not modified, in separate runs: what occupies its memory, its scheduler's events,
records over its real KV, and its bare serving time.

## Answer
- **The revision of 2026-12-15 (night), run on emulated busy prefill and decode units (stand-ins for the model;
  sections 21, 22):** no draw, an age limit on inactive content, and verification by replaying the committed inference
  behind the memory and rerunning the whole challenge. Every verified challenge of four full runs was accepted and every
  cheat tried was rejected. The age limit costs 5.18–6.28% of a prefill unit's traced engine time at `kv_age` 0 (resets
  copied from host, if not overlapped) and 0.16–0.32% of a decode unit's at 256. The prover keeps 10.2–38.0 GB of
  metadata per GPU-day. Replaying one challenge on the real model would take a median 2.8–4.8 s of one GPU on the
  prefill unit and 14.1–16.2 s on the decode unit (estimated): about the cost of recomputing all the KV the image holds.
  The bullets below are the harness on the colocated trace, before the revision.
- **98.44% of the GPU's memory is challenged, and the remaining 1,494.0 MiB passes the account check on both boards
  with 29.4 MiB of room** (emulation, measured; `tables.py` section 2). Inflated CUDA contexts (64 and 256 MiB more)
  and loading every kernel at startup fail the check (setup rows, older code). Nothing is allocated after setup.
- **The prover commits its layout and the verifier never holds it** (decided 2026-12-15). At setup the prover sends a
  salted 32-byte commitment to its public record: the layout, the engine's dispatch settings, where the verifier's
  filler lies with digests of the filler bytes, and its declared account profile. The witness logs it unread.
  Offline, the record behind it is checked for its form, the account check and the filler digests. This emulation
  opens the record; a deployment could prove these properties in zero knowledge instead. The filler digests over
  33.4 GB took 0.14 s on the GPU at setup and 2.9 s to check on a CPU with 16 processes.
- **Every class has an answer (R1).** Weights are opened against a root over keyed per-tensor digests. Active and
  inactive KV are opened against per-slot records in a ledger whose root is chained to the witness at every commit.
  KV headroom and all memory nobody else allocated hold verifier filler. The activation workspace is challenged as it
  is, each read attributed to the forward that last wrote it. The rest is bounded by the account check. On real
  vLLM, the weight digests of all 515 live tensors equal those computed on a CPU from the checkpoint; its workspace
  can only be accounted by inference (declared from token counts), since vLLM was not modified.
- **Every cheat tried was rejected (R2), on two boards:** 9 memory cheats, 3 lies about a parked forward and 3
  attempts by the prover to choose the opened elements (section 7). The ledger's tail and the digest array were caught
  only by elements aimed at them; a random draw catches 1 MB missing with 2.05% per challenge (computed). Not covered: slots declared after the nonce (accepted by the memory checks by design, left to
  the inference proofs), the prover's choice of reply time and so of gate within the deadline, and KV moved off the
  GPU (P1, parked).
- **Offline verification runs on a CPU (R3).** The full run's pressure challenge, as a 23.04 MB gzip JSON evidence
  file, was accepted on both boards in 53.0 / 53.3 s. It was checked with the witness's receipt and the verifier's own
  filler keys: the record opens the logged commitment, the account check passes, and the filler digests match. 124 of
  128 elements were accepted; 4 are left for a workspace replay that needs a GPU. With those reads replayed on its GPU,
  each run accepted its own file 128 of 128. A shipped 1.88 MB file from a small image verifies 16 of 16, and
  `offline_test.py` rejects 36 tampered, forged or malformed cases. The prover keeps 10.8–14.1 MB of history after
  pruning.
- **Online cost against vLLM serving undisturbed in its default configuration (R4; estimates from measured
  pieces):** commitments, one per step, 0.449–0.685% of vLLM's bare wall time per workload (0.110–0.175% with decode
  steps committed 8 at a time); a challenge 1.826–1.910 ms of GPU time;
  pause gates the largest piece, 2.06–3.95% of vLLM's execute time on decode-heavy workloads (rechecked with
  interleaved rounds; probably an underestimate, see R4 below). With the witness in a separate process, a challenge
  that arrives during a forward stops serving for a median 2,149–2,227 µs if the prover resumes at its reply (the
  default), and 25,080–25,525 µs if it keeps memory as read until the draw (SPEC 6.4, an option), of which
  22,718–23,090 µs is copying the drawn reads out (section 14).
- **Storage (R5), per GPU-day at vLLM's default rates:** records 4.93–7.55 GB and their contents 12.33–18.88 GB;
  commit-update openings 82.03–125.61 GB (one commit per step; 34.55–52.90 GB with decode steps committed 8 at a
  time); the drawn elements' evidence 374.03 GB if every challenge's were kept. Kept indefinitely (the metadata a
  replay needs and the commitments sent to the witness; retention assumption of 2026-12-15): 3.05–4.33 GB, of which
  record headers 2.47–3.78 GB; the drawn elements' evidence, 4.33 MB per challenge, until the challenge is proven or
  left unchosen.
- **Coverage on vLLM over 30 minutes (M, T):** per step, 66.78% (mixed) and 67.36% (saturating) of the CUDA-visible
  non-weight bytes are credited to committed inference (active and inactive KV, declared activation); 26.16% is
  remainder, mostly memory vLLM leaves free or cached (P2). The verifier's sampled labels agree with the prover's
  exact counts under the verifier's definitions in 197–199 of 204 challenges per class (section 18; the full and
  stall runs of the previous measurement and the runs before it).

## Setup
- **Hardware.** H100 NVL 94 GB boards (labels board a, board b), 400 W power cap; advertised 3.9 TB/s and 835.5
  TFLOPS dense BF16. One GPU per run, chosen free by the free-GPU check; no job scheduler (no job ids).
- **Software** (`tables.py` section 0): harness on driver 595.112.07, Python 3.12.16, torch 2.13.0+cu130, cuBLAS
  13.1.1.3, numpy 2.3.5, blake3 1.0.12; vLLM 0.28.1rc1.dev472+gd9105ea80 with torch 2.13.0+cu129. Model
  `Qwen/Qwen3-32B` (revision 9216db57), BF16.
- **vLLM.** 8,192 batched tokens per step, 256 sequences, model length 32,768, 92% memory budget, prefix caching on,
  greedy decoding, CUDA graphs `FULL_AND_PIECEWISE`, usage reporting off. The baseline is configuration A, vLLM's
  defaults (V2 runner, async scheduling). The tracing runs use configuration C, the V1 runner with synchronous
  scheduling, which the event recorder needs; C took 1.016–1.017 times A's bare time in total (two boards, section 13).
- **Workloads**, the same token for token in every vLLM run (section 13):

  | Workload | Requests | Prompt + generated tokens | Steps in `results/vllm_trace_v1` |
  |---|---|---|---|
  | single_decode | 1 | 1,024 + 512 | 512 |
  | long_prefill | 1 | 30,000 + 32 | 35 |
  | batch_decode | 32, all at once | 16,384 + 8,192 | 258 |
  | continuous | 160 arriving over time; 63 start with one of 4 shared prefixes | 213,823 + 45,311 | 1,846 |
  | pressure | 40, all at once, more than the KV pool holds (15 preemptions) | 80,000 + 60,000 | 2,803 |

  In all 5,454 steps and 407,159 KV writes. The 30-minute workloads (`results/vllm_trace_v1_30min`): mixed, 3,680
  requests (1,840 with a shared prefix), 40,213 steps; saturating, 640 requests, 43,306 steps, 449 preemptions.
- **The harness.** The real weights (707 tensors), a KV pool of 88,432 slots in vLLM's layout, a 1,486.0 MiB
  activation workspace sized from vLLM's per-step peak. It replays every recorded write (request, position, token,
  slot) of `results/vllm_trace_v1`. KV rows are keyed pseudo-random stand-ins. The forward is a stand-in: the two MLP
  GEMMs per layer on the real weights, writing KV layer by layer, with a pause gate before every GEMM piece and KV
  write, launched in parts so that a gate can park it. 128 elements per challenge. In the full runs the witness runs
  in the harness's process on its own clock, and the harness chooses when to challenge; in the stall runs it is a
  separate process on its own schedule (`--witness-proc`).

## The protocol
Three parties (SPEC 3):
- **The prover** serves, commits and answers challenges.
- **The witness** is online and verifier-owned: a clock, a source of nonces and an append-only log. It checks framing
  only, challenges on its own Poisson schedule (mean rate 1 per second) whatever it has received, and seals its log
  with a SHA-256 over every line (the **receipt**, which the verifier gets from the witness).
- **The verifier** is offline. It sees the witness's log, which holds only commitments, and what the prover proves
  about its committed public record. Keys, openings, the record itself and every byte read are private inputs of a
  zero-knowledge proof. That proof system is not built; `src/verify.py` checks the proof's statement in the clear.

**Setup.** Keyed BLAKE3 digests of the weight tensors and a root over them. Verifier filler, under the verifier's
key, in the KV pool, the pad, the workspace and the unused parts of the prover's buffers; the prover receives filler
bytes, never the keys. The layout: regions in whole 2 MiB pages. A commitment to the prover's keys. Everything the
prover will touch is allocated and every kernel loaded before the pad is sized; then nothing is allocated. Weight
tensors under one page, and tails past a tensor's last whole page, are bound by their digest only and count in the
remainder.

The prover holds its **public record** and commits to it (SPEC 4). The record holds the layout and sizes, the
weights root, the key commitment and the engine's dispatch settings (row padding and GEMM pieces, which with each
step's token count fix the kernels it ran). It also holds where the verifier's filler lies, with a keyed BLAKE3
digest of the filler bytes per region, and the profile the prover declares for the account check. At the end of
setup it sends C_L = SHA-256(tag ‖ salt ‖ record) with R_0. The witness logs C_L as opaque bytes. Offline, the
statement is about the record behind the logged C_L: it is well formed, it passes the account check, and its filler
digests equal the verifier's own filler. The emulation opens the record (the evidence file carries it and the salt);
proving these properties in zero knowledge would leave the layout unrevealed. This replaced, on the same day, a
**setup record**: a hash of the public record and the filler keys that the verifier kept.

**Every engine step, with no pause:**
1. Before the forward, the step's slot list goes to the witness as a 32-byte announcement S_{t,j}.
2. After the forward, one kernel computes each written token's **record**: a keyed hash of the slot's KV digest (all
   64 layers, read in place), its output-row digest and a header (request, position, token, slot). Records go into
   the **ledger**, one 32-byte entry per slot; a second kernel computes the ledger root Λ_t.
3. The host updates the workspace's **last-writer map** (hash W_t) and sends the chain value
   R_t = H(R_{t−1} ‖ t ‖ n ‖ D_t ‖ Λ_t ‖ W_t), D_t the digest of the commit's records.

One commit per engine step (since 2026-12-15), so every local check spans one forward pass. The source's commit
grouping, several decode steps under one commit with their output rows in a 20 MiB staging buffer, remains an option
(`--batch k`; the earlier rows used 8). This is not the inference batch, which is all the sequences of one step. Both
messages are one-way.

**A challenge.**
- The witness sends a nonce. The prover answers for the state it is in when the nonce arrives: every step announced
  since its last commit counts (with commit grouping, the ones waiting for a grouped commit as finished). A running forward parks at its
  next **gate**; gate = 1000 × layers whose KV it has written + place in the layer, or −1 if it has finished. The gate
  is appended to the nonce before any byte is read.
- The challenge reads the whole layout as lane chains: 4,224 lanes × 600 rounds × 16 dependent random reads of 128
  bytes, addresses from a keyed fold of the data just read, through a page table, in 16 slices
  (`../challenges/lane_chain/`). Workspace and KV pages are read as they are, live activations included.
- The reply is 64 bytes: the commit count t, the gate, the kind, and the root over every lane's state after every
  round. This exchange, nonce then reply, is the only timed part (R6).
- The witness logs the reply, then derives and sends the draw: m = 128 elements, from its key and the reply bytes.
  The prover resumes serving at its reply. After the draw it builds the drawn elements' openings, before the next
  challenge overwrites its checkpoint buffer (SPEC 6.4). The checkpoint buffer (20 MiB) is the challenge's working
  memory and is not challenged. Until 2026-12-15 a second buffer held the previous challenge's checkpoints, which were
  challenged. Holding memory as read until the draw (hold) is an option.

**Offline**, the statement `verify.py` checks:
- **The public record.** It opens the C_L of the witness's genesis line; it is well formed; it passes the account
  check; its filler digests equal the filler regenerated from the verifier's own keys (`verify_offline.py`).
- **The log and the sample.** Commits are logged in order, each after its announcements; the reply states the commits
  and announced steps logged before it (the log is read at the reply); the receipt binds the whole log. The opened
  elements are exactly the witness's draw.
- **Every commit since the previous challenge.** Its slot lists are the announced ones, all of them, in order; its
  records write exactly those slots and turn the previous ledger root into the next; its forwards' footprints turn
  the previous map into the next. So each challenge's proof extends the previous one's, and after a challenge the
  prover keeps one record's contents per slot, the logs since, and the commits the map still names.
- **Every read of every element, as a claim on its own:**

  | Read lands in | It must be |
  |---|---|
  | A weight tensor | A chunk with its path to the tensor digest, under the weights root. |
  | A KV slot | Filler (ledger entry zero), or the chunk under the slot's record, the record under the chained ledger root, its header naming this slot. |
  | A slot an announced step is writing | Exactly one version: the new record for a finished step and, for the parked step, below the gate's layer count; the old content otherwise. |
  | The pad | Filler. |
  | The ledger and digest-array pages | Openings to the ledger root or the records; filler in unused tails. |
  | The workspace | The bytes of the one forward the chained map names, recomputed by replay (in a deployment, an inference proof), or setup filler. |

  The 16 reads must fold into the opened state. Anything malformed or missing is a rejection.
- **Labels.** The verifier labels each sampled KV read itself: headroom (entry zero), active (the record's request
  wrote in the last commit, or an announced step is writing the slot), inactive (any other record).

**The account check** (SPEC 9): total memory − challenged bytes ≤ the expected remainder of the prover's declared
profile (NVML reserve, context floor, declared buffers, margin, the pad's worst-case rounding) + 2 MiB tolerance.
A profile is measured per GPU model, engine and software stack; the harness selects the one for its configuration.
The verifier runs the check on the committed record alone: the declared profile must match what the layout shows of
its configuration (KV blocks, weights, C, the workspace region, the prover's buffers).

**The workspace on an engine that cannot place it** (SPEC 3.1) is accounted by inference: the committed steps fix
the tokens each forward processed, and the architecture the activation that needs, 2 B × max(81,920 n, 157,056 r)
for n tokens and r sampled rows. It is credited, not challenged.

## Results
Sections are those of `tables.py` unless named otherwise. "a / b": the full runs `results/harness/layout_board_{a,b}`
(the shipped code: the prover's layout commitment, one commit per step, one checkpoint buffer, not challenged;
`results/vllm_trace_v1`). `tables.py` prints the previous measurement on the same trace compactly
(`v1trace_setup_board_{a,b}`, `v1trace_setup_r6_1hz_board_{a,b}`: the verifier's setup record, decode steps committed
8 at a time, the previous checkpoints challenged), and the earlier rows (older code and trace) too. The runs before the
setup record (`v1trace_board_{a,b}`, `v1trace_r6_1hz_board_{a,b}`) are listed in section 0 only.

### R1. Every class has its own answer (measured; sections 2, 3)
| Challenged region | MiB | Share of NVML total |
|---|---|---|
| weights (707 tensors) | 62,484.0 | 65.20% |
| KV pool | 22,108.0 | 23.07% |
| activation workspace | 1,486.0 | 1.55% |
| pad (verifier filler) | 8,250.0 | 8.61% |
| ledger, output-row digest array | 4.0, 4.0 | 0.00%, 0.00% |
| **challenged** | **94,336.0** | **98.44%** |

The same on both boards. **The remainder**, 1,494.0 MiB: NVML's reserve 508.6, the CUDA context and libraries 790.8,
PyTorch memory outside the layout 190.0 (of it allocator slack 49.5; the checkpoint buffer, not challenged, 20.0),
free 4.6 (margin 4.0, pad rounding 0.0). Device memory used beyond setup: 0 bytes. The previous measurement challenged
94,304.0 MiB (98.41%) and left 1,526.0 MiB: it had a second checkpoint buffer, challenged (20.0 MiB), the staging buffer
of grouped commits (declared buffers 210.0 instead of 190.0) and 12.0 MiB of pad rounding; the pad has taken their
place.

**The account check passes on both boards**: profile `h100nvl_prealloc_lazy_stack1k_meta`, expected 1,521.4 MiB
(reserve 508.6 + context floor 786.8 + declared buffers 190.0 + margin 4.0 + rounding 32.0) + tolerance 2.0 = limit
1,523.4 MiB, room 29.4 MiB. The declared buffers were derived from the previous profile without its staging buffer;
two setup-only runs measured exactly that (`results/setup/meta_honest_{1,2}`). Most of the room is the worst-case
pad rounding the profile allows (32 MiB), which these runs did not need (their context, 790.8 MiB, is above the floor
of 786.8); a cheater could use it outside the challenge. The previous measurement passed with 17.4 MiB of room. The
earlier
`final` row failed its own check (over by 14.6 MiB) because it was checked against a profile measured without batching
and without the prover's metadata buffers; against the profile of its configuration it passes with 17.4 MiB of room.

Setup-only checks (separate process starts; the first five rows older code, profiles without the prover's metadata
buffers):

| Setup | Remainder (MiB) | Limit (MiB) | Result |
|---|---|---|---|
| honest, twice; with batching, twice | 1,494.0; 1,526.0 | 1,511.4; 1,531.4 | PASS (room 17.4; 5.4) |
| honest, the shipped configuration (metadata buffers, one commit per step), twice | 1,494.0 | 1,523.4 | PASS (room 29.4) |
| 64 MiB array added to the context; with batching | 1,558.0; 1,590.0 | 1,511.4; 1,531.4 | FAIL (over by 46.6; 58.6) |
| 256 MiB array added; per-thread stack 256 bytes | 1,750.0 | 1,511.4 | FAIL (over by 238.6) |
| every kernel loaded at startup (eager) | 2,582.0 | 1,511.4 | FAIL (over by 1,070.6) |
| no allocation-free setup, 160 MiB margin | 1,782.0 | 1,511.4 | FAIL (over by 270.6) |

**The context floor** (section 3; 5 process starts each, no variation): lazy kernel loading 786.8 MiB with CUDA's 1
KiB stack, 526.8 MiB with a 16-byte stack; eager loading 1,870.8 and 1,610.8 MiB. The full runs' context, 790.9 /
790.8 MiB, is above it: the floor was measured with each forward as one CUDA graph, the runs launch it in parts.

**Weights on real vLLM** (`scripts/vllm_trace_v1_tables.py --rows results/vllm_trace_v1_30min`, section 7): keyed
digests of the 515 tensors of vLLM's fused layout, on the GPU after loading and again at the end of 30 minutes of
serving, equal those computed on a CPU from the checkpoint (515 of 515; the same root); all digests took 0.12 s of GPU
time after loading, 0.08 s at the end. 257 tensors under one page and 2 tails, 5,023,744 B in all, are bound by
digest only.

### R2, C3. No choice for the prover (measured; sections 7, 12)
One cheat per row, undone before the next; 128 drawn elements, plus elements aimed at small cheated ranges; a / b
where the boards differ.

| Cheat | Caught by | Drawn rejected | Aimed rejected |
|---|---|---|---|
| fresh records for 2,048 slots, never chained | ledger opening | 47/128 | 12/12 |
| one record claimed in 2,048 other slots | ledger opening | 40/128 | 12/12 |
| KV of 2,048 slots rewritten, no new records | record opening | 7/128 | 1/12 |
| a quarter of the pad overwritten | pad filler | 8/128 | 11/12 |
| 800 MB hidden in the never-written part of the workspace | workspace attribution (filler) | 5/128 | 0/12 |
| 200 MB hidden over stale activations | workspace attribution (replay) | 4/128 | 0/12 |
| the ledger page's tail hidden | tail filler | 0/128 | 3/3 |
| ledger entries of 2,048 slots hidden | ledger opening | 40/128 | 3/3 |
| 1 MiB of the digest array and its tail hidden | filler, record opening | 0/128 | 6/6 |
| parked forward: challenge run as if parked 4 layers later | reads fold to another state | 6 / 5 of 128 | – |
| parked forward: reply states a gate 4 layers later | reads fold to another state | 128/128 | – |
| parked forward: slots zeroed before the forward | reads fold to another state | 13 / 12 of 128 | – |
| control, after every cheat is undone | – | 0/128 | 0/12 |

Under the pad cheat the prover also tried choosing what is opened: dropping the 8 failing elements, swapping them
for passing ones, and drawing a sample itself. Every element passed on its own; the sample check rejected all three,
on both boards. The pad cheat's aimed elements are those aimed at the ledger and digest-array pages, rejected where
their other reads land in the overwritten quarter. Two cheats of the previous measurement are gone with what they
attacked: hiding data in the previous checkpoints (no longer a region), and unannounced slots committed after the
nonce with a grouped commit (no commit grouping). The previous measurement rejected every cheat, with other draws
(section 7). A layout of the prover's choosing, committed by the prover itself, is rejected offline by the layout's
form, by the account check and by the filler digests, each on its own (`offline_test.py`, R3 below).

**Detection by sampling** (section 12, computed): one challenge of 128 elements catches 1 MB missing from the 98.9 GB
layout with 2.05%, 100 MB with 87.40%; 445 challenges catch 1 MB with 99.99%. This holds because the draw is derived
after the reply is logged.

**Not covered.** (1) Slots declared after the nonce: a prover may announce a step between nonce and reply and later
commit records over whatever those slots hold. The memory checks accept it (SPEC 8.1); only the inference proofs would
find it (attribution test, section 8; row `tests/2026-12-15_layout/attribution_test.json`). (2) When to reply, and so at
which real gate: each try costs one response time within a deadline that is not calibrated (P3). (3) KV moved off the
GPU (P1, parked): in section 10, redirecting up to 4 GiB of page-table entries to the NVLink peer slowed the challenge
by −0.7 to +1.8% (honest median 1.874 ms, max 2.451 ms), and 0.5 GiB to pinned host memory by +1.0 to +3.3%, neither
above the honest maximum; 1 GiB of host memory added +207.5 to +330.9%. That experiment only redirected reads; it
shows what timing sees.

### R3. Offline verification (measured; sections 8, 15)
- **Board a's pressure challenge** (challenge 10): its evidence file (gzip JSON, format `accounting-evidence/2`;
  23.04 MB) verified by `scripts/verify_offline.py` on a CPU with the witness's receipt, the verifier's own filler
  keys (`--verifier-secret`; the file never carries them) and `--cid 10`: accept. The public record and salt in the
  file give the layout commitment the witness logged; the account check passes on the record alone (profile
  `h100nvl_prealloc_lazy_stack1k_meta`, room 29.4 MiB); the filler digests equal the filler regenerated from the
  verifier's keys (33.4 GB in 2.9 s, 16 processes). Every commit since the previous challenge checked, 4152..5454
  (1,303 updates, one per step); 124 of 128 elements accepted, 0 rejected, 4 need a workspace replay (a GPU); 53.0 s.
  Board b: the same counts; 53.3 s. Each run verified its own file the same way, those reads replayed on its GPU: 128
  of 128 accepted (53.4 / 52.6 s). These files are not shipped; their SHA-256 is in each row's `provenance.json`
  (rows `verify_offline.json`). The previous measurement (15.13 / 15.12 MB, decode steps committed 8 at a time):
  commits 692..858 (167 updates), 125 / 124 accepted, 18.5 / 18.4 s.
- **A shipped file** (`results/offline_evidence_layout/evidence_pressure.json.gz`, 1.88 MB; a small image: no
  weights, no workspace, 28.12 GiB challenged, no account profile declared): 16 of 16 accepted, 0 need a replay,
  commits 836..865 checked (30 updates), filler digests over 30.20 GB checked, 6.1 s on a CPU.
  `scripts/offline_test.py` checks that it is accepted with its receipt and the verifier's own filler keys, and
  rejects 36 cases (row `tests/2026-12-15_layout/offline_test.json`): tampered openings and log lines, malformed
  files; a public record or salt other than the committed one (resp_bytes, nslots, nled, a region's kind, a filler
  digest, the declared profile, the salt, the logged commitment): the layout opening; a layout of the prover's choosing
  that it committed itself to a real witness: rejected by its form, and separately by the account check and the filler
  digests; another KV filler key: the filler digests. With the committed record of a full image
  (`results/setup/meta_honest_1/public_record.json`) it runs the account check on the record alone: accepted, and
  rejected for a pad 32 MiB smaller, another declared profile, a larger KV pool, and no profile. The previous shipped
  file (`results/offline_evidence/`, format 1) predates the commitment. The public part holds only commitments and
  sizes (`verify.check_public`, run in every full run).

### R4, C4. Online cost against vLLM undisturbed (estimates from measured pieces)
Denominator: vLLM's default configuration (A), bare, each workload's wall time from a GPU synchronize to a GPU
synchronize, median over 4 warm runs on 2 boards (`baseline/tables.py` section 5). Assumption: every cost adds in
line to serving, with no overlap and no added CPU work.

| Workload | A wall time (s) | Commit GPU time (ms) | over A | Challenges: n, GPU time (ms) | over A | Commit + uncut gates + challenges, over A |
|---|---|---|---|---|---|---|
| single_decode | 11.30 | 77.5 / 73.7 | 0.685 / 0.652% | 1, 1.91 / 1.84 | 0.017 / 0.016% | 3.41 / 3.38% |
| long_prefill | 7.38 | 14.4 / 13.9 | 0.195 / 0.188% | 2, 4.22 / 4.12 | 0.057 / 0.056% | 0.531 / 0.522% |
| batch_decode | 9.11 | 44.4 / 43.0 | 0.488 / 0.472% | 1, 1.90 / 1.83 | 0.021 / 0.020% | 2.27 / 2.25% |
| continuous | 70.74 | 328.9 / 318.1 | 0.465 / 0.450% | 2, 3.98 / 3.93 | 0.006% | 2.21 / 2.19% |
| pressure | 100.83 | 468.6 / 452.6 | 0.465 / 0.449% | 2, 4.03 / 3.91 | 0.004% | 2.30 / 2.28% |

- **Commitments** (section 4): one per engine step, 512, 35, 258, 1,846 and 2,803 per workload. The previous
  measurement committed decode steps 8 at a time (64, 8, 34, 384 and 364 commits): 0.110–0.175% of A's wall time,
  against 0.449–0.685% here. One commit, median of 20 including host
  time: 0.135 / 0.121 ms for 1 token, 2.959 / 2.802 ms for 8,192 tokens, the ledger root alone 0.083 / 0.082 ms. GPU
  time alone (rechecked on two GPUs, `anomalies/tables.py` section 2): 0.104–0.106 ms for 1 token, 0.0456–0.0461 ms
  for the root. The host side (digests to the host, step hash, chain), in Python here: 23.9–902.8 ms per workload.
- **Challenges** (section 5, 5 timed runs each): between steps the full challenge takes 1.826–1.910 ms (69.7–72.9% of
  3.9 TB/s over 5.19 GB read), read-only 1.604–1.641 ms, the response hash 0.060–0.061 ms; nonce to reply on the
  witness's clock 1.949–2.058 ms. During KV-writing steps the forward parked 11–133 µs after the nonce, the prover's
  response took 2.046–2.337 ms, and the forward stayed frozen in all 12. The previous measurement: 1.833–1.912 ms
  between steps, 2.034–2.358 ms during a step.
- **Pause gates** (estimate): vLLM's Qwen3 step has 321 places for a gate (64 layers × 4 GEMMs and a KV write, plus
  the output projection). At 2.36–2.64 µs per gate at 1–32 tokens (measured in a CUDA graph between real-shaped GEMMs,
  paired and interleaved, two GPUs), 321 gates add 3.58–3.95% (single_decode), 2.06–2.54% (batch_decode,
  continuous, pressure) and 0.35–0.39% (long_prefill) of vLLM's execute time (`anomalies/tables.py` section 3). The
  last column above uses the first, lower gate measurement (`baseline/tables.py` section 4). Both are likely low: a
  gate also stops overlap between vLLM's kernels, and attention isn't cut. Cutting large GEMMs so a pause waits at
  most ~0.1 ms adds 3.54–15.38% over A (first measurement, not rechecked). In the stand-in forward (section 9,
  `anomalies/tables.py` section 1; one CUDA graph, 30 challenges per row) an uncut pause waits for the running GEMM
  (median 376–489 µs at 1,024–2,048 tokens); 8,192 tokens in 32 pieces park in 113 µs median (max 187) at a forward
  cost of +16.66% (16.26 to 16.79) with gates.

### R5. Storage (section 17; rates of vLLM's default configuration, measured; one challenge per second)
| Item, per GPU-day | pressure | continuous | mixed (30 min) | saturating (30 min) |
|---|---|---|---|---|
| Records, 32 B per KV write | 4.93 GB | 6.67 GB | 7.55 GB | 4.95 GB |
| Record contents, 80 B per write (for the openings) | 12.33 GB | 16.68 GB | 18.88 GB | 12.38 GB |
| Record headers, 16 B per write (request, position, token, slot) | 2.47 GB | 3.34 GB | 3.78 GB | 2.48 GB |
| Step boundaries, 4 B per step | 0.01 GB | 0.01 GB | 0.01 GB | 0.01 GB |
| Commit-update openings, 532 B per token | 82.03 GB | 110.97 GB | 125.61 GB | 82.35 GB |
| Drawn elements' evidence, 4.33 MB per challenge, if every challenge's is kept | 374.03 GB | 374.03 GB | 374.03 GB | 374.03 GB |
| Witness log, per line type | 0.04–0.29 GB | 0.04–0.28 GB | 0.04–0.26 GB | 0.04–0.27 GB |
| **Kept indefinitely:** headers, step boundaries, witness log | 3.09 GB | 3.93 GB | 4.33 GB | 3.05 GB |

- One commit per step raises two rows against the previous measurement (decode steps committed 8 at a time): the
  commit lines of the witness's log (one per step instead of one per commit of up to 8 decode steps) and the
  commit-update openings, 532
  instead of 224 B per token, since every commit's update opens its own ledger paths. Both are rebuilt by replay
  under the retention assumption below; what is kept indefinitely rose from 2.83–4.13 to 3.05–4.33 GB per GPU-day.
- The prover's kept history is pruned at every challenge: 10.8–14.1 MB after pruning (a per-slot record table of 7.8
  MB plus the commits the workspace map still names), at most 34.2 MB before, over the 42 challenges of both full
  runs (section 6); without pruning its per-commit logs would grow by 128 bytes per token written. The evidence file
  of one challenge, with the witness's whole log since genesis: 23.04 MB.
- **Retention (assumption of 2026-12-15):** the metadata a replay needs (each write's header, and the step
  boundaries so that a replay runs the same batches) and the commitments sent to the witness (its log, which holds
  the chain values) are kept indefinitely: 3.05–4.33 GB per GPU-day. The records, their contents and the
  commit-update openings follow from them by a replay of the committed inference, assuming the replay is
  deterministic (SPEC 8.4); keeping them trades storage for replay compute (not implemented or timed here). A
  challenge's drawn checkpoints do not follow from them: they are an output of the challenge, in its checkpoint
  buffer (20.97 MB, not challenged), which the next challenge overwrites; nor do the filler bytes the drawn reads
  touch, whose keys the prover never has. The drawn elements' evidence (4.33 MB per challenge, as built here) is built
  after the draw, while both are at hand, and kept until the challenge is proven or left unchosen. A draw long after
  the reply would need every challenge's checkpoints kept until then (1.81 TB per GPU-day at one challenge per
  second) and a copy of the filler.
- The 30-minute rates come from bare default runs (`results/vllm_config/w30_default_r*`) that ran on another GPU of
  the same host while the 30-minute tracing run was in progress.

### R6, R7. One timed exchange; a witness that knows nothing online (measured; section 14)
Stall runs `results/challenge_stall/layout_r6_1hz_board_{a,b}`: the witness a separate process on its Poisson
schedule (mean 1 per second), over a local socket; 6 rounds of 200 steps of each workload, one commit per step,
alternating two policies. µs, median (10th–90th percentile), n, prover's clock:

| During a forward, parked at its next gate | board a | board b |
|---|---|---|
| **Reply** (the default): nonce received → serving resumes | 2227 (2159–2329), 65 | 2149 (2083–2275), 65 |
| of it: challenge starts → reply sent | 2181 (2128–2266), 65 | 2111 (2043–2233), 65 |
| **Hold** (an option): nonce received → serving resumes | 25525 (21716–31949), 54 | 25080 (21991–33541), 54 |
| of it: reply sent → draw received | 188 (176–201), 54 | 188 (129–204), 54 |
| of it: drawn reads copied out (`copy_reads`) | 23090 (19296–29524), 54 | 22718 (19662–31239), 54 |
| Witness's clock: nonce sent → reply received, hold / reply | 2399 / 2436 | 2345 / 2346 |
| Evidence assembly (emulation): openings built, hold / reply | 340171 / 339831 | 353199 / 353967 |

- **Reply vs hold.** Resuming at the reply stops serving for one response time. Holding until the draw adds the draw's
  round trip and the copy-out, which dominates; the prover copies the drawn chunks per round in batches of up to 256
  through the record buffers. The copied chunks equalled the openings' chunks (230,194 of 230,194 on board a, 275,105
  of 275,105 on board b) and no element's rounds missed their checkpoint. The previous measurement
  (`v1trace_setup_r6_1hz_board_{a,b}`: two checkpoint buffers, decode steps committed 8 at a time): reply 2212 /
  2165, hold 25106 / 26010, of it the copy-out 22670 / 23688 (medians), inside this measurement's spread.
- **Evidence assembly is off the serving path in a deployment.** The emulation builds openings from snapshots and
  replays before its next step: 331,242–353,967 µs per challenge (medians of 12 or more challenges). So a nonce
  arriving between steps waited 293,247–396,185 µs (medians) for serving to go on, behind a previous challenge, its
  openings or the step. Per-step graph capture is an artifact too: a nonce arriving during it waited 5,579 / 5,028 µs
  (median, hold) for a gate.
- All 257 (board a) and 316 (board b) challenges were verified from the sealed log with the receipt and the verifier's
  own filler keys, and accepted; 0 missed, 0 stray. The public record and salt open the layout commitment of the
  witness's genesis line, and with the first challenge the record passed the account check (room 29.4 MiB) and its
  filler digests equalled the verifier's filler. The witness sends nothing during ordinary steps and draws only after
  logging the reply (`witness_test.py`, row `tests/2026-12-15_layout/witness_test.json`).

### C1. Every challenged non-weight page maps to one writer (measured)
- In the full runs (section 6), with one commit per step, a challenge answers for at most one announced step, the
  parked one; all accepted 128 of 128. The previous measurement answered for up to 8 (decode steps waiting for their
  grouped commit). The attribution test row (43 of 43 checks, older code) covers partial reuse of a block, a
  superseded writer with identical bytes, a parked step, batched commits and pruning. The row
  `tests/2026-12-15_layout/attribution_test.json` (79 of 79 checks, the shipped code) adds several steps in flight
  under commit grouping (section 6), a challenge at every gate (7), the boundary of SPEC 8.1 (8), malformed evidence
  (9) and a hold at gate −1 (10).
- vLLM's KV changes only where its scheduler writes (section 1, survey: 0 blocks changed without being scheduled
  over 27,425–44,466 changed blocks per configuration). In the 30-minute saturating run one scheduled block ended an
  interval unchanged: a preempted request recomputed the same tokens into the block it had held.

### C2, C5. Evidence for the inference proofs; no plaintext to the verifier
Every opened record names request, position, token and slot, binds the slot's KV digest and the token's output-row
digest, and sits under a chain value the witness logged (checked in every full run). On real vLLM the record kernel
ran on its KV after every step: 407,159 records (5,454 steps) and 8,059,149 (83,519 steps, 30 minutes), 0 failed
checks, 221 and 837 recomputed on a CPU from the KV bytes (`vllm_trace_v1_tables.py` section 1). The witness's log
holds only commitments, the layout commitment C_L among them (witness test, C5 check; row
`tests/2026-12-15_layout/witness_test.json`). The emulation's verifier opens the prover's public record (layout, sizes,
filler digests: no tensor contents); a zero-knowledge proof of its properties would keep even that private.

### M, T. Coverage over 30 minutes on real vLLM (measured and computed)
`scripts/vllm_trace_v1_tables.py --rows results/vllm_trace_v1_30min --bare results/vllm_config`, section 3b. Per
step, share of the CUDA-visible non-weight bytes (32.06 GiB); KV classes from the replayed scheduler events, the
activation declared by inference:

| Workload | KV active | KV inactive | Activation, declared | Credited | KV headroom | Workspace unused | Remainder |
|---|---|---|---|---|---|---|---|
| mixed (40,213 steps) | 28.95% | 37.76% | 0.07% | 66.78% | 0.62% | 6.44% | 26.16% |
| saturating (43,306 steps) | 62.76% | 4.55% | 0.04% | 67.36% | 0.02% | 6.46% | 26.16% |
| both, in sequence | 46.48% | 20.54% | 0.06% | 67.08% | 0.31% | 6.45% | 26.16% |

Both workloads: 66.06% over the board's non-weight bytes, 67.33% weighted by execute time; the KV pool, 67.34%, is the
ceiling. They took 1,827.5 s and 1,713.3 s bare in configuration A. The measured activation footprint was below the
declared value in 0 of 83,519 steps (0 of 5,454 in the five workloads, whose credited share is 55.22%).

**The verifier's samples against the scheduler** (section 18; `scripts/coverage_check.py`, row
`coverage_check/2026-12-15`: 204 honest challenges of the full and stall runs of the previous measurement and the
runs before it, 97,977 KV reads): headroom, defined alike on both sides, falls inside the samples' Wilson 95% interval at 197 of 204 challenges
(pooled z 0.88), and the prover's exact headroom count equals the scheduler's at 204 of 204. Active and inactive
differ by definition (the verifier's "active" is "wrote in the last commit"): against the scheduler 177 and 178 of
204 (z 10.29 and −10.46); against the prover's full count under the verifier's definitions 197 and 199 of 204
(z −1.09 and 0.34). Total credited KV is the same on both sides wherever headroom is. The previous row
(`coverage_check/coverage_check.json`, the previous runs' 112 challenges) gave 108, 110 and 109 of 112.

### An age limit on inactive residue (computed from the 30-minute trace; section 19)
`scripts/age_limit.py` (CPU, 64 s; row `age_limit/age_limit.json`) replays the trace's scheduler events and step rows
under a limit of N steps: KV blocks no live request has held for more than N steps, and workspace bytes beyond the
step's footprint (its act_peak, written as a prefix of vLLM's 2.240 GB workspace) last written more than N steps ago,
are overwritten with filler; inactive KV may be offloaded to host first. Ages count forward passes at step
boundaries (N = 0: nothing inactive survives one); the scheduler's choices are taken as recorded. mixed / saturating;
GB/s at vLLM's default bare step rate:

| N (steps) | KV: hit tokens served from host, % of hit tokens | KV: scrub GB/s | KV: residue, % of the pool, median | Workspace: residue older than N, GB, median | Workspace: scrub GB/s |
|---|---|---|---|---|---|
| 0 | 5.07% / 100.00% | 0.807 / 0.307 | 0.00 / 0.00 | 1.483 / 1.552 | 0.443 / 0.212 |
| 16 | 4.25% / 61.54% | 0.802 / 0.196 | 1.64 / 0.03 | 1.266 / 1.552 | 0.228 / 0.185 |
| 64 | 2.51% / 9.70% | 0.794 / 0.049 | 8.38 / 1.42 | 1.000 / 1.225 | 0.068 / 0.118 |
| 256 | 0.22% / 0.00% | 0.570 / 0.015 | 33.11 / 1.63 | 0.749 / 0.659 | 0.021 / 0.031 |
| 1024 | 0.00% / 0.00% | 0.010 / 0.013 | 56.98 / 1.69 | 0.344 / 0.143 | 0.006 / 0.005 |
| 4096 | 0.00% / 0.00% | 0.000 / 0.000 | 57.22 / 1.71 | 0.000 / 0.000 | 0.001 / 0.000 |
| 16384 | 0.00% / 0.00% | 0.000 / 0.000 | 57.22 / 1.71 | 0.000 / 0.000 | 0.000 / 0.000 |
| none | 0% / 0% | – | 57.22 / 1.71 | – | – |

In mixed most prefix hits need no HBM residue: 2,589,120 of 2,730,480 hit tokens hit blocks a live request still held
(the shared prefixes), and the rest were at most 549 steps old. In saturating all 549,408 come from requests resumed
after preemption taking back their own blocks, at most 171 steps after release (vLLM's step rows count 0 of them). The
scrub costs at most 0.807 GB/s (mixed, N = 0), 1.26% of PCIe 5.0 x16's nominal 64 GB/s, also the rate a filler copied
from host needs; offloading first adds 0.785 GB/s to host. The limit bounds how long content has been inactive, not
how old it is: at N = 1024 unheld blocks hold content inactive for up to 1,024 steps (no limit: 1,488 / 2,908), stale
tails of held blocks (an earlier owner's slots, which the rule as stated does not scrub) up to 1,036 / 1,038 (29 / 30
at N = 0), and the oldest inactive content was written 39,605–40,193 steps earlier in mixed (N ≥ 16; 29 at N = 0) and
4,030–5,270 in saturating. Active KV likewise: request lifetimes are median 202 / 1,525, 99th percentile 1,223 / 4,000
and max 1,500 / 4,350 steps, yet in mixed the oldest active content was written 40,212 steps earlier: positions
0–1,487 of a request released long before, written in step 1 and held at the end by another request through prefix
hits. Where prefixes are shared, explaining active KV needs more than its own request's history. Workspace residue
with no limit is 1.483 / 1.552 GB (median), up to 20,403 / 11,188 steps old; the footprint model ignores where
PyTorch's allocator really places tensors and the CUDA graph pool. Not computed: scrubbing a reallocated block's stale
tail too (a per-slot rule).

### The revision on busy units: age limit and verification by replay (emulation with stand-ins; sections 21, 22)
`scripts/run_replay.py` runs the revision of 2026-12-15 (night) (SPEC 13, amendments 11–17) over the traces of the
emulated busy prefill and decode units (section 20), each unit on one H100 NVL. The prover applies the age limit
(prefill `kv_age` 0, decode 256, `ws_age` 0), and commits each step's scheduler events, resets, restores and injected
prompt KV; the witness runs as a separate process, with challenges at a Poisson rate of 1 Hz and no draw. The verifier
then runs on the same board: one pass over all commitments, and for each verified challenge it rebuilds the image from
the kept metadata, replaying only the replay set, and reruns the whole challenge over it. The KV rows and the forward
are stand-ins. The verifier builds the prover's image, allocation for allocation (the prover's margin: 4 MiB), and
keeps its own scratch in buffers the rerun overwrites, so it needs no more memory than the prover.

- **Every verified challenge was accepted** (rows `replay_v1/{prefill,decode}_{mixed,saturating}`): prefill 409 of
  409 (mixed) and 165 of 165 (saturating); decode 100 of 335 and 100 of 748 (random samples). Short runs
  (`replay_v1/tests`): the honest ones were accepted, 139 and 42 challenges. Each cheat was rejected: a forward row
  whose KV was replaced before its record, and resets neither announced nor done, by the pass over the commitments
  (commit 6, the cheated step's); the old KV kept after an announced reset (both units) and other bytes put into a slot
  that holds filler, at the first challenge after the cheat.
- **Online cost (R4; shares of the traced engine time, section 20).** Host work per step, medians: the age-limit rule
  0.44–8.86 ms, the commit 0.24–2.93 ms. The age limit's GPU work on the prefill unit (`kv_age` 0): 62.89–76.28 ms per
  step before the forward, mostly resets copied from the host copy of the filler (384.7 and 1,096.2 GB, 1.65–1.74 GB/s
  over the traced time), and 3.71–4.05 ms at the commit: 5.18–6.28% if none of it overlaps the forward. On the decode
  unit (`kv_age` 256): 0.16–0.32%. Witness response, nonce to reply: median 2.4–3.2 ms. On the prefill unit, whose
  steps are long, a challenge that arrives while the prover finishes a step that already had one waits for that step
  (the harness parks a forward once; 136 and 62 queued): p99 689–713 ms there, 14–41 ms on the decode unit.
- **Stale tails (computed from the unit traces: `scripts/tail_resets.py`, row `tail_resets/tail_resets.json`, the
  table after section 20).** Under the age rule, tails are a negligible part of the resets. None on the prefill unit:
  `kv_age` 0 resets a freed block in the step after its release, and vLLM binds it again only about 10 steps later,
  so it holds filler by then. 151 and 314 slots on the decode unit, 0.17% and 0.31% of its resets, in 1 of 17,078 and
  3 of 43,289 steps: generation writes a tail long before it is 256 steps old. Padding every bound block's stale slots
  at the bind instead (an alternative rule) would cost nothing on the prefill unit (104 and 0 slots) but 951,083 and
  988,212 slots on the decode unit, 249.3 and 259.1 GB (0.342 and 0.167 GB/s): about ten times the rule's resets
  there (23.1 and 26.4 GB).
- **Storage (R5).** The prover keeps 4.2–565.6 KB of metadata per step, 10.2–38.0 GB per GPU-day at the traced rates.
  Records, 32 B per write, are 2.3–261.9 KB of it. The reset and restore lists (0.0–79.4 KB) could go: the verifier
  recomputes them from the rule, and only checks the kept ones against it.
- **How the memory adds up (the account check, SPEC 9; measured at setup).** The replay prover's image leaves the
  same remainder as the earlier runs: of the board's 95,830.0 MiB, 94,336.0 MiB are challenged and 1,494.0 MiB are
  not (rows `replay_v1/setup/`, both units on both boards, stopped after setup): the NVML reserve 508.6 MiB, the CUDA
  context 790.8 MiB (792.8 once the host copies of the filler are pinned), PyTorch outside the layout 190.0 MiB, free
  4.6 MiB (2.6). The profile `h100nvl_prealloc_lazy_stack1k_meta` allows 1,523.4 MiB, so the check passes with 29.4 MiB
  of room, on every record of the full and short runs as well. Those records declare no profile: the check was run on
  them afterwards, against the profile the setup rows selected for the same configuration. `run_replay.py` now
  declares it in the record, and its verifier checks it before anything else. The check bounds what the prover can
  keep on the board outside the challenge; it does not bound data kept off the board (P1), nor what a leaner software
  stack would free inside the profile (section 16).
- **The verifier (measured, with stand-ins).** The pass over all commitments: 1.6–25.5 s per run. Per challenge, the
  protocol's own work (the replay set, cleaning the previous rebuild, the replayed rows' records, the closure check,
  the digest array, the rerun): median 0.155–1.340 s; the stand-in inference: 0.366–1.629 s. The replay reaches back a
  median of 3 steps (prefill, saturating) to 7,992 (decode, mixed): shared prefixes kept alive by hits take the replay
  back to their first writer.
- **The replay on the real model (estimated; section 22).** At a challenge the replay set's tokens, with a shared
  prefix computed once, are 1.00–1.33 per slot that holds content: a replay recomputes about the KV the image holds.
  At the prefill unit's own rate that takes a median 2.8–4.8 s of one GPU per challenge on the prefill unit, and
  14.1–16.2 s on the decode unit, whose pool holds 23.2 GB of content at a median challenge. A decode `kv_age` of 64
  changes nothing: the pool is held by live requests. With a challenge per second, only a sample of the challenges can
  be replayed; replaying several challenges of one stretch together, which would share their replay, is not built.

### G1, G2. Filler does not score; no chosen timestamps (tested)
- G1: `scripts/replay_test.py` (CPU, case 11) and the attribution test's section 1g (GPU) check that KV headroom, the
  pad and workspace filler get no credit (rows `tests/2026-12-15_layout/replay_test.json`, 11 of 11 checks, and
  `tests/2026-12-15_layout/attribution_test.json`). In the coverage tables headroom and the remainder are never credited.
- G2: the witness's schedule draws from the operating system's random source and ignores what it receives
  (`witness_test.py`). In the stall runs challenges parked forwards of 4,096 tokens or more at a median layer of 23,
  28, 22 and 22 of 64 (board a hold and reply, board b hold and reply; section 14). A challenge at every gate of a
  step: attribution test section 7 (row `tests/2026-12-15_layout/attribution_test.json`); a stated gate outside the running
  step's forward is rejected (`witness_test.py`).

### P2. The remainder on each engine (measured; section 16)
- **Emulation:** 1,494.0 MiB, 4.48% of the board's non-weight bytes, fixed at setup (the previous measurement
  1,526.0 MiB, 4.58%). A leaner implementation could use the allocator slack (49.5 MiB) and part of the context: a
  16-byte stack limit takes 260.0 MiB off it.
- **vLLM** (configuration C, end of serving the five workloads): 8.87 GiB, 27.25% of the board's 32.56 GiB of
  non-weight bytes. Of it 6.33 GiB (19.44%) is free, outside vLLM's 92% budget; with the PyTorch cache beyond the
  workspace and the tracer's buffers, 6.53 GiB is what an implementation with a pad would challenge. After the
  30-minute run PyTorch held 3.36 GiB reserved and free beyond the workspace (reserved grew from 85.104 to 88.707 GiB
  during mixed).
- vLLM after startup, before serving (section 1, CUDA graphs; GiB): weights 61.03, KV pool 21.59 (5,527 blocks),
  activation peak 2.59, graph estimate 1.14, other PyTorch 0.31, reserved free 0.47, outside PyTorch 1.71.

## Limits and open points
- **Emulation.** KV bytes and the forward are stand-ins; costs depend on token counts, not on content. The shares of
  serving time are estimates over vLLM's measured time; contention between protocol work and inference is not
  measured. Two artifacts inflate the stall: openings built before the next step (R6, R7 above), and per-step graph
  capture. The context floor (786.8 MiB) was measured with one graph per forward; the runs' context is 790.8–790.9
  MiB.
- **Engine integration is out of scope.** On vLLM the workspace is only declared by inference: steps of up to 512
  tokens with prefill (PIECEWISE graphs) allocate about 16.5 KB per token per layer outside the graph pool, which
  was not identified (declared / measured median 0.155 over 30 minutes). Gates inside vLLM's CUDA graphs,
  reproducible placement of its activations, and attention that can be interrupted are needed and not built.
- **P1 and P3 are parked** (2026-12-15). P3 has partial data from two boards: nonce to reply on the witness's clock
  1.949–2.058 ms between steps and 2,345–2,436 µs during a forward (medians, sections 5 and 14), but no deadline was
  frozen and tested across boards. The NVLink domain must be challenged as a whole (one board here); about 0.5 GiB
  moved to host memory is not seen by timing.
- **Weight tensors under one page** (5,023,744 B) are bound by digest only. **Same-step prefix sharing** (a hit on a
  block filled in the same step) never occurred in the colocated traces; it occurs in the unit traces, and the replay
  runs of section 21 accept it.
- **Labels describe the sample, not every slot.** "Active" means the request wrote in the last commit (one step; up
  to 8 with commit grouping); a prefix-cached block read by a running request counts as inactive. The exact split comes from
  the scheduler (M). Committing block tables and releases per step would make the labels exact; not designed.
- **The layout's properties are checked in the clear.** The witness binds the prover's public record through C_L in
  its genesis line, and the emulation's verifier opens it to check its form, the account check and the filler
  digests. Zero-knowledge proofs of those properties, which would keep the layout private, are not built. The filler
  digests bind what the prover held at setup; the filler reads of each challenge then bind what it holds later.
- **Each proof assumes the previous one was checked**; a missing proof breaks the chain until the ledger is opened
  whole. Proof work grows with tokens: with one commit per step a challenge after a whole workload checks up to 1,303
  commit updates (section 6).
- **The age limit runs on the unit traces only.** The harness rows of the colocated trace have none: there inactive
  KV and stale workspace bytes stay in HBM until reused (cost of a limit computed in section 19). The revision's runs
  (section 21) use stand-ins; their restores are prefix-cache hits in the same slot, regenerated by the stand-in, not
  copied back from host. Shared prefixes are not exempt (SPEC 14), so the replay can reach back thousands of steps.
- **Workspace attribution needs deterministic kernels** and, for an old step, its inputs, including context KV
  overwritten since. Offline on a CPU such reads stay "need replay" (4 of 128 above).
- **No reply deadline.** The witness never closes a challenge as missed; reply times are reported instead (section
  21). The revision's verifier replays every challenge or a random sample it draws offline (`verify --sample`). What is kept beyond the metadata and the witness's log is a trade of storage against replay (R5). The
  witness keeps its whole log. Privacy is structural, not proven. Stale KV keeps earlier users' data on the GPU.

## Files
| Path | What |
|---|---|
| `SPEC.md`, `REQUIREMENTS.md` | the protocol, and every requirement with its test or measurement |
| `src/b3k.py` | GPU kernels (keyed BLAKE3): records into the ledger, tree roots and paths, verifier filler, stand-in KV rows, the pause gate; references (`python src/b3k.py`: self-test against `blake3`) |
| `src/chal.py`, `src/chal_kb.py` | the challenge: lane chains through a page table, 16 slices; 128-byte or 1 KiB reads; the gate in the nonce |
| `src/prover.py`, `src/warmup.py` | the memory image, allocation-free setup, the layout commitment, commitments (one per step; grouped decode steps as an option), the stand-in forward with gates launched in parts, replies, copy-out, evidence, pruning |
| `src/witness.py`, `src/witness_proc.py`, `src/witness_log.py` | the witness (framing checks, nonces, draws, the log); as a separate process with a Poisson schedule and a sealed log; the log's rules, checked offline |
| `src/verify.py`, `scripts/verify_offline.py` | the proof's statement in the clear (the layout commitment, the layout's form, the filler map and digests, the engine settings); the verifier on a saved evidence file, CPU only (layout opening, account check, filler digests) |
| `src/account.py`, `devmem.py`, `cheat_ctx.py`, `paths.py`, `rowmeta.py` | the account check and its profiles, also on a committed record alone (`check_public`); device-memory state; inflated-context cheats; placeholders (`POE_MODEL_CACHE`, `POE_SCRATCH`); what every row records |
| `src/vllm_obs/` | observation of vLLM: the event recorder, replay of the scheduler's events, coverage, memory classes, weight digests, the 30-minute workloads |
| `scripts/run_harness.py` | the emulation: setup, trace replay with commitments and the witness, challenges, evidence (`evidence_pressure.json.gz`), verification, cheating provers; `--witness-proc` for the stall runs |
| `scripts/vllm_trace_v1.py`, `vllm_trace_v1_tables.py`, `vllm_weights_cpu.py` | the tracing run on vLLM and its tables; weight digests on a CPU |
| `scripts/vllm_memory.py`, `run_config.sh`, `run_survey.sh`, `vllm_w30_bare.py`, `run_w30_bare.sh` | the survey, the bare configuration runs, the bare 30-minute runs (vLLM environment) |
| `scripts/witness_test.py`, `replay_test.py`, `offline_test.py`, `coverage_check.py` | CPU tests: the witness and its log; the event replay; offline verification on the shipped file; samples against the scheduler (M) |
| `scripts/age_limit.py` | an age limit on inactive KV and workspace residue, computed on a CPU from the vLLM traces (row `results/age_limit/`) |
| `src/agelimit.py`, `src/verify_replay.py`, `scripts/run_replay.py`, `run_replay_unit.sh`, `run_replay_tests.sh` | the revision of 2026-12-15 (night) on the unit traces: the age-limit rule (resets, restores, the replay set), the prover with resets, restores, injected rows and events in the chain, and the verifier that replays and reruns each challenge; one unit's full run, the short honest and cheating runs (rows `results/replay_v1/`) |
| `scripts/replay_cost.py` | the replay's cost on the real model, estimated on a CPU from the unit traces (row `results/age_limit/replay_cost_units.json`) |
| `second_source/` | the second source (`dynamic_hbm/` of branch `codex/dynamic-hbm-qwen3-32b` at commit `ac2b665`), archived unchanged without its large logs; not run here; what this study takes from it and its known gaps in `second_source/README.md` |
| `scripts/attribution_test.py`, `meta_test.py`, `chal_test.py`, `chal_kb_test.py`, `gate_test.py`, `cheat_ctx_test.py`, `sanitize_*.sh`, `sanitizer_summary.py` | GPU tests on a small image; kernel checks against host replays; compute-sanitizer runs |
| `scripts/ctx_floor.py`, `ctx_floor_runs.sh`, `setup_batch.sh`, `pause_graph.py`, `relocate.py`, `gpu_free.sh` | context floor; setup-only account checks; gates in the stand-in forward; relocation timing; the free-GPU check |
| `tables.py` | the tables of this README from `results/`; section 0 compares every row's recorded code with the shipped code |
| `reset_lab/` | verifier filler generated on the GPU from a seed instead of the host copy: generators, a cheater's rebuild, chunk latency against the reply, the undetected share from the cost model (kernels on two boards, not integrated; rows `results/reset_lab/`; its own README) |
| `baseline/`, `anomalies/` | ceilings, commit and gate costs, the estimates over vLLM's time (`baseline/tables.py`); rechecks with interleaved rounds (`anomalies/tables.py`) |
| `results/` | `harness/layout_board_{a,b}` and `challenge_stall/layout_r6_1hz_board_{a,b}` (current); `harness/v1trace_setup_board_{a,b}` and `challenge_stall/v1trace_setup_r6_1hz_board_{a,b}` (previous measurement); `harness/v1trace_board_{a,b}` and `challenge_stall/v1trace_r6_1hz_board_{a,b}` (before the setup record); `harness/{final,unbatched,batched_sampled,batched_no_workspace}`, `challenge_stall/quick_r6_1hz` (older); `vllm_trace_v1/`, `vllm_trace_v1_30min/` (tracing runs); `vllm_config/` (bare configurations, two boards), `vllm_survey/`, `vllm_trace/` (the earlier trace); `coverage_check/`, `age_limit/`, `offline_evidence_layout/` (current), `offline_evidence/`, `tests/`, `setup/`, `ctx_floor/`, `pause_graph/`, `relocate.json`, `sanitizer.json`, `offline_verify.json` |

## Running it
- Python 3.12 with torch (CUDA 13.0), numpy, `blake3==1.0.12`, `nvidia-ml-py`; nvcc 13 for the kernels, built with
  `torch.utils.cpp_extension.load_inline` into `<POE_SCRATCH>/build/`. Set `POE_MODEL_CACHE` (a Hugging Face hub
  cache with Qwen3-32B at revision 9216db57), `POE_SCRATCH` and `CUDA_DEVICE_ORDER=PCI_BUS_ID`. GPU scripts take a
  GPU (UUID or index) and stop unless it is free.
- The vLLM scripts need a vLLM 0.28.1 environment with `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1` and
  `HF_HUB_OFFLINE=1`; not the repository's `POE_VLLM_VENV` (vLLM 0.34.0).
- The tables of `results/vllm_trace_v1_30min/` need its `trace_{mixed,saturating}.npz` (48.2 and 32.4 MB), which
  are not committed: they are to be release assets of this branch once it is pushed. Its step rows ship compressed
  (`steps_{mixed,saturating}.jsonl.gz`; the table scripts read them as they are). A replay of the 30-minute trace with
  the harness needs them expanded first (`gunzip -k`): `run_harness.py` reads `steps_<w>.jsonl`. Likewise the unit
  traces' `trace_{mixed,saturating}.npz` (`results/vllm_trace_v1_w30_prefill/`: 30.0 and 10.9 MB;
  `results/vllm_trace_v1_w30_decode/`: 19.4 and 21.8 MB), which `age_limit.py`, `replay_cost.py` and `run_replay.py`
  read. The replay runs' kept metadata (`kept.npz`, its size in section 21) and their key file are not committed
  either: the verifier reads them, the tables do not.

```bash
python tables.py; python baseline/tables.py; python anomalies/tables.py      # CPU: the tables of this README
python scripts/vllm_trace_v1_tables.py            # CPU: the tracing run (results/vllm_trace_v1)
python scripts/vllm_trace_v1_tables.py --rows results/vllm_trace_v1_30min --bare results/vllm_config
python scripts/witness_test.py OUT.json; python scripts/replay_test.py OUT.json   # CPU tests (OUT.json: a row)
python scripts/offline_test.py OUT.json                                         # CPU, on the shipped file
python scripts/coverage_check.py --out results/coverage_check/2026-12-15/coverage_check.json  # CPU, M
python scripts/age_limit.py --out results/age_limit/age_limit.json   # CPU: the age limit (needs the 30-minute npz files)
python scripts/replay_cost.py --out results/age_limit/replay_cost_units.json   # CPU: the replay on the real model (estimate)
scripts/run_replay_unit.sh GPU prefill mixed      # the revision on a unit trace: prove, then verify every challenge
scripts/run_replay_unit.sh GPU decode mixed 100   # likewise, verifying a random sample of 100 challenges
scripts/run_replay_tests.sh GPU q_prefill q_decode c_keep c_unannounced c_hide c_garbage c_keep_decode   # short runs
CUDA_VISIBLE_DEVICES=GPU python scripts/run_replay.py prove runs/replay_v1/setup/prefill_board_a \
    --trace results/vllm_trace_v1_w30_prefill --workload mixed --setup-only   # memory at setup, the account check
scripts/sanitize_all.sh GPU                       # first: compute-sanitizer on every custom kernel (reduced size)
CUDA_VISIBLE_DEVICES=GPU python scripts/run_harness.py runs/full_a --elements 128 --mid 1 --ws-chain \
    --kind lane128 --meta-chain --prealloc --margin-mib 4 --watch --account-profile auto
python scripts/verify_offline.py runs/full_a/evidence_pressure.json.gz OUT.json \
    --verifier-secret "verifier secret (harness)" --receipt RECEIPT --cid CID        # CPU
CUDA_VISIBLE_DEVICES=GPU python scripts/run_harness.py runs/stall --quick --elements 128 --ws-chain \
    --kind lane128 --meta-chain --prealloc --margin-mib 4 --witness-proc 1 --rounds 6 --policy alternate
CUDA_VISIBLE_DEVICES=GPU python scripts/run_harness.py runs/offline_small --no-weights --workspace-gib 0 --quick \
    --elements 16 --meta-chain --margin-mib 65536 --kind lane128 --evidence-window 30
CUDA_VISIBLE_DEVICES=GPU python scripts/run_harness.py runs/setup/meta_honest_1 --elements 128 --mid 1 --ws-chain \
    --kind lane128 --meta-chain --prealloc --margin-mib 4 --setup-only --account-profile auto
CUDA_VISIBLE_DEVICES=GPU python scripts/attribution_test.py OUT.json     # likewise meta_test.py
scripts/setup_batch.sh GPU setup; scripts/ctx_floor_runs.sh GPU runs/ctx/floor_shard_limits1k 5 --load-shard
python scripts/vllm_trace_v1.py --out results/vllm_trace_v1 --cap-tokens 88416       # vLLM environment from here
python scripts/vllm_weights_cpu.py --out results/vllm_trace_v1_30min/weights_cpu.json
python scripts/vllm_trace_v1.py --out results/vllm_trace_v1_30min --workloads w30 \
    --weights results/vllm_trace_v1_30min/weights_cpu.json --fingerprint 200 --spot 100
scripts/run_config.sh GPU default_r1 --async-scheduling auto --bare --cap-tokens 88416   # each configuration
scripts/run_w30_bare.sh GPU                       # the bare 30-minute runs
```
The receipt is written beside the evidence file (`.receipt`) and into the run's `results.json`; the layout
commitment C_L into `results.json` (and a stall run's `stall.json`), and the opened public record with its salt into
`public_record.json`. The shipped rows' receipts are in their `provenance.json`. The verifier's filler keys come from
`--verifier-secret` (the harness's fixed string) or `--filler-keys FILE`, never from the evidence file; a small image
declares no account profile, so its file is checked with `--no-account`. The previous measurement's rows keep their
setup record (`.setup`, `setup_sha256`), which the shipped verifier no longer reads. Every row
records its exact command, script and module hashes, and versions; the earlier harness rows add `--trace
results/vllm_trace` and their own options.

## Differences from the measured code
- **The revision of 2026-12-15 (night) runs in `scripts/run_replay.py` only**, on the unit traces (rows
  `replay_v1/`). `run_harness.py` and the rows of sections 2–19 keep the protocol before it (draw, commit-update
  openings, no age limit, no events in the chain); the modules they share were changed in place and the older paths
  rechecked (`tests/2026-12-15_replay/`: attribution, metadata, witness, replay and offline tests). In
  `run_replay.py`:
  - the verifier checks every commitment from the first in one pass (SPEC 8.2 starts from the first replayed step,
    with the ledger and map rebuilt there), then replays each challenge's window from the image as it rebuilt it;
  - restores are prefix-cache hits in the same slot, regenerated by the stand-in instead of copied from a host copy;
    a restore into another slot does not occur in the traces and is not implemented;
  - the prover keeps the reset and restore lists, which the verifier compares with the rule's;
  - a forward parks for one challenge; a challenge that arrives after that waits for the step to end;
  - the witness's plan line still carries `m`, as 0 (SPEC 6.5 lists it for the earlier rows only);
  - the decode runs verify a random sample of 100 challenges; the prefill runs and the short runs verify all;
  - the full and short runs' records declare no account profile and their verifier ran no account check. The check
    was added afterwards (2026-12-16): `run_replay.py` now declares the profile measured for its configuration, records
    device memory at setup end, when ready to serve and at the end, and has `--setup-only`; its verifier checks the
    record first. The runs' steps, commitments and challenges are otherwise the same code. The four setup rows
    (`replay_v1/setup/`) ran the current code; `tables.py` section 21 runs the check on the earlier records.
- **Reply is the default since 2026-12-15; hold (SPEC 6.4, amendment 5, superseded) is an option of the stall
  runs.** The full runs' prover does not wait for the draw: the in-process witness draws at once, and the openings are
  built after the step from snapshots and replays. Under `--policy hold` the prover parks until the draw and copies
  the drawn reads out, but the openings are still built the same way; the copied chunks are only compared with them.
  The prover keeping only the drawn checkpoints and their paths, and rebuilding the read bytes from commitments at
  proving time (SPEC 6.4), is not implemented.
- **`draw_timeout_ns` is not implemented** (SPEC 6.4, 15): the harness waits up to 60 s for a draw and stops
  otherwise. No row sets `reply_timeout_ns`, so the witness never logs a challenge as missed.
- **The full runs choose when to challenge** (after each workload, and in chosen steps for the challenges during a
  forward); the witness's Poisson schedule (SPEC 6.1) runs only in the stall runs.
- **Openings are rebuilt by replay.** Old records' openings come from replaying the deterministic stand-in KV rows,
  and workspace bytes from replaying the stand-in forward. A deployment would open from the bytes copied while
  parked plus record trees kept since, and from the inference proof's recomputation.
- **The receipt binds what the verifier does not read.** `verify_offline.py` applies the log's rules (SPEC 8.1) over
  the verified challenge's window; earlier lines are bound only by the receipt. Without it, a changed and resealed
  line outside the window is accepted (`offline_test.py` shows this).
- **`inflight_slots`** is written into every challenge's record and evidence and never read.
- **Decisions of 2026-12-15 (evening).** The current rows (`harness/layout_board_{a,b}`,
  `challenge_stall/layout_r6_1hz_board_{a,b}`, `offline_evidence_layout`, `setup/meta_honest_{1,2}`) and
  `tests/2026-12-15_layout/` were made with them; every other row predates them:
  - **The prover's layout commitment** (SPEC 4) replaced the verifier's setup record below. Evidence format
    `accounting-evidence/2` carries the opened record and its salt and no filler keys; the witness's genesis line
    carries C_L (witness log version 2). The harness's verifier derives its filler keys from a fixed string, so every
    run of the same layout has the same C_L (both boards here); a deployment's verifier draws its key.
  - **One checkpoint buffer, not challenged** (SPEC 3): the region `ckp`, its cheat and the previous response root in
    the witness's view are gone; its 20 MiB went to the pad.
  - **One commit per step** (no `--batch`): the staging buffer and the cheats on grouped commits are gone; the
    attribution test still covers grouped commits.
  - **The engine settings** (row padding, GEMM pieces) are part of the committed record (`verify.ENGINE`).
- **Verifier fixes of 2026-12-15.** The previous measurement (`harness/v1trace_setup_board_{a,b}`,
  `challenge_stall/v1trace_setup_r6_1hz_board_{a,b}`) and `tests/2026-12-15/` were made with them; the rows before
  (`v1trace_board_{a,b}`, `v1trace_r6_1hz_board_{a,b}`, and older) predate them:
  - **The setup record**, superseded the same evening by the layout commitment. `verify_offline.py --setup` checked
    the file's public record and filler keys against the verifier's SHA-256 of them, which `run_harness.py` computed
    at setup and wrote beside the evidence (`.setup`). Every verification in the rows before it (their own and their
    `verify_offline.json`, `offline_evidence`, `offline_verify.json`) took the layout and filler keys from the
    evidence file: a file with a layout the prover chose, under its own filler key, was accepted with its receipt.
  - **Record headers.** The record kernel hashes request, position, token and slot as 32-bit words; `verify.py`
    compared the request id unmasked, so a request id shifted by 2^32 in a KV read's header was accepted and changed
    its label. Header fields outside the 32-bit range are now malformed evidence.
  - **Gates and challenge ids.** A stated gate must be one of the running step's forward (a layer below 64 with a
    place below twice its GEMM pieces or 999, the tail at layer 64, or −1); any integer was accepted. The pieces come
    from the step's token count as the prover cuts them (`act_pieces`). `--cid` rejects a file of another challenge.
    A deeply nested log line raised RecursionError out of the verdict; it is now malformed evidence.
  - **The copy-out under hold** (`copy_reads`) gathered the drawn chunks through the forward's output rows; for a
    challenge at gate −1 (the forward done, the step not committed) the commit then hashed the copied bytes as output
    rows. It now gathers in batches of up to 256 chunks through the record buffers, which the commit refills
    (attribution test section 10). The stall rows since (the previous measurement's and the current) were measured
    with the batched copy-out and had no challenge at gate −1; the copy-out times of the rows before them
    (`v1trace_r6_1hz_board_{a,b}`) were measured with one gather per region, and their one challenge at gate −1
    (board b) was under reply.
  - `run_harness.py --expect-remainder-mib` without a profile and without `--account-tol-mib` failed; the tolerance
    is then `account.TOLERANCE`, the profiles' 2 MiB.
- **Hashed files.** Since 2026-12-15 rows hash every module of this folder they loaded (`rowmeta.src_files()`:
  `src/*.py` and imported scripts, such as `verify_offline.py` in the harness and `src/vllm_obs/` in
  `replay_test.py`), at the start and again at the end; the current rows found no file changed. Earlier,
  `run_harness.py`'s `script_sha256` did not list `verify_offline.py`; the previous measurement's stall rows record
  its hash separately (`imported_not_in_script_sha256`), as does each `verify_offline.json`.
- **The account check's configuration does not include `--limits`.** `account.config_of` takes the stack limit, not
  whether the limits were set: the previous measurement's full runs ran without `--limits` and selected
  `h100nvl_prealloc_lazy_stack1k_batch_meta`, measured with it (`setup/batch_honest_{1,2}`) and without it
  (`harness/final`); the remainder is 1,526.0 MiB in all of them (section 2). The current profile,
  `h100nvl_prealloc_lazy_stack1k_meta`, was derived from it and measured without `--limits`
  (`setup/meta_honest_{1,2}`).
- **Recorded code.** Section 0 of `tables.py` now reads both file-to-hash mappings and individual script hashes
  from the sanitizer and trace summaries. Across the historical and live studies, 234 of 676 row files with
  script hashes match the shipped code in every file they record. All 35 such files from the
  [full replay demo](coverage_lab/DEMO.md) match. The table lists differences by study, including older
  versions of scripts and changes to comments.
  - The live responder added an option to `src/witness_proc.py` for the native thread to read the witness
    socket. The harness keeps the original Python reader by default. The older `replay_v1/` runs,
    `tests/2026-12-15_replay/` and an age-limit analysis record the earlier source. The 22 full and short
    replay runs also record `scripts/run_replay.py` before the account check was added.
  - The harness rows of the layout commitment (`harness/layout_board_{a,b}`, `challenge_stall/layout_r6_1hz_board_{a,b}`,
    `offline_evidence_layout`: 15 row files), `setup/meta_honest_{1,2}` and the five rows in `tests/2026-12-15_layout/`
    record the code before the revision: `src/prover.py`, `verify.py`, `witness.py`, `witness_log.py`, `b3k.py` (its
    self-test only; the kernels are unchanged) and `scripts/witness_test.py` differ. They took their hashes at the start
    and found no file changed by the end (their `provenance.json` copies the run's). `age_limit/age_limit.json` records
    the `scripts/age_limit.py` before the unit analysis was added to it.
  - The previous measurement (`harness/v1trace_setup_board_{a,b}`, `challenge_stall/v1trace_setup_r6_1hz_board_{a,b}`,
    `tests/2026-12-15/`) records the code before the layout commitment (`run_harness.py`, `verify_offline.py`,
    `account.py`, `prover.py`, `verify.py`, `witness.py`, `witness_log.py`, `witness_proc.py` and the tests differ);
    its runs took their hashes at the start and found no file changed by the end.
  - The runs before it: `harness/v1trace_board_b` and its `verify_offline.json` record the code before the
    verifier fixes of 2026-12-15 (`run_harness.py`, `verify_offline.py`, `account.py`, `prover.py`, `rowmeta.py`,
    `verify.py` and `witness_log.py` differ); board b's run took its hashes at the start and found no file changed by
    the end. `harness/v1trace_board_a` and both `challenge_stall/v1trace_r6_1hz` rows record a `run_harness.py` that
    matches no committed version and the `rowmeta.py` before that start-of-run check: they took hashes when each row
    was written. Their results agree with board b's, and with the previous measurement's, within the spread of
    sections 5 and 14.
  - The earlier harness rows, `setup/` (but `meta_honest_{1,2}`), `ctx_floor/`, `tests/`, `pause_graph/`, `relocate.json`,
    `offline_verify.json` and `sanitizer.json` were made with protocol code before the amendments of SPEC 13 (7 or 8
    of their 13 recorded files differ). The CUDA kernels (`src/b3k.py`, `src/chal.py`, `src/chal_kb.py`) are the
    shipped ones in every row that records them. `sanitizer.json` records `scripts/reruns/sanitizer_summary.py`, which
    is not in the checkout; the shipped `scripts/sanitizer_summary.py` has another hash.
  - `offline_evidence` and `challenge_stall/quick_r6_1hz` were made with earlier versions of the prover, witness and
    harness; `offline_evidence`'s file is of format 1, which the shipped verifier rejects (it reads format 2 only).
  - The vLLM rows differ in `vllm_memory.py`, `vllm_trace_v1.py`, `src/vllm_obs/` modules, `prover.py`, `paths.py` or
    `rowmeta.py`; their tables recompute coverage with the shipped `coverage.py`. The baseline and anomaly rows
    record earlier versions of `baseline/*.py`, `run_harness.py` and `prover.py`.
- **The earlier rows' trace.** Their commands name `runs/trace_graphs_r2`, shipped as `results/vllm_trace`
  (`baseline/tables.py` section 2 checks that their vLLM execute times are that trace's). The default trace is now
  `results/vllm_trace_v1`.
- **The earlier `final` row's account check** used a profile without the batching buffer and the prover's metadata
  buffers (FAIL, over by 14.6 MiB); it stays as recorded. `tables.py` section 2 also applies the matching profile.
- **Run folders.** The rows' commands name local run folders under `runs/`; each row folder here is one such run.
  In shipped rows and logs, absolute local paths are replaced by `<STUDY>`, `<POE_MODEL_CACHE>`, `<POE_SCRATCH>`,
  `<VLLM_CACHE_ROOT>` and `<TMPDIR>`.
- **Not shipped:** the full runs' evidence files (23.04 MB each; the previous measurements' 15.13 and 15.12 MB, and
  15.24 and 15.15 MB; SHA-256 in each `provenance.json`), the earlier runs' pickled evidence, and the per-step rows of
  the four survey configurations. Two small evidence files are shipped (`results/offline_evidence_layout/`, format 2,
  current; `results/offline_evidence/`, format 1).
- **Comments left as measured** name working notes not in the repository ("PLAN.md", "the review's cases") or "the
  decode branch", whose BLAKE3 rounds `src/b3k.py` follows (`THIRD_PARTY.md`); they stay so files match the hashes.
- **Rechecks** (`anomalies/`): the forward cost of cutting GEMMs and of gates, the commit time per step and the cost
  per gate were rechecked with interleaved rounds. `tables.py` section 9 and `baseline/tables.py` section 4 still
  print the first values; this README cites the rechecks. Their Nsight reports (local paths) are not shipped.
- **Moved.** Until commit b6af0d8 this folder was `memory_challenges/serving_accounting_protocol/`. Earlier designs
  (keyed workspace fill at each challenge, a challenge beside the forward on a high-priority stream, the ledger root
  committed only at the challenge) were measured and dropped with their code; none of their numbers appear here.
