# Our memory challenge during busy vLLM serving: pausing inference, host and network paths

## Question
The lane chain's memory challenge (mode 15 `nomix_ii`, `../lane_chain/`) answered by a prover that is busy serving
Qwen3-32B-FP8 with vLLM on one H100, with a verifier on the same node (host path only) and on another node (host and
network). Three questions:

1. **How fast can inference be paused** so that the challenge kernel starts at once? Microbenchmarks of the pause
   mechanisms (launch paths, pre-armed launches, cooperative kernels, a second process, green contexts).
2. **What do pause latency and trigger-to-response time look like under realistic serving**, conditioned on the step
   phase at the challenge's arrival (real prose prompts, outputs over 256 tokens, requests ending at different steps)?
3. **What does an interruptible DeepGEMM do to the tail?** vLLM's FP8 GEMM made to yield at tile boundaries (patch r5),
   validated by a standalone kernel suite and then run inside vLLM.

The request was to "pause immediately": not to wait for even one step or layer boundary to finish.

## Answer
- **Launching is cheap; the running kernels decide.** On an idle GPU the challenge starts on all 132 SMs 4.7–7.2 µs
  after the trigger (job 9556). Under load, a new kernel in the same CUDA context waits for SM slots held by the
  inference CTAs already running: for single-wave kernels the last SM starts at 0.96–1.00 × the running kernel's
  remaining time (job 9641). vLLM spends 82–89% of its GPU time in single-wave (persistent) kernels, up to ~3.9 ms long
  (DeepGEMM's FP8 GEMMs, FlashAttention-3; job 9577).
- **In vLLM (job 9647), with the fastest mechanism** (the challenge pre-armed behind `cuStreamWaitValue32`, trigger =
  two host stores): last-SM pause latency median 39.5 µs, p99 1.34 ms; decode-only steps 39.5 µs / 390 µs, mixed
  (chunked prefill + decode) steps 175 µs / 2.9 ms, the prefill-only first step 551 µs (n 12). A graph or plain launch
  from a second thread is ~50 µs slower at the median (90 / 89 µs), because it competes with vLLM's launching thread.
- **Responder inside the vLLM engine (job 9603)**, kernel-socket round trip, median / p99: loopback B = 16 1,864 / 1,876
  µs with the engine idle → 2,048 / 2,758 µs while serving; B = 8 1,009 / 1,022 → 1,158 / 1,865 µs; a verifier on
  another node adds ~0.45–0.5 ms of network round trip while serving (B = 16 busy: 2,513 / 3,362 µs). The tail is
  GPU-side (waiting for SM slots, a slower main kernel beside inference), not host or network. Pause (host receive →
  first challenge CTA), pooled: decode-only 39.7 / 329 µs, mixed 52.5 / 661 µs. Ten challenges per second cost 1.3–1.8%
  of generation throughput, about the challenges' share of GPU time. Every challenge was recomputed bit for bit on
  another H100.
- **Interruptible DeepGEMM (patch r5)** passes a standalone suite over all 47 DeepGEMM instances vLLM uses for
  Qwen3-32B-FP8 (bit-identical outputs with and without pauses, every tile exactly once, PDL chains, CUDA graphs,
  memcheck clean). Inside vLLM (job 9677) it removes the multi-millisecond pause tail: last-SM p99 354 µs over all busy
  triggers (1.34 ms unpatched), mixed steps 43.7 / 257 µs (175 / 2,915), prefill-only 17.8 / 293 µs (551 / 3,093),
  maximum 737 µs, with **outputs identical to unpatched vLLM** (288 / 288 requests, 181,097 tokens) at a **throughput
  cost of 5.3%**. The remaining tail comes from kernels not patched (FlashAttention-3, the BF16 lm_head GEMM). The
  challenge's own hash phase still waits for the running GEMM, so trigger-to-response p99 stays at ~4.5 ms in mixed and
  prefill steps.

## Setup
- **Hardware and software.** One H100 SXM 80 GB (700 W cap), driver 580.173.02. vLLM 0.34.0 in its own venv (Python
  3.12.3, torch 2.14.0+cu130 with CUDA runtime 13.0.96, triton 3.8.0, flashinfer-python 0.7.3, transformers 5.22.2, the
  pip CUDA toolkit with nvcc 13.5.37; installed with `pip install --only-binary=:all: vllm==0.34.0`). The synthetic
  pause benchmarks ran in the repository's main venv (torch 2.14.1+cu130).
- **Model and serving configuration.** `Qwen/Qwen3-32B-FP8` (snapshot aa55da1ecc13), FlashAttention 3, block-FP8 GEMMs
  (FlashInfer for M < 32, vLLM's vendored DeepGEMM for M ≥ 32, with programmatic dependent launch), CUDA graphs
  `FULL_AND_PIECEWISE` with capture sizes 1–128, BF16 KV cache, 96 sequences, chunked prefill with 8,192 batched tokens,
  `--max-model-len 4096`, `--gpu-memory-utilization 0.76`, the model's sampling defaults (temperature 0.6, top-k 20,
  top-p 0.95), torch's caching allocator (`serve_challenge.SERVE_FLAGS`).
- **Challenge.** The lane chain's mode 15 (`../lane_chain/README.md`): per round an FP16 tensor-core op at TN = 8 and
  one keyed 64-bit fold row over the raw FP32 output bits, addresses from the hashes (rule ii), keyed BLAKE3 over the
  16-byte lane records at the end; S = 600 rounds, 4,224 lanes (528 CTAs × 256 threads, 4 CTAs per SM), B = 8 or 16
  blocks of 128 B per step. Idle reference of the lane chain study (job 9121, 48,000 MiB region): B = 8 1,033 µs, B = 16
  1,912 µs.
- **Responder** (`serve_challenge.py`). A vLLM general plugin (`serve_vllm_hooks.py`) starts it in vLLM's engine-core
  process after warm-up and graph capture, so challenge and inference share one CUDA context. It allocates a 16 GiB
  region with `cudaMalloc` (outside torch's allocator) filled with deterministic finite E4M3 codes, captures one CUDA
  graph per B (key from the nonce → main kernel → leaf and tree hash → response, with per-CTA `%globaltimer` stamps) on
  the highest-priority stream, and runs a native C++ thread that busy-polls a UDP socket (kernel receive timestamps),
  launches the graph, spins on a host-mapped completion word and replies.
- **Verifiers** (`serve_verifier.py`, Python standard library only): one on the GPU node (loopback) and one on another
  node of the same cluster over its ordinary Ethernet (UDP ping ~0.58 ms kernel round trip). Each sends a random 64-bit
  nonce, waits for the reply, then waits an exponential time (mean 100 ms in jobs 9603 and 9648, 250 ms in 9562, 50 ms
  in the traced phases) before the next. The primary round trip is from the verifier's kernel software timestamps (TX
  from the error queue, RX `SO_TIMESTAMPNS`).
- **Load** (`serve_load.py`). 96 requests in flight through vLLM's OpenAI server; prompts are consecutive,
  non-overlapping slices of four public-domain novels (the corpus of `../../common/corpus/`),
  64–768 tokens, sent as raw-text completions; `max_tokens` uniform in 257–1,024; EOS allowed. In job 9603, 5,550
  requests completed: 7 by EOS, 5,543 by length (completions median 638 tokens), so requests end at different steps by
  their `max_tokens`; 95.6 running, 0 waiting, KV cache 73–74%, no preemptions.
- **Step timeline.** The plugin stamps `%globaltimer` before every `Worker.execute_model` and after `sample_tokens` (a
  one-thread kernel on vLLM's stream into a host-mapped ring) and records each step's composition from the scheduler
  output: running and waiting requests, prefill tokens, decode requests, requests finished. A challenge's arrival is its
  host receive stamp mapped to the GPU clock (per-challenge local fit of the calibration stamps; ±3.4 µs systematic on
  every split between host and GPU stamps). For 200 challenges per run a CUPTI kernel trace (torch.profiler) names the
  vLLM kernels running at arrival.
- **Run plan (job 9603).** Idle phases (vLLM loaded, no requests; 300 challenges per verifier and B), 120 s warm-up, 150
  s load only, busy phases (1,500 challenges per verifier and B at ~10 per second, pings), 150 s load only, then the
  traced part. Job 9562 ran the same responder without vLLM (GPU idle, 500 per point). Job 9648 repeated 9603 with the
  carveout change (below). Verification: every challenge recomputed on a different H100 (jobs 9576, 9604, 9649, 9650:
  2,000 + 4,000 + 7,400 + 7,400 challenges, all bit-identical; saved lane-record sets compared bit for bit; region
  checksum equal; sampled lanes replayed on the host).
- **Pause benchmarks** (`pause_bench.py`, `pause_vllm.py`). Pause latency = trigger (the host thread enters the trigger
  call with the nonce; CLOCK_MONOTONIC) → challenge CTA start on `%globaltimer`, per SM; reported for the first, median
  and last SM (last SM = all 132 SMs running the challenge). Host ↔ GPU offset from idle ping-pong calibrations,
  interpolated per trigger (in vLLM recalibrated every 1.5 s inside the waves: CUPTI tracing moves the offset by 10–16
  µs). Synthetic workloads at Qwen3-32B shapes, each step a CUDA graph on a low-priority stream: FP8 decode GEMMs
  (`torch._scaled_mm`, M 64), FP8 prefill GEMMs (M 4,096), SDPA attention for decode and prefill, a persistent FP16 GEMM
  (CTAs live for the whole kernel); triggers at random times inside the steps. vLLM runs in-process (`LLM.generate`, the
  serving configuration above) with the same corpus (prompts 128–1,280 tokens as token ids, `max_tokens` 257–1,024,
  seeded sampling): a 288-request wave untraced and a 160-request wave traced, triggers from a second thread; all 448
  requests ended by length.

**Choices and departures, as measured:**
- The challenge reads a 16 GiB filler region allocated next to vLLM on the same GPU, not vLLM's weights and KV cache:
  the timing of random 128-byte chained reads does not depend on the content, and covering the weights and KV cache
  needs a layout protocol that was out of scope. 16 GiB instead of the lane chain's 48,000 MiB, because the 32B weights
  and the KV cache need the rest; the 16 GiB region makes the main kernel 3.6–4.2% faster than job 9121 (fewer TLB
  misses, no L2 flush, nvcc 13.5 instead of 13.4; not isolated).
- vLLM was brought up first with `Qwen/Qwen3-1.7B-FP8` and with the 32B architecture at 2 layers and dummy weights
  (every FP8 GEMM shape, attention shape and capture size of the measurement).
- The first serving run (job 9563: random token ids, `ignore_eos`, 64–448 output tokens, temperature 1, no step
  timeline) is preliminary only; its summary is kept in `results/serve/9563_serve/`.
- The challenge extension is built with the vLLM venv's pip CUDA toolkit (through a `CUDA_HOME` overlay of symlinks that
  adds `lib64` and unversioned library names, `serve_challenge.cuda_home_overlay()`), so that it links against the same
  CUDA runtime as vLLM's torch.
- The main kernel has no per-CTA end stamp (it made B = 16 spill): "challenge kernel" = first CTA start → start of the
  leaf hash kernel (includes one kernel boundary, ~1–3 µs).
- Challenges are a renewal process (an exponential wait after each reply), one at a time; the responder busy-polls (one
  CPU core at 100%), which measures the shortest host path.
- The serving responder launches a CUDA graph; the pre-armed mechanism, measured ~50 µs faster in vLLM, was not
  integrated into it.
- The serving study and the pause study ran different loads (OpenAI server, 64–768-token prompts, continuous; in-process
  waves, 128–1,280-token prompts); both start their corpus slices at token 0 (separate servers, no prefix sharing).
- Under compute-sanitizer the vLLM server ran with torch's caching allocator (vLLM's CUDA-graph capture needs it), and
  challenges were sent only while vLLM was idle: under memcheck, CUDA calls from two host threads of one process
  deadlocked (bring-ups 9518, 9540, 9551; no fault). The concurrent case and CUPTI ran only at full speed.
- Memcheck with the uncached allocator found a 12-byte over-read in vLLM's vendored DeepGEMM `sm90_fp8_gemm_1d2d` (a
  640-byte TMA read of a 628-byte scale buffer at N 10,240, K 5,120, small M, during vLLM's DeepGEMM warm-up). It is
  read-only and stays inside the 1,024-byte block of torch's caching allocator; the code therefore refuses to run vLLM
  at full speed with `PYTORCH_NO_CUDA_MEMORY_CACHING` or a non-default `PYTORCH_CUDA_ALLOC_CONF`.

## 1. Pause mechanisms
Mechanisms (`pause_bench.Pauser.mech`): **plain** = three kernel launches on the highest-priority stream at the trigger;
**graph** = one launch of a pre-instantiated CUDA graph (nonce in host-mapped memory); **armspin** = pre-armed: a
one-thread kernel spins on a host-mapped go word, the challenge queued behind it; **armwait** = pre-armed with
`cuStreamWaitValue32` on the go word (no SM held while armed); the armed trigger is two host stores. Further:
**cooperative** = the inference kernel polls a pause flag at tile boundaries and exits, with tiles from an atomic
counter and an oversubscribed grid so that queued CTAs finish the remaining tiles after the challenge (no work lost or
redone); **second process** (driver time-slicing); **green contexts** (an SM partition).

Last-SM pause latency, median / p99 in µs, B = 8 (`pause_table.py` on the JSONs named; 120 triggers per cell unless
stated):

| workload | plain | graph | armspin | armwait | job |
|---|---|---|---|---|---|
| idle GPU | 7.2 / 10 | 6.0 / 8 | 4.7 / 6 | 6.5 / 11 | 9556 |
| FP8 decode GEMMs (M 64) | 40.7 / 110 | 39.9 / 112 | 35.9 / 106 | 39.2 / 105 | 9641 |
| attention, decode | 35.9 / 68 | 36.6 / 66 | 54.2 / 64 | 32.4 / 62 | 9641 |
| attention, prefill (multi-wave) | 46.3 / 60 | 45.5 / 55 | 45.5 / 54 | 42.8 / 57 | 9641 |
| cuBLAS FP8 prefill GEMMs (1.6 ms ops) | 465 / 1,671 | 455 / 1,708 | 384 / 1,659 | 511 / 1,709 | 9641 |
| persistent FP16 GEMM (2.0 ms ops) | 1,082 / 1,907 | 879 / 1,956 | 1,043 / 1,861 | 837 / 1,807 | 9641 |
| same GEMM, K 5120, cooperative | 100 / 175 | 106 / 191 | 103 / 180 | 113 / 184 | 9643 |
| same GEMM, K 5120, not cooperative | 951 / 1,978 | 1,064 / 1,877 | 1,031 / 1,856 | 1,011 / 1,920 | 9643 |
| same GEMM, K 1280, cooperative | 37 / 56 | 41 / 63 | 37 / 53 | 37 / 57 | 9643 |
| same GEMM, K 1280, not cooperative | 241 / 500 | 252 / 510 | 224 / 505 | 229 / 515 | 9643 |
| second process: FP8 decode (100 triggers) | 1,118 / 2,223 | 1,453 / 2,297 | 641 / 2,260 | 1,308 / 2,258 | 9559 |
| vLLM, engine idle (40) | 6.9 / 12 | 5.9 / 17 | – | 7.3 / 11 | 9647 |
| vLLM, busy (1,731–1,797) | 88.8 / 2,199 | 90.0 / 2,134 | – | 39.5 / 1,335 | 9647 |

- **Single-wave kernels set the latency** (`pause_phase.py` on job 9641's rows): last SM = 0.96–1.00 × the running op's
  remaining time (r 0.95–1.00) for the cuBLAS FP8 prefill GEMMs and the persistent GEMM; for multi-wave flash attention
  the latency is 42–46 µs wherever the trigger lands (slope 0.01–0.02).
- **Cooperative preemption** removes that dependence: one tile instead of the whole kernel (100–113 µs at K 5,120, 37–41
  µs at K 1,280), outputs bit-identical, no tile lost or redone, GEMM cost −0.1 to +1.1%. It needs the challenge kernels
  and the GEMM to prefer the same shared-memory carveout (100%): with the driver default the challenge's hash kernels
  waited for whole SMs to drain, challenge total − main kernel 0.27–1.07 ms (job 9569) against 58–66 µs with carveout
  100 (job 9585; `pause_table.py`), so the cooperative cells run with carveout 100.
- **Second process** (driver time-slicing): 0.2–1.5 ms median, 2.2–2.4 ms p99 over the workloads (job 9559; the time
  slice is root-only to change); armspin there costs the other process 86–127%. **Green contexts** (job 9558): the
  challenge starts 22 µs after the trigger on an idle partition, but runs 4.3× (32 SMs) to 8.8× (16 SMs) slower and the
  inference loses 19–20%.
- **Standing cost of staying armed:** armwait +0.9–1.0% on the launch-bound synthetic FP8 decode, within noise elsewhere
  (−1.6 to +1.3%; jobs 9556, 9641), +0.24% in vLLM (job 9647, a whole generate call armed); armspin +9% on the full-grid
  FP8 prefill GEMMs.

**vLLM by serving phase at arrival** (job 9647; `pause_phase.py results/pause/9647_vllm_pause.csv`; last-SM latency and
trigger → response, µs):

| phase at arrival | mechanism | n | last SM median | p99 | max | trigger → response median | p99 |
|---|---|---|---|---|---|---|---|
| decode-only step | armwait | 1,159 | 39.5 | 390 | 524 | 1,110 | 1,451 |
| mixed step (prefill chunk + decodes) | armwait | 419 | 175 | 2,915 | 3,291 | 1,588 | 4,438 |
| prefill-only step (first step of a wave) | armwait | 12 | 551 | 3,093 | 3,194 | 3,240 | 4,592 |
| after a wave's last step (engine idle) | armwait | 207 | 7.2 | 11.9 | 12.1 | 999 | 1,006 |
| decode-only step | graph / plain | 1,133 / 1,144 | 87.6 / 87.9 | 1,643 / 1,290 | | | |
| mixed step | graph / plain | 405 / 391 | 221 / 220 | 3,095 / 3,080 | | | |

- At a running vLLM kernel (traced wave, armwait): last SM = 8.9 µs + 0.80 × the remaining time of the longest-running
  kernel (r 0.88, n 603). By kernel class at arrival: FP8 GEMM (DeepGEMM) 46.5 / 2,287 µs, attention 56.6 / 215 µs,
  other GEMMs (the BF16 lm_head) 295 / 495 µs.
- Inference after a pause resumes correctly (the untraced wave's 288 outputs are identical to a reference generate
  without triggers, seeded sampling); the cost to vLLM is about the challenges' own GPU time: +4.6% generate time at a
  4.1% challenge duty (untraced wave).

## 2. The challenge during busy serving
**Round trip** (kernel socket timestamps, µs, median / p99; `serve_analyze.py`, saved as `results/serve/*/analysis.txt`,
reprinted by `serving_tables.py analysis`):

| state | loopback B = 8 | loopback B = 16 | remote B = 8 | remote B = 16 | ping loopback / remote |
|---|---|---|---|---|---|
| GPU idle, no vLLM (job 9562; 500 each) | 1,016 / 1,038 | 1,869 / 1,890 | 1,537 / 1,706 | 2,446 / 2,647 | 16.3 / 582 |
| vLLM loaded, engine idle (9603; 300 each) | 1,009 / 1,022 | 1,864 / 1,876 | 1,584 / 1,740 | 2,407 / 2,537 | 15.3 / 596 |
| busy serving (9603; 1,500 each) | 1,158 / 1,865 | 2,048 / 2,758 | 1,673 / 2,417 | 2,513 / 3,362 | 11.2 / 592 |

**Step mix** (37,398 stamped steps; `serving_tables.py serve`): decode-only 32,234 steps (median 23.9 ms), 70% of the
time; mixed 5,163 steps (median 57.1 ms), 30%; one prefill-only step (the first); gaps between steps median 3.9 µs,
0.17% of the time. With chunked prefill under continuous load every prefill chunk rides with the running decodes, so
there is no separate "between prefill and decode" phase. Challenges fell into the classes in the same shares: 4,144
decode, 1,844 mixed, 12 between steps, 0 prefill-only, of 6,000 busy challenges.

**Pause by step class at arrival** (arrival a = the responder's kernel receive stamp on the GPU clock; pause = a → first
CTA of the main challenge kernel, and a → last CTA; µs):

| state, class at a | verifier, B | n | pause first median | p90 | p99 | pause last median | p99 | round trip median | p99 |
|---|---|---|---|---|---|---|---|---|---|
| engine idle | loopback, 8 / 16 | 300 / 300 | 18.2 / 16.8 | 19.7 / 20.0 | 24.9 / 23.9 | 18.4 / 17.0 | 24.9 / 23.9 | 1,009 / 1,864 | 1,022 / 1,876 |
| engine idle | remote, 8 / 16 | 300 / 300 | 31.5 / 24.3 | 32.5 / 33.3 | 37.6 / 45.4 | 31.5 / 24.6 | 37.9 / 45.4 | 1,584 / 2,407 | 1,740 / 2,537 |
| busy, decode-only | loopback, 8 / 16 | 990 / 1,059 | 32.5 / 25.6 | 104 / 91 | 339 / 265 | 56.3 / 51.2 | 413 / 336 | 1,144 / 2,033 | 1,511 / 2,705 |
| busy, decode-only | remote, 8 / 16 | 1,020 / 1,075 | 46.8 / 44.8 | 112 / 106 | 308 / 405 | 70.1 / 68.6 | 390 / 488 | 1,652 / 2,490 | 2,006 / 3,218 |
| busy, mixed | loopback, 8 / 16 | 507 / 439 | 46.3 / 39.7 | 360 / 278 | 643 / 525 | 102 / 107 | 807 / 661 | 1,224 / 2,124 | 1,950 / 2,923 |
| busy, mixed | remote, 8 / 16 | 479 / 419 | 59.1 / 54.8 | 356 / 369 | 673 / 668 | 116 / 127 | 820 / 842 | 1,773 / 2,619 | 2,506 / 3,476 |

- Pooled over B and verifier (`serving_tables.py serve`): decode-only 39.7 / p90 103 / p99 329 µs, mixed 52.5 / 335 /
  661 µs, between steps (n 12) 37.4 / 49 / 54 µs.
- Position in the step: arrivals in the last third of a decode step, where the sampler and the start of the next step
  follow, have p99 474 µs against 134–140 µs earlier; no dependence in mixed steps (p99 608–673 µs). Requests finishing
  in the step of arrival make no difference (decode p99 302 vs 327 µs; mixed 544 vs 662 µs, n 265 vs 1,579).

**Where the time goes**, busy loopback B = 16, median (p99) µs: host receive → graph launch 8.6 (18), launch → graph
begin 7.9 (110), graph begin → first CTA 3.9 (426), CTA start spread 12.8 (188), challenge kernel 1,934 (2,639; 1,816
with the engine idle), response hash 40.5 (139; 23.9 idle), device → host 6.4 (11). Under load the challenge waits for
SM slots twice, before the graph's first kernel (p99 ~110 µs) and before its main kernel (p99 426–497 µs), and the main
kernel runs 6–7% slower at the median and 45–53% slower at p99 (B = 16 / 8) beside the inference CTAs that keep running.
The remote verifier adds ~15 µs of host receive time and the network round trip (remote kernel round trip minus the
responder's own time): 0.44–0.49 ms while serving, 0.51–0.57 ms with vLLM idle or absent.

**Kernel at arrival** (CUPTI trace aligned to `%globaltimer` through the 1,420 step-stamp kernels, residual 0.25 µs; 200
traced challenges; "remaining" = time left in the longest-running vLLM kernel at a; µs):

| B | kernel class at a | n | remaining at a, median | p90 | max | pause first median | p90 | max |
|---|---|---|---|---|---|---|---|---|
| 8 | GEMM (DeepGEMM gate/up N 51,200 ×37, down K 25,600 ×18, nvjet ×4, qkv ×3) | 65 | 68.1 | 526 | 644 | 41.2 | 453 | 1,328 |
| 8 | attention (FlashAttention-3) | 25 | 42.8 | 83.0 | 108 | 48.1 | 346 | 843 |
| 16 | GEMM | 64 | 46.2 | 283 | 535 | 58.9 | 496 | 1,148 |
| 16 | attention | 28 | 50.7 | 96.5 | 113 | 55.7 | 928 | 1,665 |

A long DeepGEMM kernel at arrival explains pauses up to its remaining time (max 644 µs). FlashAttention-3 at arrival has
at most 113 µs left, yet the pause reaches 0.84–1.66 ms; the likely cause, not isolated, is that the kernels launched
after it with programmatic dependent launch take the freed SMs first. Tracing itself delays launches (launch → graph
begin p99 0.78–1.46 ms traced vs ~110 µs untraced), so the traced phases serve only this attribution.

**Throughput** (engine counters every 0.5 s): load only 3,262 and 3,267 generated tokens/s (two 150 s windows); with 10
challenges/s 3,214 / 3,206 (B = 16, loopback / remote) and 3,221 / 3,205 (B = 8): −1.3 to −1.8%, about the GPU time the
challenges take (1–2 ms each). Pings alone −0.4 to −0.9%; CUPTI tracing −3.1%.

**Carveout A/B** (job 9648 = 9603 with shared-memory carveout 100 on every challenge kernel; same GPU and load seed;
`serve_ab.py`, output `results/serve/ab_9603_vs_9648.txt`): the B = 16 main kernel became 3.5% slower (1,816 → 1,879 µs
with the engine idle, +51 µs at the busy median), B = 8 unchanged; the response hash stayed at ~40 / ~140 µs median /
p99 (only its maximum fell, 349 → 156 µs); pause latency showed no consistent change (decode p99 down in three of four
cells, mixed p99 up in two); throughput the same. No gain for this responder. The remote rows of the A/B are confounded
by a slower network path during 9648.

## 3. Interruptible DeepGEMM
**The patch** (`deepgemm_interruptible_1d2d.cuh`, `deepgemm_interruptible_sched.cuh`; diffs against the upstream files
in `deepgemm_patch/`). A private copy of `deep_gemm::sm90_fp8_gemm_1d2d_impl` and its scheduler as vendored in vLLM
0.34.0 (DeepGEMM 2.8.1; upstream sha256 `fe9a88b1a2cc…` and `7b53d5a937bd…`); vLLM's venv is not modified. The TMA
producer of cluster rank 0 takes a cluster ticket from an atomic counter per tile (same CTA pairs as the static
schedule) and passes it to rank 1 through distributed shared memory; at every tile boundary rank 0 reads the pause flag
that the armwait trigger sets. The grid is oversubscribed (4 × 132 CTAs, reserve 132) so that CTAs which start after the
challenge finish the remaining tiles. Rules of revision r5: a CTA leaves at a tile boundary only once the challenge has
started (if the reserve rule allows), or as one of at most `reserve` fallback exits per pause after 15 µs without a
started challenge; it waits (bounded, 50 ms) only while the challenge is fully resident; otherwise it keeps computing.
Control words are touched only after `cudaGridDependencySynchronize()` and are reset by the launch's last CTA (safe in
PDL chains and CUDA graphs). Upstream traps and device asserts were removed from the two copies (the `shape_n % 8` check
moved to the host). Not ported: the hash-phase yield of the synthetic cooperative GEMM.

Revisions: r1 and r2 failed the suite at full speed with pause-wait timeouts (r1: CTAs used up the reserve before the
challenge was launched and then waited on every SM; r2: CTAs that started after the last tile was taken waited instead
of exiting); r3 passed the suite, but in vLLM (job 9666) 8 of 2,543 traced triggers
stalled at the 50 ms wait bound (0 of 2,862 untraced; `serving_tables.py r3` with the asset); r4 (no exit before the
challenge starts) passed but lost the preemption (median of medians 51.8 vs 41.1 µs unpatched); **r5** is the final
revision, below.

**Standalone suite** (job 9676: a memcheck pass, then full speed; `deepgemm_suite_table.py 9676`, `serving_tables.py
suite`). Instances: for each of the four Qwen3-32B-FP8 GEMM shapes, DeepGEMM's own host code is captured at every M from
32 to 8,192 and the kernel it picks is read from the capture: 47 instances (qkv 10, o 15, gate_up 7, down 15; BM 32–256,
BN 48–192, multicast 1 or 2). Per instance the smallest M, the largest M and the first M that is not a multiple of BM:
90 instance-M tests. Checks: (1) without a pause, bit-identical to the unpatched kernel three times, every tile exactly
once, float64 reference; (2) pauses early, mid, late, random and repeated (3 per sequence), outputs bit-identical, every
challenge response verified; (3) a PDL chain paused mid-chain; (4) a CUDA graph with the oversubscribed grid as a static
node, replayed without and with a pause; (5) determinism; (6) pause latency against the unpatched kernel (12 random
triggers each); (7) memcheck on every patched path at the smallest M; plus the vLLM launch path (a captured launch
retargeted to other tensors must equal DeepGEMM's own parameters byte for byte, and its output must be bit-identical).

- **All 90 tests pass every check;** memcheck 47 / 47 instances clean (scale buffers padded by 64 KB, which also hides
  the upstream 12-byte over-read); float64 max relative error 3.2e-3 (BF16 output rounding); 2,970 / 2,970 challenge
  responses correct; no wait or mailbox timeouts.
- Kernel time patched / unpatched: median 1.081 (0.868–1.375). Small GEMMs (18–35 µs) pay +6–9 µs (396 extra CTAs that
  start and exit, tickets, mailbox); long ones +5–6%; the BN 192 instances at large M get faster (0.87–0.95).
- Last-SM pause latency (median of per-test medians; worst per-test p99), µs:

| shape | tests | patched median | unpatched median | patched worst p99 | unpatched worst p99 |
|---|---|---|---|---|---|
| qkv | 19 | 22.9 | 31.9 | 62 | 574 |
| o | 29 | 26.5 | 26.8 | 95 | 774 |
| gate_up | 13 | 36.8 | 74.8 | 73 | 2,535 |
| down | 29 | 68.0 | 82.1 | 300 | 2,881 |
| all | 90 | 33.4 | 46.4 | 300 | 2,881 |

**Inside vLLM** (job 9677; `deepgemm_vllm_compare.py 9677 9647`). vLLM's `fp8_gemm_nt` is replaced in-process
(`pause_vllm.DGPatch`): for each new combination of shapes, strides and dtypes DeepGEMM's own call is captured once into
a side graph (nothing runs) and becomes a template; every call then retargets the template to its tensors and launches
the patched kernel, also inside vLLM's CUDA-graph captures. The same corpus load as job 9647, armwait only, 5,345
triggers; an unpatched reference leg runs first in a child process of the same job.
- **Correctness:** 166,400 / 166,400 DeepGEMM calls patched (including those captured into vLLM's CUDA graphs at
  start-up), 976 templates, 948 checked bit-identical against DeepGEMM's own kernel, 0 mismatches; **outputs identical
  to unpatched vLLM**: 288 / 288 requests and 181,097 / 181,097 tokens in both patched repetitions (same KV blocks,
  1,616); 81 responses rechecked, 0 errors.
- **Throughput:** reference generate 81.78 s patched vs 77.69 s unpatched, **+5.3%** (+3.8% for the untraced wave with
  triggers against its own reference; 9647: +4.6%). Challenge main kernel busy / idle 1.009 (unpatched 1.032).
- **Pause latency** (last SM; trigger → response), µs:

| phase or kernel at arrival | n 9647 / 9677 | last SM median / p99, unpatched (9647) | patched (9677) | trigger → response median / p99, unpatched | patched |
|---|---|---|---|---|---|
| all busy triggers | 1,797 / 5,345 | 39.5 / 1,336 | 32.8 / 354 (max 737) | 1,128 / 3,431 | 1,069 / 3,445 |
| decode-only step | 1,159 / 3,513 | 39.5 / 390 | 34.1 / 407 | 1,110 / 1,451 | 1,059 / 1,482 |
| mixed step | 419 / 1,221 | 175 / 2,915 | 43.7 / 257 | 1,588 / 4,438 | 1,307 / 4,519 |
| prefill-only step | 12 / 38 | 551 / 3,093 | 17.8 / 293 | 3,240 / 4,592 | 1,774 / 4,399 |
| engine idle (after a wave) | 207 / 573 | 7.2 / 11.9 | 9.3 / 14.0 | 999 / 1,006 | 1,001 / 1,008 |
| kernel: FP8 GEMM | 399 / 1,193 | 46.5 / 2,287 | 34.0 / 213 | | |
| kernel: attention (not patched) | 143 / 437 | 56.6 / 215 | 56.0 / 234 | | |
| kernel: other GEMM (BF16 lm_head; not patched) | 16 / 36 | 295 / 495 | 353 / 543 | | |

The last-SM latency no longer depends on the remaining time of the running kernel (slope 0.00, r −0.04, n 1,808, against
0.80 unpatched); no trigger took more than 1 ms, and r3's 50 ms stalls are gone.

**Expectation (written before the build) vs outcome.** From the synthetic cooperative GEMM the expectation was a pause
bound of one output tile (~0.01–0.1 ms at these shapes) and a cost of +0.0–1.5%. Outcome: at a running FP8 GEMM the
last-SM pause is 34 µs at the median, within that bound, and 213 µs at p99 (unpatched 2.3 ms), above it (not analysed
further). The cost is higher than expected: ×1.08 kernel time (median) in the suite and +5.3% on vLLM's generate time,
consistent with the +6–9 µs that each short GEMM pays for the 396 spare CTAs.

## Caveats
- **The hash phase still waits.** After the main kernel, the challenge's leaf and tree hash kernels queue behind the
  running GEMM's CTAs (the hash-phase yield of the synthetic cooperative GEMM was not ported), so trigger-to-response
  p99 is still ~4.5 ms in mixed and prefill-only steps (mixed 1,307 / 4,519 µs median / p99) although the main kernel
  starts within 0.3 ms.
- The challenge reads a filler region beside vLLM, not vLLM's weights and KV cache (see Setup).
- One GPU, one load per study. Prefill-only steps exist only at the start of a wave (n 12 and 38 in the pause runs, 0 in
  the serving run); between-steps arrivals are rare under continuous load (12 and 7 of 6,000 in 9603 and 9648; ~50,000
  random arrivals per cell would give 100). Requests rarely end by EOS (7 of 5,550; 0 of 448 in the pause runs), so they
  end early only by their `max_tokens`.
- The traced phases perturb timing (launch delays, −3% throughput), and in the pause runs the trace dropped ~24% of the
  kernel records (1.9 M kernels in 67 s): kernel-at-arrival tags are a sample.
- FlashAttention-3 at arrival with ≤ 113 µs left, yet pauses up to 1.7 ms: not explained (PDL successors suspected).
- Host outliers: 3 of 14,800 challenges in 9603 / 9648 took 7–16 ms, all in host receive → launch (the busy-polling
  responder thread was not pinned and shared the job's 8 CPUs with vLLM and the load client).
- Clock mapping: every split between a host stamp and a GPU stamp carries up to ±3.4 µs systematic (midpoint convention
  of the calibration bounds); durations within the GPU or within the host do not.
- Interruptible DeepGEMM: the vLLM wrapper (`pause_vllm.DGPatch`) never ran under memcheck (its GPU path did, through
  the suite's retarget test); the suite's memcheck ran at each instance's smallest M; the throughput cost is measured on
  the reference generate; at most ~3 fast pauses per GEMM launch (the spare grid); FlashAttention-3 (needs a source
  rebuild) and the cuBLAS lm_head GEMM are not patched.
- armspin, the second process and green contexts were not rerun with the corpus load; the serving responder uses graph
  launch, not armwait.
- The remote verifier ran on a CPU node of the same cluster over its ordinary Ethernet, not a tuned datacenter network.
- Analysis numerics: `serve_analyze.py` fits the trace alignment on absolute nanoseconds (~1.8e18), where float64
  resolves 256 ns; with numpy 2.3.5 (the vLLM venv, as measured) it reproduces the saved outputs bit for bit, with numpy
  2.5.4 the kernel-at-arrival "remaining" values of job 9603 move by 0.26–0.5 µs.

## How to rerun
From the repository root with `PYTHONPATH=.`, on one H100 80 GB. Placeholders (README of the repository,
"Placeholders"): `POE_MODEL_CACHE` (with `Qwen/Qwen3-32B-FP8`, and `Qwen/Qwen3-1.7B-FP8` for `check`) and a new one,
**`POE_VLLM_VENV`**: the root of a Python 3.12 venv with `vllm==0.34.0` (torch 2.14.0+cu130 and the pip CUDA toolkit
come with it). `serve_challenge.py` re-executes itself with that venv's python. The prompt text is `common/corpus/`. CUDA code is compiled on first use into `build/` next to the
sources (nvcc and ninja on `PATH` for `pause_bench.py`; the serving study uses the venv's own nvcc).
```bash
# serving: bring-up first (challenge kernels, graphs, UDP path, then vLLM 1.7B and the 2-layer 32B with the responder)
python memory_challenges/serving/serve_challenge.py check
# remote verifier, on another node (Python >= 3.8, no packages): note its host and port
python3 memory_challenges/serving/serve_verifier.py agent --bind 0.0.0.0 --port 47813 --max-seconds 18000
python memory_challenges/serving/serve_challenge.py idle --remote HOST:47813            # as job 9562
CRS_CARVEOUT=-1 python memory_challenges/serving/serve_challenge.py serve --remote HOST:47813   # as 9603 (~25 min)
python memory_challenges/serving/serve_challenge.py serve --remote HOST:47813           # as job 9648 (carveout 100)
python memory_challenges/serving/serve_challenge.py verify <JOB>_serve                  # on another H100
# pause mechanisms (main venv; the vLLM leg of check runs under <POE_VLLM_VENV>)
python memory_challenges/serving/pause_bench.py check
python memory_challenges/serving/pause_bench.py bench --n 120                            # as 9556 / 9641
python memory_challenges/serving/pause_bench.py coop --n 120 --carveout 100              # as 9643
python memory_challenges/serving/pause_bench.py twoproc --n 100                          # as 9559
python memory_challenges/serving/pause_bench.py green --n 100                            # as 9558
$POE_VLLM_VENV/bin/python memory_challenges/serving/pause_vllm.py pause --mechs armwait,graph,plain \
    --carveout 100                                                                        # as 9647
# interruptible DeepGEMM: the suite, then vLLM with the patch (unpatched child leg first)
$POE_VLLM_VENV/bin/python memory_challenges/serving/pause_bench.py dg                    # as 9676 (= check --suite dg)
$POE_VLLM_VENV/bin/python memory_challenges/serving/pause_vllm.py pause --mechs armwait --carveout 100 \
    --dgpatch 1 --skip_hold 1                                                             # as 9677
```
- Keep `pause_vllm.py pause` at its default request counts (`--n_untraced 288 --n_traced 160`). In the release's smoke
  test, the run above reproduced job 9677 (all 288 requests token-identical to the unpatched leg, walls within 1%), but
  two runs with much smaller counts (`--n_untraced 32 --n_traced 16`) never finished their traced wave; not
  investigated.
- Optionally run each `check` (and `dg`) first under `compute-sanitizer --tool memcheck --target-processes all` with
  `HK_SANITIZE=1` and `PYTORCH_NO_CUDA_MEMORY_CACHING=1`, as measured: the code then shrinks the regions, keeps the vLLM
  processes on the caching allocator, sends no challenge while vLLM steps run and skips CUPTI.
- The suite compiles the 51 patched instances from a per-process snapshot of the two patch headers
  (`build/pause/dg/jobs/`); the list of instances comes from vLLM's DeepGEMM cache (`$VLLM_CACHE_ROOT/deep_gemm`,
  default `~/.cache/vllm/deep_gemm`), which a vLLM start-up fills; missing instances are compiled on demand.
- `serve_challenge.py check --challenge-only` runs only the challenge part (kernels against the host replay, graphs,
  UDP path, the 16 GiB region; no vLLM). Without `--remote`, `idle` and `serve` run the loopback phases only.
- Never call a device-wide synchronize while a Pauser is armed (it would wait for the armed stream).

Tables, on the CPU from the rows in git (seconds; numpy, and pandas for `serve_ab.py`):
```bash
python memory_challenges/serving/serving_tables.py           # step mix, pooled pauses, position, profile, suite
python memory_challenges/serving/serving_tables.py analysis  # serve_analyze's tables of 9562 / 9563 / 9603 / 9648
python memory_challenges/serving/serve_ab.py 9603_serve 9648_serve
python memory_challenges/serving/pause_table.py results/pause/9556_bench_B8.json results/pause/9641_bench_B8.json \
    results/pause/9643_coop_B8.json results/pause/9569_coop_B8.json results/pause/9585_coop_B8.json \
    results/pause/9559_twoproc_B8.json results/pause/9558_green_B8.json results/pause/9647_vllm_pause.json
python memory_challenges/serving/pause_phase.py results/pause/9641_bench_B8.csv results/pause/9647_vllm_pause.csv \
    results/pause/9677_vllm_pause.csv
python memory_challenges/serving/deepgemm_suite_table.py 9676
python memory_challenges/serving/deepgemm_vllm_compare.py 9677 9647
# with the release asset unpacked (tar -xzf serving.tar.gz -C memory_challenges/serving): the full analysis from the
# raw records (rewrites summary.json, breakdown.csv; identical with numpy 2.3.5), and r3's stalls
$POE_VLLM_VENV/bin/python memory_challenges/serving/serve_analyze.py 9562_idle 9563_serve 9603_serve 9648_serve
python memory_challenges/serving/serving_tables.py r3
```

## Files
| File (public) | Private name (in the rows) | What it is |
|---|---|---|
| `serve_challenge.py` | `cr_serve.py` | responder, vLLM start-up, verifier phases, `check` / `idle` / `serve` / `verify` |
| `serve_challenge_glue.cuh`, `serve_challenge_bind.cuh` | `cr_serve_glue.cuh`, `cr_serve_bind.cuh` | wrapper kernels, filler, graphs, the native UDP responder thread; torch bindings |
| `serve_challenge_kernels.cuh` | `cr_serve_kernels.cuh` | the lane chain's kernels with three qualifier lines changed (kernels → device functions called by the wrappers) |
| `serve_challenge_ref.py` | `cr_serve_ref.py` | host reference of mode 15, functions copied verbatim from the lane chain's module |
| `serve_vllm_hooks.py` | `cr_serve_vllm.py` | vLLM general plugin: starts the responder in the engine core; step timeline; CUPTI trace control |
| `serve_verifier.py`, `serve_load.py` | `cr_serve_bench_verifier.py`, `cr_serve_bench_load.py` | UDP verifier and agent (stdlib); corpus load client |
| `serve_analyze.py`, `serve_ab.py` | `cr_serve_bench_analyze.py`, `cr_serve_bench_ab.py` | analysis of a run (CPU); A/B table |
| `pause_bench.py`, `pause_kernels.cuh` | `cr_pause.py`, `cr_pause_kernels.cuh` | pause mechanisms (Pauser), synthetic workloads, cooperative GEMM, two-process and green cells, `check`, the `dg` suite entry |
| `pause_vllm.py` | `cr_pause_bench_vllm.py` | the vLLM side: kernel profile, pause waves with phase tags, `--dgpatch` (DGPatch) |
| `pause_table.py`, `pause_phase.py` | `cr_pause_bench_table.py`, `cr_pause_bench_phase.py` | tables of the pause rows (CPU) |
| `deepgemm_interruptible.py` | `cr_pause_dg.py` | build, per-process pin and suite of the interruptible DeepGEMM |
| `deepgemm_interruptible_1d2d.cuh`, `deepgemm_interruptible_sched.cuh` | `cr_pause_dg_1d2d.cuh`, `cr_pause_dg_sched.cuh` | patch r5 of DeepGEMM's `sm90_fp8_gemm_1d2d` and its scheduler |
| `deepgemm_suite_table.py`, `deepgemm_vllm_compare.py` | `cr_pause_bench_dgtable.py`, `cr_pause_bench_dgcmp.py` | suite table; 9677 vs 9647 (CPU) |
| `deepgemm_patch/*.diff` | – | the patch against the upstream headers |
| `serving_tables.py` | – (new) | the README's derived numbers and the analysis tables from the saved rows (CPU) |
| `results/serve/`, `results/pause/` | `results/cr_serve/`, `results/cr_pause/` | the rows cited here (below); raw records in the release asset |

The pause module also compiles `../lane_chain/lane_chain_kernels.cuh` (the measured build compiled a byte-identical
copy, `cr_pause_chain.cuh`) and imports `../lane_chain/lane_chain.py` (filler, response reference, job 9121's records)
and `../read_physics/core_b3.py`. Labels kept in the rows: `cr_serve`, `cr_pause`, `cr_pause_dg` (module names), kernel
names `crs_*` and `cp_*`, environment variables `CRS_*`.

**Rows in git:** `results/serve/9562_idle/`, `9563_serve/` (run.json, summary.json), `9603_serve/`, `9648_serve/`
(run.json, ready, summary.json, breakdown.csv with one row per exchange, analysis.txt, trace info), the four verify
JSONs, `ab_9603_vs_9648.txt`; `results/pause/`: the JSON summaries of jobs 9556–9559, 9569, 9577 (vLLM kernel profile),
9585, 9641–9643, 9647, 9666, 9677 and the suite 9676 (full speed and memcheck), and the per-trigger CSVs of 9641, 9647
and 9677.

## Differences from the measured code
The rows record the module hash of the private files that produced them (`module_hash`): serving `cr_serve` 9ad549e40e32
(jobs 9562, 9563, verify 9576), 5dffb7074675 (9603, verify 9604) and **bde1d44e62ab** (9648, verify 9649 and 9650);
pause `cr_pause` 55247e092370 (9556–9559), 46a61478bdc1 (9569), 0dbba25146c4 (9585), 882ce460e75a (9641–9643, 9647),
f919d58fb341 (patch r3: 9663, 9666) and **d5cbd5caec69** (patch r5: 9676, 9677; DeepGEMM overlay bb58f0dc991b). The
files here are the bold revisions:
- **Serving = bde1d44e62ab**, the revision of the carveout A/B (9648). It differs from 5dffb7074675 (9603) only by
  `cudaFuncSetAttribute(..., PreferredSharedMemoryCarveout, CRS_CARVEOUT)` on the challenge kernels (default 100;
  `CRS_CARVEOUT=-1` skips the calls, the 9603 behaviour) and by the refusal to start vLLM at full speed with
  `PYTORCH_NO_CUDA_MEMORY_CACHING` or `PYTORCH_CUDA_ALLOC_CONF` set. 9ad549e40e32 (9562, 9563) had neither the corpus
  load nor the step timeline.
- **Pause = d5cbd5caec69.** It adds the DeepGEMM launch path (`dg_*` in `pause_kernels.cuh`), the suite and `DGPatch` to
  the revision that produced the synthetic and 9647 rows (882ce460e75a); earlier revisions are not in this repository.
- Removed: the cluster's bring-up ledger (`check` recorded a pass; `idle`, `serve`, `verify`, `bench`, `coop`,
  `twoproc`, `green` and vLLM start-up refused without one for the current hash) and the comparison of the module hash
  with the job script's (`freeze()` in `deepgemm_interruptible.py`; the per-process snapshot itself stays).
- Kept: the bounded waits, the sanitizer-pass behaviour (`HK_SANITIZE=1`), the allocator refusal, the per-process pin of
  the DeepGEMM patch.
- Paths: the vLLM venv is the placeholder `POE_VLLM_VENV`; the models are `common.paths.snapshot(...)` under
  `POE_MODEL_CACHE` (`serve_challenge.model_path()`; `pause_vllm.py --model` defaults to it after parsing) instead of
  fixed snapshot paths; `HF_HOME` is no longer set by the code; the corpus is read from
  `common/corpus/` (same four files, same sha256); vLLM's DeepGEMM cache is located by vLLM's
  own rule (`VLLM_CACHE_ROOT`, default `~/.cache/vllm`); `node_ip()` finds the address on the route to the remote
  verifier instead of a fixed cluster address; results and builds go to `results/serve|pause` and `build/serve|pause`
  next to the sources; the table scripts also resolve row paths relative to this folder; `serve_analyze.py` also reads a
  gzipped kernel-only trace (`trace_<pid>.json.gz`, as in the asset).
- The pause module compiles `../lane_chain/lane_chain_kernels.cuh` instead of its byte-identical copy and records its
  sha256 in `module_hash`; that file differs from the measured copy only in comment line 1 (see `../lane_chain/`), and
  `pause_bench.py` accepts both hashes (any other hash is logged, not refused; `check` still compares every mechanism with job
  9121's records bit for bit); `lane_chain` replaces `cr_chain` in imports; `core_b3` comes from `../read_physics/`.
- `module_hash()` hashes an explicit list of the public files (`MODULE_FILES`) in the private order.
- **One fix (2026-12-06, found by the release's smoke test):** `pause_bench.py check` stopped at the first graph-captured
  synthetic workload with a torch allocator assertion ("Invalid stream capture status"): Python's cyclic garbage
  collector ran inside the CUDA-graph capture and freed CUDA tensors of earlier objects (reference cycles), which
  invalidated the capture (torch 2.14 no longer collects at capture start). With the collector disabled the same code
  passed; the measured revision only escaped it by the timing of the collections. `Workload` and the DeepGEMM suite's
  graph test now collect garbage before the capture and keep the collector off during it. Setup only: no kernel,
  measurement or recorded number changes.
- Names: files (table above), the vLLM plugin entry point (`serve_challenge` instead of `cr_serve`), extension and build
  names, the prefix of error messages (`serve_challenge:`, `pause_bench:`), `pause_vllm.py --module` default
  (`pause_bench`), the CUPTI trace file prefix (`/tmp/pause_trace_*`), comments (process names and times removed; the
  patch headers' revision notes kept). No kernel logic, constant, schedule or measurement procedure changed (only
  comments and message strings).

## Release asset `serving`
`serving.tar.gz` (~39 MB; 253 MB unpacked; `tar -xzf serving.tar.gz -C memory_challenges/serving`) adds under
`results/`:
- `serve/9562_idle`, `9563_serve`, `9603_serve`, `9648_serve`: the verifier rows (`phase_*.jsonl`), the responder's
  dumps (`resp_*_log.u64`, `_cal.u64` calibration stamps, `_cta.u64` per-CTA start stamps), the step timelines
  (`steps_*.csv`), load records (`load.jsonl`, `metrics.csv`), vLLM server logs, and the CUPTI traces reduced to their
  kernel events (`trace_*.json.gz`: name, start, duration; 767,050 and 695,272 kernels); 9563's breakdown;
  `9573/9575_verify.json` (verify jobs that landed on the prover's own GPU). With them `serve_analyze.py` reproduces
  `summary.json`, `breakdown.csv` and `analysis.txt` bit for bit.
- `pause/`: the per-trigger CSVs of 9556, 9557 (B = 16), 9559, 9585, 9642 (carveout 100), 9643 and 9666 (r3), the vLLM
  step timelines of 9647, 9666 and 9677, the unpatched reference outputs of 9666 and 9677, and the suites of r3 (9663)
  and r4 (9670).

Left out: the saved lane records (`resp_*_rec.bin`, 34–125 MB per run, random hash output that does not compress; the
cross-GPU verification they fed is recorded in the verify JSONs); the full Kineto traces (1.0 and 0.9 GB; the kernel
events are kept); bring-up outputs (checks 9512–9606, including vLLM logs of the 1.7B and 2-layer runs); the preliminary
pause rounds (9508–9531, 9578, 9640; of 9569 only the JSON is kept) and the bring-up rows (9607); the pings used to
choose the remote node.

## Third-party code
- `deepgemm_interruptible_1d2d.cuh` and `deepgemm_interruptible_sched.cuh` are modified copies of
  `deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh` and `deep_gemm/scheduler/gemm.cuh` of DeepGEMM 2.8.1 as vendored in vLLM
  0.34.0 (`vllm/third_party/deep_gemm`); `deepgemm_patch/*.diff` contain upstream lines. See `../../THIRD_PARTY.md`.
- `serve_challenge_kernels.cuh` contains the BLAKE3 round and permutation of Pearl Research Labs (ISC licence; see
  `../../THIRD_PARTY.md`), as the lane chain's kernels do.
- vLLM (Apache-2.0) is a runtime dependency; no vLLM code is copied (the plugin patches its classes at run time).
