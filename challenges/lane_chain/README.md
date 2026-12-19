# The lane-chained memory challenge

A memory challenge in which every warp of the GPU is an independent **lane**: in each round a lane reads B random
128-byte blocks of the committed table, passes them through a small keyed FP16 tensor-core operation, folds the FP32
output bits into a keyed 64-bit sum, and derives the next round's B addresses from that sum. There is no barrier
across warps anywhere; after S rounds a keyed BLAKE3 over the 4,224 lane records is the response. Because round s + 1's
addresses are unknown until round s's data has been read and transformed, a prover cannot read ahead or amortise work
across rounds, and every round's data must pass through the tensor cores.

**Where this family comes from.** This repository keeps two families of memory challenges. The tile designs
(`../tile_challenge/`, T2 and T3) came out of iterative red-blue teaming (`../redteam/`): each design answered the best
measured attack. The lane chain came from optimising for a different target, **cache hardness**: ultra-sparse,
multi-round challenges in which the response computation can also keep on-chip memory (shared memory, L2) occupied,
in the hope of a formal rather than circumstantial guarantee (the verifier does not choose the prover's tensors, but
transformation matrices have a memory footprint that may not fit into busy SRAM and cache). Both families are kept. No
cheater has been run against the lane chain yet; the honest side and the verifier side are measured.

**Answer** (one H100 SXM 80 GB, 700 W cap; jobs 9018–9122, 2026-12-04 21:00 CET to 12-05 01:05 CET):
- **The final design (mode 15 `nomix_ii`)** answers in **1,033 µs for 2.6 GB read (B = 8) and 1,912 µs for 5.2 GB
  (B = 16)** at S = 600 rounds: 1.046× and 1.029× the read-only chain at the same geometry. The main kernel alone is
  1.6% and 1.3% over the read-only chain; the rest is a fixed ~29 µs response hash.
- **Data-dependent chaining is free** once each lane keeps enough bytes in flight: with ≥ 4 MiB in flight GPU-wide the
  chain is within 1.5% of a counter baseline and reaches 2.7–2.8 TB/s (2.82 TB/s at best, as a prefetching non-chained
  read). The step time is bytes in flight divided by bandwidth (Little's law; see `../read_physics/`, result 5).
- **A verifier on a second H100 recomputes every response bit for bit** (32 of 32 challenges). It needs the same GPU
  type: the tensor core's FP32 outputs differ from the exact sum in 97–99% of outputs and from the exact sum rounded
  once in 78–91%, so neither a CPU nor an ASIC reproduces them without modelling NVIDIA's HMMA accumulation (not
  attempted). This rounding is also why no extra non-linear mixer is needed (request 6 → request 7).
- **Cache-hard lanes** (key-table lookups): keeping a 64–128 KiB table per SM in shared memory costs the honest prover
  0–3%, and a cheater who must fetch evicted entries from HBM pays w ≈ 0.6–0.7 of a block read per lookup; but L2 is a
  cheap hiding place (w ≈ 0.1), and since the GPU's total shared memory (~29 MiB) is smaller than its 50 MiB L2, this
  holds for every table size. Keeping L2 busy too costs the honest side 10–16% (8–16 MiB) up to 1.7–1.9× (32 MiB).
- **On an H100 NVL (2026-12-13), over the whole memory and with fewer instructions per round, both numbers improve:**
  split into 8 slices (option G) and in the lean modes (20, 21), which compute the same addresses, records and response
  bit for bit, the read-only chain over an 82.125 GiB region reads at 81.6% of the NVL's 3.9 TB/s at B = 16 and the
  challenge answers at 73.8% (main kernel and hash), where the published kernels without slices reach 40.9% and 40.3%.
  At 48,000 MiB the read-only chain goes from 74.7% to 81.9% and the challenge from 64.5% to 74.2%. Section
  [H100 NVL update](#h100-nvl-update-2026-12-13-the-whole-memory-and-the-same-challenge-in-fewer-instructions).
- **Scope: finite-E4M3 regions only.** Every number above was measured on filler that holds only finite E4M3 bytes.
  The op reads each byte as an E4M3 value, and bytes 0x7F and 0xFF are NaN: on a region containing them the GPU's
  outputs turn NaN and the host check fails. Committed E4M3 weights never contain them, but the 8-bit decode codebook
  (`../../commitment/committed_formats/`) and packed streams use all 256 byte values. Running mode 15 on such a table needs a mapping
  of all 256 bytes to finite operands, checked against the host reference, and the replay and timing measurements
  repeated on that format; not done.

## The design: mode 15 `nomix_ii`
Notation: mix64 is murmur3's 64-bit finaliser; umulhi(a, b) = ⌊a·b / 2⁶⁴⌋; arithmetic on u64 is mod 2⁶⁴; the constants
`CC_*` are those of `lane_chain_kernels.cuh` (GOLD = `CC_GOLD` and so on). The host reference is `replay_top` (mode 15)
and `response_ref` in `lane_chain.py`.

- **Region.** N = 393,216,000 blocks of 128 B (48,000 MiB = 50.33 GB, the size of the red-team table). In the
  measurements it holds random finite E4M3 codes (bytes 0..254 without 0x7F, seed 20261204), standing in for a committed
  FP8 weight table: the op reads the bytes as E4M3 (so the design as specified covers finite-E4M3 tables only; see
  "Scope" above).
- **Lanes.** One warp per lane, 4,224 lanes = 32 warps per SM on 132 SMs (528 CTAs of 256 threads, 4 per SM, all
  co-resident). A CTA synchronises once at the start, after writing its FP16 keys to shared memory; nothing else.
- **Keys from the nonce n.** k = mix64(n + GOLD); lane mix λ = mix64(k ⊕ C_KA) + lane·C_LANE. FP16 key matrices
  K_{j,h} (16 × 8, one per load slot j and half h): entry (i − 1024)/1024, i an 11-bit field of
  mix64(k ⊕ (index + 1)·C_FK) (exact in FP16, |K| ≤ 1; the fragment layout is `fp16_keys`). Fold keys: thread t's four
  u32 words K[t][0..3] are the halves of mix64(k ⊕ (2t + 1)·C_MK) and mix64(k ⊕ (2t + 2)·C_MK); multiplier
  M = mix64(k ⊕ C_MM) | 1. BLAKE3 key: the eight u32 halves of mix64(k ⊕ (j + 1)·C_KEYC), j = 0..3.
- **Round s = 0 .. S − 1.** Address seed x₀ = mix64(λ). Block b = umulhi(mix64(x_s + (b + 1)·GOLD), N), b = 0..B − 1.
  Thread t = 8g + u loads the 16 bytes at offset 16u of block 4j + g for load slot j = 0..B/4 − 1 (a warp-wide load
  covers 4 blocks; L2 evict-first, no L1 allocation).
  - **Op (TN = 8):** each 16-byte piece is 16 E4M3 codes, converted exactly to FP16 and placed in two m16n8k16 A
    fragments (half h = 0: bytes 0–7, h = 1: bytes 8–15). One 16 × 8 FP32 tile Y = Σ_j Σ_h A_{j,h}·K_{j,h} is
    accumulated by `mma.sync` HMMA instructions (4 at B = 8, 8 at B = 16: 64 or 128 products per output); thread t
    holds 4 outputs w₀..w₃.
  - **Fold:** a_t ← a_t·M + Σ_i K[t][i]·bits(w_i) over the raw FP32 bit patterns (no mixer); D_s = Σ_t a_t (warp
    all-reduce).
  - **Rule (ii):** x_{s+1} = mix64(D_s + λ + (s + 1)·C_STEP): the next addresses wait for the op and the fold.
- **Response.** Lane record = [D_{S−1}, x_S] (16 bytes, little-endian u64; x_S is a function of D_{S−1} under rule (ii),
  kept as built). Response = the standard keyed BLAKE3 (first 32 bytes) of the 4,224 records in lane order (67,584 B,
  66 chunks), computed by two small kernels after the main one (leaf and tree).
- **Size.** 4,224 × S × B × 128 B per challenge: 2.595 GB at B = 8 and 5.190 GB at B = 16 for S = 600, about 5% and 10%
  of the region (blocks drawn with replacement).

## Honest timing and verification of the final design (request 7; prover job 9121, verifier job 9122)
S = 600 rounds, 4,224 lanes, the 48,000 MiB region, a fresh nonce per launch, L2 flushed (256 MiB write) before every
launch, 15 timed launches per point interleaved with the read-only chain (mode 1) at the same S and B; CUDA events from
the start of the main kernel to the end of the response kernels (host launch and copying the 32-byte response back not
included). Medians:

| B | volume | read-only chain | main kernel | ÷ chain | response hash | **challenge (main + hash)** | ÷ chain |
|---|---|---|---|---|---|---|---|
| 8 | 2.595 GB | 987.8 µs (2.63 TB/s) | 1,003.8 µs | 1.016 | 28.8 µs | **1,033.2 µs** | **1.046** |
| 16 | 5.190 GB | 1,859.2 µs (2.79 TB/s) | 1,884.2 µs | 1.013 | 29.0 µs | **1,912.4 µs** | **1.029** |

- No register spills (50 and 64 registers per thread, 0 B local). In back-to-back launches the challenge runs at the
  software power cap (100% of samples; SM clock 1,860 / 1,800 MHz at B = 8 / 16; 756 / 694 W by the energy counter),
  the read-only chain at 1,980 MHz (35% / 0% of samples at the cap). The timed launches above are single launches after
  an L2 flush.
- **Verification on the prover:** per B, 12 lanes replayed on the host (every address: 57,600 / 115,200; every lane
  record from the traced op outputs; the response = host BLAKE3 of the GPU's records); op outputs within 2.6e-7 /
  3.25e-7 of Σ|a·k| of a float64 evaluation (tolerance 2⁻¹⁴); a repeated launch with the same nonce bit-identical;
  error flags 0. The bring-up (`check`, job 9120, under compute-sanitizer and then at full speed): 1,094 launches,
  834,248 addresses against the host replay.
- **Second GPU:** job 9122 on another H100 (GPU 50b1db84, prover 4fbb9af4) recomputed all 32 challenges the prover ran
  (per B: the verification nonce and the 15 timed nonces): **32 of 32 bit-identical** (responses, all 4,224 lane records,
  all lane outputs); every response equals the host BLAKE3 of the records; the region checksums agree
  (`results/lane_chain/9121_9122_s9_compare.json`, `compare7`).
- **Exact-sum shares** (12 traced lanes × 600 rounds = 921,600 outputs per B; the exact sum is an integer × 2⁻¹⁹,
  computed in int64): the GPU's FP32 output differs from the exact sum in 97.01% (B = 8) / 99.14% (B = 16) of outputs,
  and from the exact sum rounded once to FP32 (round to nearest even) in 77.71% / 90.57%; where the exact sum is
  representable in FP32 (|sum| < 2⁵) it still differs in 90.6% / 97.9%. The tensor core does not compute exact
  arithmetic plus one rounding (consistent with an accumulation that aligns the products of each HMMA step to a common
  exponent and truncates; not modelled here); the differences are tiny and identical across launches and across GPUs
  of the same type.

## H100 NVL update (2026-12-13): the whole memory, and the same challenge in fewer instructions
One H100 NVL 94 GB (400 W cap, advertised 3.9 TB/s; host `nvl-node-2`, GPU `GPU-10`). Percentages are of 3.9 TB/s;
every number below is printed by `report_nvl.py` from `results/lane_chain/nvl87_s9.json`, `nvl_slices.json` and
`nvl_lean.json`.

**Question.** On the NVL the published design took 1.15–1.19× the read-only chain's main-kernel time, not the
1.013–1.016× of the SXM, and a challenge over the NVL's whole memory was far slower than over 48,000 MiB. Why, and can
the same challenge (same addresses, same response) run faster?

**The published design, unchanged** (`measure --stage 9`, back-to-back launches as on the SXM): the challenge answers
at 56.2% (B = 8) and 62.1% (B = 16) of 3.9 TB/s with its hash, 1.226× and 1.171× the read-only chain (68.8%, 72.7%);
main kernel alone 1.194× and 1.149×. Back to back, the NVL runs at its software power cap (SM clock median 840–1,200 MHz
in the power windows). The two sweeps below leave 10 ms between launches, so that the SM clock stays at its maximum.

**The whole memory: slices.** With the region at 82.125 GiB instead of 48,000 MiB, the read-only chain and the
challenge fall to 39.8–41.0% (`nvl_slices.json`, G = 1). Random 128-byte reads spread over that much memory lose about half
their rate; a separate sweep with a minimal read kernel (not included) showed the loss only for small read units and
large regions, consistent with a limit on address translations per SM group. Option G splits the region into G equal
slices: lane L reads only slice L mod G, and each warp takes the next free lane of the slice assigned to its SM's group
(an atomic counter per slice; when its own slice is used up, a lane of the next one). A lane's addresses and record
depend only on L, the key and the data, so the placement changes the speed, never the response; the verifier needs
only G. Every block stays equally likely per sample (G divides the lanes evenly); the last nblk mod G blocks are never
read, so a region should hold a multiple of G blocks.

| % of 3.9 TB/s, main / main + hash | B | 48,000 MiB, G = 1 | 48,000 MiB, G = 8 | 82.125 GiB, G = 1 | 82.125 GiB, G = 8 |
|---|---:|---:|---:|---:|---:|
| read-only chain (mode 1) | 8 | 70.7 / 70.6 | 70.1 / 70.0 | 40.8 / 40.8 | 70.1 / 70.0 |
| read-only chain (mode 1) | 16 | 74.6 / 74.6 | 74.4 / 74.3 | 41.0 / 40.9 | 74.3 / 74.3 |
| challenge (mode 15) | 8 | 59.5 / 57.9 | 59.0 / 57.5 | 40.6 / 39.8 | 59.0 / 57.4 |
| challenge (mode 15) | 16 | 65.3 / 64.4 | 65.2 / 64.2 | 40.7 / 40.3 | 65.1 / 64.1 |

With G = 8, 98.5% of the lanes ran on an SM of their own slice's group; at 48,000 MiB the slices cost 0.2 to 0.6
percentage points.

**The same challenge in fewer instructions.** On the NVL a round's time grows with the number of instructions each warp
executes in it: power and launch overhead are ruled out (full clock, one launch per challenge), and moving the tensor
work behind the next round's loads (diagnostic mode 16, not included as rows) made the kernel slower, not faster.
Removing instructions without changing any address, record or response:
- **Shared indices (modes 17 = 1, 18 = 15):** each of the B block indices of a round is computed once per warp, by
  thread t for block t, and passed by one shuffle to the 8 threads that read the block (before, each of them hashed
  it).
- **Lean (modes 20 = 1, 21 = 15):** also the range check once per computed index instead of per load (an out-of-range
  index, impossible by construction, still sets the error flag but is no longer replaced by block 0), the warp's
  64-bit sum by three 32-bit warp reductions instead of five 64-bit shuffle steps, the conversion of each word's high
  half without a shift, and the fold's products by explicit 32 × 32 → 64-bit multiply-adds.

| % of 3.9 TB/s, main + hash (main alone) | B | 48,000 MiB, G = 1: original → shared → lean | 82.125 GiB, G = 8: original → shared → lean |
|---|---:|---|---|
| read-only chain | 8 | 70.9 (71.0) → 74.0 (74.1) → **78.1** (78.2) | 70.3 (70.4) → 73.3 (73.4) → **77.3** (77.4) |
| read-only chain | 16 | 74.7 (74.8) → 79.0 (79.0) → **81.9** (82.0) | 74.3 (74.4) → 78.6 (78.6) → **81.6** (81.7) |
| challenge | 8 | 58.0 (59.6) → 62.5 (64.3) → **68.0** (70.2) | 57.5 (59.0) → 62.0 (63.7) → **67.3** (69.4) |
| challenge | 16 | 64.5 (65.5) → 70.5 (71.6) → **74.2** (75.5) | 64.3 (65.3) → 70.1 (71.2) → **73.8** (75.1) |

- Both numbers improve: at B = 16 and 48,000 MiB the read-only chain goes from 74.7% to 81.9% and the challenge from
  64.5% to 74.2% (with the hash). The shared indices, the single range check and the warp sum apply to both kernels;
  the high-half conversion and the fold's multiply-adds to the challenge only.
- The lean challenge takes 1.149× (B = 8) and 1.104× (B = 16) the lean read-only chain, with the hash, against 1.222×
  and 1.158× for the original pair; it answers within 1.043× and 1.007× of the original read-only chain (48,000 MiB;
  82.125 GiB: 1.148×, 1.105×, 1.044×, 1.007×).
- Every timed launch of a lean mode lies within −0.8% to +1.0% of its median (15 launches per configuration).
- In both sweeps one challenge per configuration was verified (sampled lanes replayed on the host); in `nvl_lean.py`
  each shared or lean mode was also bit for bit equal to its original mode for all 4,224 lanes (outputs, lane records,
  response).

**Runs.** `GPU-10` on `nvl-node-2`, an H100 NVL server without a job scheduler: each run started only after
`nvidia-smi` showed the GPU idle, with no other process. Driver 595.112.07, torch 2.13.0+cu130, nvcc 13.4. All on
2026-12-13: `measure --stage 9` 18:47–18:50 UTC (label `nvl87`), `nvl_slices.py` 21:47–21:49 UTC, `nvl_lean.py`
22:47–22:49 UTC. Each run: compute-sanitizer memcheck on the script's `check` (0 errors), the `check` at full speed,
then the timed sweep (S = 600, 4,224 lanes, 15 repeats with all configurations in a new random order each time, a fresh
key per launch, L2 flushed before each launch). Run windows, commands and the sanitizer results are taken from the run
logs, which are not included.

## The path to the design
The design was reached in steps; each table below is reproduced by `report_lane_chain.py` (or `report_cache_hard.py`)
from the rows in `results/`. Common setup: 48,000 MiB of filler addressed as 128-byte blocks, every warp a lane, CTAs
of 256 threads (32 or 64 warps per SM = 4,224 or 8,448 lanes), a fresh nonce and a 256 MiB L2-evicting write before
every launch, 1 warm-up + 15 timed launches per point, all modes of a job interleaved launch by launch. Every point was
verified: a trace launch records every block index, the host replays 12 lanes (8 evenly spaced, 4 random; every lane at
64 MiB in Stage 2) from the same data and checks every address, the lane outputs, the digests and the response, and the
timed kernel must agree with the trace launch on every lane. All error flags were 0 and no GPU faulted.

### Stage 1: a read-only chain without a global barrier (job 9020)
A step reads B blocks per lane; **chain**: the next seed is x_s = mix64(F_{s−1} + λ + s·C_STEP), F the warp sum of an
NH fold, (w₀ + k₀)(w₁ + k₁) + (w₂ + k₂)(w₃ + k₃) mod 2⁶⁴ per 16 bytes with 32-bit keys from the nonce, over all bytes of
the previous step; **counter**: x_s = mix64(λ + s·C_STEP), the same NH work, also one step in flight per lane.
TB/s chain / counter (main kernel):

| warps/SM | B | in flight (lanes × B × 128) | 64 MiB | 256 MiB | 1.3 GB | 4 GiB | µs per step at 4 GiB |
|---|---|---|---|---|---|---|---|
| 32 | 4 | 2.06 MiB | 1.83 / 1.91 | 2.18 / 2.30 | 2.36 / 2.48 | 2.39 / 2.53 | 0.904 / 0.853 |
| 32 | 8 | 4.12 MiB | 1.95 / 1.96 | 2.36 / 2.37 | 2.56 / 2.58 | 2.68 / 2.70 | 1.613 / 1.604 |
| 32 | 16 | 8.25 MiB | 1.99 / 1.98 | 2.38 / 2.40 | 2.63 / 2.63 | 2.77 / 2.77 | 3.125 / 3.126 |
| 64 | 4 | 4.12 MiB | 1.93 / 1.96 | 2.34 / 2.36 | 2.55 / 2.57 | 2.68 / 2.72 | 1.612 / 1.592 |
| 64 | 8 | 8.25 MiB | 1.98 / 1.88 | 2.40 / 2.35 | 2.62 / 2.62 | 2.77 / 2.77 | 3.122 / 3.121 |
| 64 | 16 | 16.5 MiB | 1.42 / 1.19 | 1.89 / 1.53 | 2.10 / 1.67 | 2.14 / 1.69 | 8.08 / 10.27 (spills) |

- **The chain costs nothing measurable once 4 MiB or more are in flight** (never more than 1.5% slower than the
  counter, apart from the spilling 64 w/SM, B = 16 point, where the counter is slower). Only the most latency-bound
  point, 2 MiB in flight (B = 4 at 32 warps/SM), pays 4–6% (~51 ns per 0.85 µs step: the critical path fold → 64-bit
  warp all-reduce → mix64 → address hash → load issue).
- **Bandwidth is set by bytes in flight:** 2 MiB → 2.4–2.5 TB/s, 4 MiB → 2.68–2.72, 8 MiB → 2.77 at 4 GiB; B and warps
  per SM are interchangeable at equal bytes in flight (32 warps/SM at B = 8 equals 64 at B = 4), and the step time is
  bytes in flight ÷ bandwidth (0.85–0.90 µs at 2 MiB, near the 0.71 µs unloaded latency; 1.6 µs at 4 MiB; 3.1 µs at
  8 MiB).
- **Volume per launch matters** as for single launches (`../read_physics/`, result 5: ~14 µs of fixed cost): 64 MiB
  reaches 1.8–2.0 TB/s, 1.3 GB (about 500 µs) 2.36–2.63, 4 GiB 2.39–2.77. At 64 warps/SM, B = 16 the kernels are capped
  at 32 registers and spill (96 B of local memory for the chain).

### Stage 2: a response computed while the next reads are outstanding (job 9042)
Each lane keeps a running keyed digest of everything it reads, computed after the next step's loads are issued (off the
critical path); the response is the standard keyed BLAKE3 of the concatenated lane digests. Variants: **(a)** `digest`:
a keyed linear map per 128-byte block, u32 keys × u32 words (IMAD), 4 × 64-bit rows, Horner over the load slots;
**(b)** `digest_tc`: the same idea on the tensor cores, u8 data × s8 keys → s32 (`mma.m16n8k32`), 8 × 32 bits (a
different, weaker map: 8-bit keys, 32-bit sums); **digaddr**: (a) computed before the next loads, with the next
addresses taken from the full digest instead of the separate 64-bit fold; **(c)** `blake3`: per-thread keyed BLAKE3 of
all data read (reference). Median main + median response hash = total (total ÷ chain main), main ÷ chain main in
brackets:

| point | chain | digest (a) | digest_tc (b) | digaddr | blake3 (c) |
|---|---|---|---|---|---|
| 1.3 GB, 32 w/SM, B = 16 | 494.6 µs | 510.5 + 29.6 = 540.1 (1.09) [1.032] | 505.1 + 29.6 = 534.8 (1.08) [1.021] | 518.1 + 29.8 = 547.9 (1.11) [1.048] | 1124.4 + 42.0 = 1166.3 (2.36) [2.273] |
| 1.3 GB, 32 w/SM, B = 8 | 505.7 µs | 555.3 + 29.2 = 584.5 (1.16) [1.098] | 510.7 + 29.1 = 539.8 (1.07) [1.010] | 567.8 + 29.2 = 597.0 (1.18) [1.123] | 1137.6 + 41.3 = 1178.9 (2.33) [2.249] |
| 1.3 GB, 32 w/SM, B = 4 | 550.7 µs | 650.8 + 29.1 = 679.8 (1.23) [1.182] | 582.2 + 28.9 = 611.2 (1.11) [1.057] | 711.1 + 28.9 = 740.0 (1.34) [1.291] | 1248.0 + 41.2 = 1289.2 (2.34) [2.266] |
| 4 GiB, 32 w/SM, B = 16 | 1551.6 µs | 1622.0 + 29.3 = 1651.2 (1.06) [1.045] | 1574.2 + 29.7 = 1603.9 (1.03) [1.015] | 1655.9 + 29.5 = 1685.4 (1.09) [1.067] | 3658.0 + 42.1 = 3700.1 (2.38) [2.358] |
| 4 GiB, 32 w/SM, B = 8 | 1603.5 µs | 1785.7 + 29.7 = 1815.4 (1.13) [1.114] | 1618.6 + 28.9 = 1647.5 (1.03) [1.009] | 1829.0 + 29.7 = 1858.7 (1.16) [1.141] | 3682.8 + 41.2 = 3724.0 (2.32) [2.297] |
| 4 GiB, 32 w/SM, B = 4 | 1792.4 µs | 2138.8 + 29.6 = 2168.4 (1.21) [1.193] | 1892.4 + 29.1 = 1921.5 (1.07) [1.056] | 2337.1 + 29.6 = 2366.7 (1.32) [1.304] | 4089.2 + 41.3 = 4130.5 (2.30) [2.281] |
| 1.3 GB, 64 w/SM, B = 4 | 511.3 µs | 684.4 + 31.3 = 715.7 (1.40) [1.339] | 548.3 + 31.3 = 579.6 (1.13) [1.072] | 715.8 + 31.7 = 747.5 (1.46) [1.400] | 2634.3 + 44.9 = 2679.2 (5.24) [5.152] |
| 1.3 GB, 64 w/SM, B = 8 | 494.2 µs | 852.9 + 32.2 = 885.1 (1.79) [1.726] | 663.9 + 31.8 = 695.7 (1.41) [1.343] | 599.3 + 31.7 = 631.0 (1.28) [1.212] | 2735.9 + 45.1 = 2781.0 (5.63) [5.536] |
| 64 MiB, 32 w/SM, B = 16 | 36.0 µs | 36.2 + 29.0 = 65.2 (1.81) [1.006] | 36.4 + 29.1 = 65.5 (1.82) [1.012] | 37.0 + 29.0 = 66.0 (1.83) [1.027] | 70.2 + 40.9 = 111.0 (3.08) [1.949] |

- **A keyed digest overlapped with the reads costs 3–8% at the volumes that matter** (1.3–4 GB, B = 16) plus a fixed
  response hash of 28.8–32.9 µs (40.8–45.2 µs for (c)'s 1 KiB per lane). (a) does ~7 IMAD-class instructions per thread
  per 16 bytes at every B, but at small B the step's fixed work (all-reduce, mixes) comes more often; (b) needs one mma
  per 512 bytes.
- **Fold addresses beat full-digest addresses:** digaddr's main kernel is 1.5–2.4% slower than (a)'s at B = 8/16 and
  9% at B = 4 (32 warps/SM): the 4-row digest replaces the fold on the critical path.
- **64 warps/SM does not suit Stage 2:** 32 registers per thread make every digest variant spill (32–768 B of local
  memory per thread at 1.3 GB). BLAKE3 over all the data costs 2.25–2.36× the chain's main kernel at 32 warps/SM
  (about 18 G compressions/s).
- Earlier runs of the same main kernels (jobs 9020, 9022, 9031; 9022 with an older, slower response kernel, 9031
  without (b)) agree with job 9042 within −3.6% … +2.1% (−0.9% … +1.3% at ≥ 256 MiB). Figure:
  `results/lane_chain/summary_9020_9042.png`.

### Follow-ups 1–5 (jobs 9090–9109)
**1. A prefetching counter** (mode 6 `prefetch`, two steps in flight per lane; job 9091) and **2. B = 32 at 32 warps/SM**
(same job). TB/s chain / counter / prefetch:

| geometry | in flight (one step) | 1.3 GB | 4 GiB |
|---|---|---|---|
| 32 w/SM, B = 4 | 2.06 MiB | 2.358 / 2.490 / 2.554 | 2.399 / 2.543 / 2.671 |
| 32 w/SM, B = 8 | 4.12 MiB | 2.559 / 2.570 / 2.632 | 2.683 / 2.698 / 2.769 |
| 32 w/SM, B = 16 | 8.25 MiB | 2.633 / 2.636 / 2.694 | 2.769 / 2.780 / 2.817 |
| 32 w/SM, B = 32 | 16.5 MiB | 2.688 / 2.692 / – | 2.821 / 2.822 / – |
| 64 w/SM, B = 4 | 4.12 MiB | 2.541 / 2.570 / 2.618 | 2.676 / 2.711 / 2.764 |
| 64 w/SM, B = 8 | 8.25 MiB | 2.637 / 2.646 / 2.492 | 2.779 / 2.795 / 2.628 |
| 64 w/SM, B = 16 | 16.5 MiB | 2.577 / 2.602 / 1.695 | 2.700 / 2.699 / 1.723 |

- **A non-chained challenge gains nothing over the chain at its best:** the best prefetch point (32 w/SM, B = 16,
  2.817 TB/s at 4 GiB, i.e. 16.5 MiB in flight) equals the best chain point (B = 32, the same 16.5 MiB: 2.821). Two
  steps in flight double the bytes in flight, which the chain gets by doubling B. At 64 w/SM the prefetch kernel spills.
- B = 32 at 32 w/SM runs with 64 registers and no spills; the earlier drop at 64 w/SM, B = 16 was spill traffic: with
  one data buffer instead of two (a code change for B = 32, see "Differences") it gives 2.70 TB/s for chain and counter
  (was 2.14 / 1.69). Saturation is ~2.77–2.82 TB/s for ≥ 8 MiB in flight at 4 GiB (kernels without spills).

**3. The response hash fused into the main kernel's tail** (modes 7, 8: the last lane to finish a 1 KiB chunk hashes
it, the last node of a group of 32 merges, up to the root; no barrier; job 9094). Medians, 32 w/SM:

| point | (a) main + hash = total | (a) fused | (b) main + hash = total | (b) fused |
|---|---|---|---|---|
| 64 MiB, B = 16 | 38.0 + 29.5 = 67.8 µs | 86.8 | 36.5 + 29.3 = 66.1 | 79.2 |
| 64 MiB, B = 8 | 38.7 + 29.2 = 68.4 | 84.9 | 35.6 + 29.8 = 65.2 | 75.9 |
| 1.3 GB, B = 16 | 508.6 + 29.9 = 538.6 | 567.4 | 501.5 + 29.4 = 531.5 | 547.1 |
| 1.3 GB, B = 8 | 570.6 + 29.7 = 600.5 | 643.3 | 511.0 + 29.2 = 540.7 | 545.1 |
| 4 GiB, B = 16 | 1613.1 + 29.8 = 1642.7 | 1734.7 | 1562.6 + 29.5 = 1592.2 | 1607.0 |
| 4 GiB, B = 8 | 1853.4 + 29.6 = 1883.0 | 2002.9 | 1624.9 + 29.4 = 1654.3 | 1644.8 |

Fusing is bit-identical but not faster (one point 0.6% faster, the rest 1–28% slower): the tail is a chain of
sequential compressions (a chunk's 16, then the tree levels), each ~1 µs of latency for a single warp, plus a fence and
an L2 round trip per level, so its floor is ~25 µs and the two-kernel ~29 µs is already near it.

**4. Strength of the tensor-core digest (b)** (CPU analysis, `digest_strength.py`, `digest_strength_percol.py`; cost of
the fix in job 9109). The property needed: for any fixed nonzero difference between the data a cheater uses and the
true data, chosen before the nonce, the response must change except with negligible probability over the fresh keys
(the data are fixed and known to the verifier, so collision resistance against a prover who chooses the data is not
needed). Two mechanisms catch a difference: the address chain (a difference changes the 64-bit fold except with
≤ 2⁻³², and from then on the cheater reads other blocks) and the digest (for differences that leave every address
unchanged, e.g. in the last step).
- Single-position differences: (a) misses with ≤ 2⁻¹²⁸ (four independent 64-bit rows, u32 keys), (b) with 2⁻⁶⁴ (eight
  columns, 8-bit keys).
- Structured pairs (+δ and −δ at the same position, d steps apart) cancel through the Horner multiplier, which is
  shared by all rows (columns), in the ring Z/2^w. Exact probabilities (checked by Monte Carlo with 2²² key draws):
  (b), δ = 128: 2⁻²⁴ / 2⁻¹⁹ / 2⁻¹⁵ / 2⁻¹³ at d = 1 / 16 / 256 / 1024; (a), δ = 2³¹: 2⁻³² / 2⁻²⁷ / 2⁻²³ / 2⁻²¹.
  Inside the chain this does not matter (the first difference already changes the addresses), but on its own (b) is
  weaker than (a).
- Fix: one independent odd multiplier per output column (mode 12 `digest_tc_pc`): the worst structured pair drops from
  2⁻¹³ to 2⁻⁶²·⁶ ((a) with one multiplier per row: 2⁻²¹ → 2⁻⁷⁰). Cost (main ÷ read-only chain, 1.3 GB / 4 GiB, 32 w/SM):
  B = 16 1.023 / 1.023 vs 1.013 / 1.011 for (b); B = 8 1.022 / 1.028 vs 1.014 / 1.015; B = 4 1.167 / 1.164 vs
  1.094 / 1.091. Request 6 adopted one multiplier per row and put each lane's final address seed into the hashed lane
  record, closing the last-step gap; request 7 keeps the seed in its record.

**5. An FP tensor op every round, with BLAKE3 of its output** (modes 9, 10, 11; jobs 9100, 9107; second GPU 9103). Every
round the step's E4M3 data go exactly to FP16, times FP16 keys from the nonce, FP32 accumulation on the HMMA tensor cores
(TN output columns: 16 × TN FP32 outputs per round per lane), and the output bits go into a per-thread keyed BLAKE3
chain (rule (i): addresses from the data fold; rule (ii): from the round's hash, op and hash on the critical path,
which needs a compression every round and so starts at TN = 32; the response is fused into the main kernel). Main
kernel ÷ read-only chain, 32 w/SM:

| variant | 1.3 GB B = 8 | 1.3 GB B = 16 | 4 GiB B = 8 | 4 GiB B = 16 |
|---|---|---|---|---|
| op + BLAKE3, rule (i), TN = 8 | 1.94 | 1.47 | 1.81 | 1.34 |
| op + BLAKE3, rule (i), TN = 16 | 2.81 | 2.02 | 2.71 | 1.91 |
| op + BLAKE3, rule (i), TN = 32 | 4.59 | 3.14 | 4.54 | 3.07 |
| op + BLAKE3, rule (i), TN = 64 | 8.39 | 5.26 | 8.43 | 5.31 |
| op + BLAKE3, rule (ii), TN = 32 | 4.57 | 2.95 | 4.59 | 2.90 |
| op + BLAKE3, rule (ii), TN = 64 | 8.22 | 5.14 | 8.39 | 5.18 |
| op only (mode 11, job 9107), TN = 8 | 1.02 | 1.01 | 1.02 | 1.01 |
| op only, TN = 16 | 1.03 | 1.55* | 1.04 | 1.63* |
| op only, TN = 32 | 1.22 | 1.23* | 1.23 | 1.29* |
| op only, TN = 64 | 1.63 | 1.54* | 1.64 | 1.63* |

(*: 104–128 B of local memory per thread, spills; the read-only chain took 499–506 µs at 1.3 GB and 1,544–1,600 µs at
4 GiB in these jobs.)
- **The op fits the read-only time only at the smallest widths** (TN = 8, and TN = 16 at B = 8); a cryptographic hash
  every round does not fit at any width (+34–94% at TN = 8): each thread runs a ~1 µs compression in order between
  issuing loads, so it lands on the warp's critical path. From TN = 32 the tensor work itself costs 1.22–1.64×, and in
  back-to-back launches every op variant runs at the software power cap (SM clock 1.53–1.82 GHz for TN = 32/64).
- Op outputs within 4.0e-7 of Σ|a·k| of float64 (tolerance 2⁻¹⁴); repeated launches bit-identical; **a second GPU
  reproduced 28 of 28 configurations bit for bit** (responses, lane values, lane outputs).
- Figure: `results/lane_chain/followups_9091_9100.png` (`plot_followups.py`).

### Cache-hard lanes: key-table lookups (Stage 3; `cache_hard.py`, jobs 9110–9117)
Can the response keep on-chip memory occupied with a verifier-random table at little honest cost, and what does a
cheater pay for not holding it? Built on Stage 2's digest (a) ("Stage 2a", the baseline, re-measured in every group:
537.9 µs at 1.3 GB, 1,640.6 µs at 4 GiB), 32 warps per SM, B = 16, 1.3 GB (S = 150) and 4 GiB (S = 496). Per 128-byte
block a lane does L lookups of 8 bytes, at index umulhi(32 bits of mix64(block fold + keyed constant), entries); the
values go into the lane digest ("digest only") or also into the next addresses ("address chain": the next step waits
for every lookup). Times are median totals (main + response hash) ÷ the baseline in the same interleaved group.
Verification: 11–12 host-replayed lanes per configuration (every address, every lookup's index, source and value,
digests, response; 16.0 M addresses and 38.1 M lookups in jobs 9114 + 9115), every table checked against its hash
chain, 132 distinct SMs for the 132 CTAs.
- **Step 0 (device):** L2 52,428,800 B; persisting-L2 maximum 32,768,000 B (31.25 MiB); access-policy window maximum
  128 MiB; shared memory 232,448 B per block (opt-in), 233,472 B per SM.
- **Step 1, a shared-memory table, distinct per SM** (one 1,024-thread CTA per SM; filled once by a sequential hash
  chain into global memory and copied into shared memory at every kernel start, overlapped with step 0's loads),
  total ÷ Stage 2a (job 9114):

| table | L | digest only 1.3 GB / 4 GiB | address chain 1.3 GB / 4 GiB |
|---|---|---|---|
| 64 KiB | 1 | 1.016 / 1.030 | 1.008 / 1.020 |
| 64 KiB | 2 | 1.000 / 1.010 | 1.000 / 1.011 |
| 64 KiB | 4 | 1.000 / 1.014 | 1.005 / 1.020 |
| 64 KiB | 8 | 1.064 / 1.077 | 1.056 / 1.071 |
| 128 KiB | 1 | 1.026 / 1.031 | 1.013 / 1.023 |
| 128 KiB | 2 | 1.008 / 1.012 | 1.006 / 1.013 |
| 128 KiB | 4 | 1.013 / 1.017 | 1.019 / 1.022 |
| 128 KiB | 8 | 1.073 / 1.079 | 1.066 / 1.073 |
| 200 KiB | 1 | 1.083 / 1.073 | 1.054 / 1.045 |
| 200 KiB | 2 | 1.056 / 1.045 | 1.051 / 1.039 |
| 200 KiB | 4 | 1.077 / 1.054 | 1.055 / 1.044 |
| 200 KiB | 8 | 1.138 / 1.128 | 1.127 / 1.107 |

  Controls (1.3 GB / 4 GiB): the 1,024-thread geometry without a table 0.992 / 0.977; shared memory held but nothing
  loaded (64 / 128 / 200 KiB) 0.995 / 0.978, 0.994 / 0.981, 1.023 / 1.030; table loaded, no lookups 0.963 / 0.958,
  0.952 / 0.946, 1.051 / 1.024. The copy adds 2.3 / 6.1 / 10.4 µs per CTA (kernel entry to the barrier after the copy:
  9.0 / 12.8 / 17.1 µs against 6.7 µs without a table; 200 KiB × 132 = 27.0 MB in 10.4 µs = 2.6 TB/s).
- **Step 3, eviction from the 200 KiB table**, total ÷ the honest kernel with the same L and variant, 4 GiB (job 9114). A
  fraction f of the table is "evicted": its lookups go to a 1 GiB HBM table (a stand-in that returns other values) or to
  an L2-resident copy (pre-warmed before each launch: a cheater whose copy stays in L2). w = the cost of one evicted
  8-byte lookup in units of one 128-byte block read of the baseline (47.9 ps), fitted through the origin:

| target | L | variant | f = 0.05 | 0.1 | 0.25 | 1 | w |
|---|---|---|---|---|---|---|---|
| HBM | 1 | digest only | 1.029 | 1.048 | 1.104 | 1.532 | 0.57 |
| HBM | 1 | address chain | 1.013 | 1.029 | 1.089 | 1.558 | 0.58 |
| HBM | 4 | digest only | 1.122 | 1.209 | 1.544 | 3.567 | 0.68 |
| HBM | 4 | address chain | 1.078 | 1.171 | 1.544 | 3.609 | 0.68 |
| L2 copy | 1 | digest only | 1.026 | 1.044 | 1.088 | 1.100 | 0.13 |
| L2 copy | 1 | address chain | 1.035 | 1.046 | 1.056 | 1.072 | 0.09 |
| L2 copy | 4 | digest only | 1.073 | 1.121 | 1.210 | 1.470 | 0.13 |
| L2 copy | 4 | address chain | 1.086 | 1.092 | 1.101 | 1.367 | 0.10 |

  A full cheater that loads nothing into shared memory (f = 1, L = 4): HBM 3.58 / 3.62×, L2 1.46 / 1.36× the honest
  kernel (digest only / address chain). At 1.3 GB the pattern is the same (w within 0.03).
- **Step 2, one global table in L2** (256-thread CTAs as the baseline; "pinned" = persisting set-aside of 31.25 MiB and an
  access-policy window with hit ratio 1), total ÷ Stage 2a, 4 GiB (job 9115):

| table | L | digest only, not pinned / pinned | address chain, not pinned / pinned |
|---|---|---|---|
| 8 MiB | 1 | 1.137 / 1.140 | 1.113 / 1.113 |
| 8 MiB | 2 | 1.132 / 1.194 | 1.101 / 1.154 |
| 8 MiB | 4 | 1.149 / 1.316 | 1.121 / 1.278 |
| 16 MiB | 1 | 1.141 / 1.142 | 1.118 / 1.114 |
| 16 MiB | 2 | 1.134 / 1.206 | 1.114 / 1.159 |
| 16 MiB | 4 | 1.156 / 1.334 | 1.132 / 1.288 |
| 31.25 MiB | 1 | 1.221 / 1.163 | 1.175 / 1.127 |
| 31.25 MiB | 2 | 1.411 / 1.387 | 1.306 / 1.328 |
| 31.25 MiB | 4 | 1.887 / 1.849 | 1.726 / 1.748 |
| 32 MiB | 1 | 1.229 / 1.171 | 1.178 / 1.133 |
| 32 MiB | 2 | 1.432 / 1.410 | 1.323 / 1.351 |
| 32 MiB | 4 | 1.934 / 1.877 | 1.768 / 1.778 |

- **Reading.** Occupying shared memory is cheap for the honest prover (≤ 3% up to 128 KiB at L ≤ 4; 4–8% at 200 KiB, of
  which ~3–5% is holding 200 KiB at all), and feeding the lookups into the next addresses costs nothing extra. Against
  a cheater who must fetch evicted entries from HBM the table binds (w ≈ 0.6–0.7: evicting 5% costs +1–3% at L = 1 and
  +8–12% at L = 4), but L2 is a cheap hiding place (w ≈ 0.1): all 132 per-SM tables (27 MB) fit in the 50 MiB L2, and
  so would any shared-memory table, since the GPU's total shared memory (~29 MiB) is smaller than its L2. A
  shared-memory table is cache-hard only if L2 is busy too, and keeping L2 busy with a global table costs the honest
  side 10–16% (8–16 MiB) up to 1.7–1.9× (32 MiB, L = 4); pinning helps only at 31–32 MiB with L = 1.
- **Caveats.** One GPU type. The shared-memory kernels use 1,024-thread CTAs where the baseline uses 4 × 256 (the
  no-table control at that geometry is 1–2% faster, folded into every step-1/3 ratio). Loading a table that is never
  read makes the kernel 2–5% faster (reproduced, unexplained); the 200 KiB holding cost is consistent with too little
  L1 left for the loads in flight, not proven. The HBM target returns other values than the table; a pinned set-aside
  equal to the table size and eviction from the L2 table to HBM were not built; no power measurements. Repeats (jobs
  9116, 9117) agree within 1.6% on every ratio (median 0.2%, p90 0.6%) and within 0.004 on every w; the first source
  (jobs 9111, 9112) spilled more and gave 200 KiB, L = 8 at 1.16–1.23× (`results/cache_hard/report_*.txt`).

### Request 6: a non-linear mixer per FP32 output word (modes 13, 14; job 9119)
Aim: ASIC resistance. The digest must consume the op's FP32 output bits through a non-linearity, so that op and digest
cannot collapse into one linear map. Per round: the HMMA op of follow-up 5 (TN = 8 or 16), murmur3's fmix32 on every
FP32 output word, a keyed Horner fold (4 rows × 64 bits, u32 keys, one odd multiplier per row); the response is a keyed
BLAKE3 at the end over 48-byte lane records (digest and final address seed). Rule (i): addresses from the data fold;
rule (ii): from the running mixed fold (op on the critical path). Main kernel ÷ read-only chain (the ~29 µs response
hash comes on top), 32 w/SM:

| variant | 1.3 GB B = 8 | 1.3 GB B = 16 | 4 GiB B = 8 | 4 GiB B = 16 |
|---|---|---|---|---|
| TN = 8, op only | 1.014 | 1.006 | 1.022 | 1.011 |
| TN = 8, mixer, rule (i) | 1.210 | 1.042 | 1.241 | 1.039 |
| TN = 8, mixer, rule (ii) | 1.199 | 1.033 | 1.226 | 1.037 |
| TN = 16, op only | 1.027 | 1.546* | 1.037 | 1.618* |
| TN = 16, mixer, rule (i) | 1.586 | 2.217* | 1.629 | 2.314* |
| TN = 16, mixer, rule (ii) | 1.594 | 1.644* | 1.639 | 1.719* |

(*: 128–240 B of local memory per thread, spills; 8–48 B at TN = 8 with B = 16 and 24 B for rule (i) at TN = 16,
B = 8; the read-only chain took 501–507 µs at 1.3 GB and 1,547–1,600 µs at 4 GiB.)
- The mixer is affordable only at TN = 8 with B = 16 (+3–4%; the op alone +1%). Outputs per round do not depend on B,
  so B = 8 carries twice the mixer work per byte read; the extra time matches integer-multiply throughput (~9 IMAD-class
  instructions per output word, mostly the 4-row fold), and rule (ii) is no slower than rule (i): throughput, not
  latency. Every op variant runs at the power cap in back-to-back launches.
- **Exact-sum shares** (traced outputs of the sampled lanes: 8.9 M at TN = 8, 17.9 M at TN = 16): the GPU's FP32 output
  differs from the exact sum in 97.80% (TN = 8) / 97.72% (TN = 16) of outputs (97.0–97.1% at B = 8 with 64 products per
  output, 99.15–99.18% at B = 16 with 128) and from the exact sum rounded once to FP32 in 82.39% (both; 78.4% at B = 8,
  90.3% at B = 16). Where the exact sum is representable in FP32 (|sum| < 2⁵) the GPU misses it in ~92%; above that the
  share differing from the once-rounded sum is 77–96% by binade. Deviations ≤ 3.6e-7 of Σ|a·k|.
- **Consequence:** the FP32 rounding of the tensor core already acts as a non-linearity on 97–99% of the outputs, so
  the per-word mixer was dropped, and with it three of the four fold rows: request 7.

### Request 7: no mixer, one keyed row, 600 rounds, prover and verifier GPU (mode 15; jobs 9120–9122)
The final design above. Its main kernel stays within 1.3–1.6% of the read-only time (about what the op alone cost in
job 9119), so the fold is close to free and the remaining overhead is the fixed response hash.

## Predictions vs outcome
- **Request 7, main kernel:** predicted before the run +6% at B = 8 and +2% at B = 16; measured +1.6% and +1.3% (the
  estimate was too pessimistic at B = 8).
- **Cache-hard lanes, w for an HBM lookup:** prior 0.7 (one random 32 or 64-byte read cost 0.71× a 128-byte read in
  `../read_physics/` job 3448); measured 0.55–0.58 at L = 1 and 0.66–0.68 at L = 4 (and 0.09–0.14 for an L2 copy).
- **Response hash floor:** estimated ~10 µs (16 sequential compressions per chunk plus 8–9 tree levels at ~0.4 µs per
  compression); the fused tail (follow-up 3) showed ~1 µs per compression for a single warp, a floor of ~25 µs, which
  the two-kernel hash (~29 µs) nearly reaches.

## Open points
- No cheater has been run against the lane chain (no attack arm); only the honest prover and the verifier are measured.
- The verifier needs the prover's GPU type (or a bit-accurate model of the H100 HMMA accumulation, not attempted).
- Simplifications not built: drop the address seed's mix64 (the block map already applies mix64 per block; ≤ 1% of a
  step), shrink the lane record to 8 bytes (x_S is a function of D under rule (ii)), a split of the op's cost from the
  fold's at S = 600 (job 9119 suggests the fold costs 0–0.5%).
- Caveats of the final numbers: one GPU type (two units); power from back-to-back launches, not from the timed single
  launches; host launch and response transfer not included.
- The H100 NVL update's option G and lean modes are not measured on the SXM, and the NVL numbers come from one GPU;
  no verifier run on a second NVL.

## Files
| File | What it is | Measured as (in the rows) |
|---|---|---|
| `lane_chain.py` | modes 0–21 and option G (slices), host replay (`replay`, `replay_top`, `response_ref`), `check`, `measure --stage 1..9`, `compare7`, `replot` | `challenge_reads/cr_chain.py` (`cr_chain_hash`); modes 16–21 and G: the H100 NVL update |
| `lane_chain_kernels.cuh` | the CUDA kernels of every mode and the BLAKE3 response kernels | `cr_chain_kernels.cuh` |
| `cache_hard.py` | Stage 3: shared-memory, global and eviction-target tables; `check`, `measure --step 13`, `measure --step 2` | `cr_table.py` (`cr_table_hash`) |
| `cache_hard_kernels.cuh` | the kernels of Stage 3 | `cr_table_kernels.cuh` |
| `report_lane_chain.py` | every lane-chain table of this README from the JSON rows (CPU, seconds) | new |
| `nvl_slices.py`, `nvl_lean.py` | the H100 NVL update: checks and timed sweeps of option G and of the shared and lean modes | `e6.py`, `e10.py` of a working copy |
| `report_nvl.py` | every number of the H100 NVL section from its rows (CPU, instant) | new |
| `report_cache_hard.py` | the Stage 3 tables (`results/cache_hard/report_*.txt`) and figure (CPU) | `results/cr_table/report.py` |
| `plot_followups.py` | `results/lane_chain/followups_9091_9100.png` (CPU) | `results/cr_chain/plot_followups.py` |
| `digest_strength.py`, `digest_strength_percol.py` | follow-up 4's exact probabilities and Monte Carlo (CPU, ~25 s and instant) | `results/cr_chain/task4_exp.py`, `task4_exact_percol.py` |
| `results/lane_chain/` | JSON summaries of every job (`<job>_s<stage>.json`), the prover's and verifier's records of request 7 (`*_records.npz`), the comparison, two figures; the H100 NVL rows `nvl87_s9.json`, `nvl_slices.json`, `nvl_lean.json` | `results/cr_chain/` |
| `results/cache_hard/` | JSON summaries of jobs 9111–9117, the reports, the summary figure | `results/cr_table/` |

`lane_chain.py` and `cache_hard.py` import the numpy BLAKE3 of `../read_physics/core_b3.py` (checked against the
official test vectors). Labels in the rows and the code: "Stage 1/2/3", "follow-up 1–5" (follow-up 4 is "task 4" and
follow-up 5 "task 5" in code comments), "request 6/7"; `measure --stage` 1 = Stage 1, 2 = Stage 2, 3 = follow-ups 1–2,
4 = follow-up 3, 5 = follow-up 5 (tag `_s5`), 6 = its op-only diagnostic (`_s5op`), 7 = follow-up 4's cost, 8 = request 6
(`_s5mix`), 9 = request 7 (`_s9`); `x_chain`, `main_x_chain` = time ÷ the read-only chain of the same point. The BLAKE3
round and permutation in both kernel files are Pearl Research Labs' CUDA code (ISC licence, `../../THIRD_PARTY.md`).

## Running it
From the repository root with `PYTHONPATH=.`, on one H100 80 GB (the measurements allocate the 50.3 GB region; the
checks a 4.5 GiB one). No model or declared table is needed: the region is seeded filler.
```bash
python challenges/lane_chain/lane_chain.py check                       # every mode against the host replay
python challenges/lane_chain/lane_chain.py measure --stage 9           # the final design, S = 600, B = 8 and 16
python challenges/lane_chain/lane_chain.py measure --stage 9 --verify-only   # the same challenges, on a second GPU
python challenges/lane_chain/lane_chain.py compare7 <job>_s9 <job2>_s9_verify # prover vs verifier records (CPU)
python challenges/lane_chain/lane_chain.py measure --stage 1           # ... --stage 8: the earlier steps
python challenges/lane_chain/cache_hard.py check
python challenges/lane_chain/cache_hard.py measure --step 13           # steps 0, 1, 3
python challenges/lane_chain/cache_hard.py measure --step 2
# CPU only, from the shipped rows:
python challenges/lane_chain/report_lane_chain.py
python challenges/lane_chain/report_cache_hard.py 9114_step13 9115_step2
python challenges/lane_chain/lane_chain.py compare7 9121_s9 9122_s9_verify
python challenges/lane_chain/lane_chain.py replot 9020_s1 9042_s2
python challenges/lane_chain/plot_followups.py
python challenges/lane_chain/digest_strength.py; python challenges/lane_chain/digest_strength_percol.py
python challenges/lane_chain/report_nvl.py                            # the H100 NVL section
# H100 NVL update (the sweeps allocate 82.125 GiB: an H100 NVL 94 GB; the checks a 4.5 GiB region):
python challenges/lane_chain/nvl_slices.py check                      # option G, modes 1 and 15
python challenges/lane_chain/nvl_slices.py sweep <out>.json
python challenges/lane_chain/nvl_lean.py check                        # modes 20, 21 bit for bit vs 1, 15
python challenges/lane_chain/nvl_lean.py sweep <out>.json
```
- Output files are tagged with `SLURM_JOB_ID` if set, else `local` (`results/lane_chain/local_s9.json` and so on);
  `--no-power` skips the power windows. `measure --stage 9` takes about 10 s after the build, `check` about 20 s.
- Build: `torch.utils.cpp_extension.load_inline` compiles the kernels on first use into `build/` next to the file
  (`TORCH_CUDA_ARCH_LIST=9.0a`, nvcc and ninja on `PATH`; `lane_chain.py` instantiates about 190 kernels and takes
  minutes on the first build, `cache_hard.py` about 50 s). Run `check` first, optionally under
  `compute-sanitizer --tool memcheck`: the kernels compute addresses from data; every block index is in range by
  construction (multiply-high) and still checked (an out-of-range index would load block 0 and set the error flag), and
  `check` compares every output with the host replay before anything is timed.

## Differences from the measured code
The rows record the sha256 of the sources each job ran (`cr_chain_hash`, `cr_table_hash`: the module file and its
`*_kernels.cuh`, in name order). The shipped files are the revisions of the final jobs: `cr_chain` **5f6bbcf5343c**
(request 7, jobs 9120–9122) and `cr_table` **ef2ddd268a97** (jobs 9113–9117). They differ from those revisions only by:
- **Kernel files: one comment line each.** `lane_chain_kernels.cuh` and `cache_hard_kernels.cuh` equal the measured
  `cr_chain_kernels.cuh` (sha256 `2cf70aabfb8d1a3bf2a8b0be491a15a25c57a74684109467320e7ed0684e0ea2`) and
  `cr_table_kernels.cuh` (`97ce320818273893bad8649df5f92a702157f26cdfe6b2e4478eb79b5c406f92`) except for comment line 1
  of `lane_chain_kernels.cuh` and line 2 of `cache_hard_kernels.cuh` (references to the original working notes
  removed; line count unchanged, so no code changed). Published sha256 of `lane_chain_kernels.cuh`:
  `57051d333780132fb2a80ad05a80181d6b777e237c47266f71b136a61f58ef23`. The other comments still use the original module
  names and the request and task labels above.
- **`lane_chain.py`, `cache_hard.py`:** the cluster's sanitizer gate removed (`ledger_record` only prints, `ledger_ok`
  always allows; both kept because other studies import `lane_chain`); `core_b3` imported from `../read_physics/`; file,
  output and build names (`cr_chain` → `lane_chain`, `cr_table` → `cache_hard`, `results/cr_chain/` →
  `results/lane_chain/`, `results/cr_table/` → `results/cache_hard/`, the extension's name); the source hash now covers
  the public files, so new rows record other hashes; `replot` takes its colours from `common/plotstyle.py`; the header
  and a few comments rewritten. No mode, kernel, key schedule, constant, CLI or row field changed. The inline launcher
  includes the kernel file by its absolute path, so the build tag (`source_tag` in the rows) depends on where the
  repository lives.
- **Earlier jobs ran earlier revisions** (12-character `cr_chain_hash`): 9020 and 9022 `800e7f1d101f`, 9031
  `33e35b5763ec`, 9042 `20ab87f70e33`, 9091 `f2756e47f9b0`, 9094 `0f46cd7b9f1a`, 9100 and 9103 `41b3fbe12ae4`, 9107
  `01d259f98107`, 9109 `cfaa432b7551`, 9119 `4875aa935c15`; cache-hard 9111/9112 `a774495aae5e`. Besides new modes,
  two changes touched existing code. After job 9022 the response's leaf kernel stages its chunks in shared memory
  (response hash 29–33 µs instead of 37–56 µs; main kernels unchanged). From job 9091 on, counter and chain use one
  data buffer instead of two and the bounds check is branch-free (needed for B = 32): Stage 1's kernels in job 9091
  are within −0.8% … +0.4% of job 9020 at 1.3 GB and 4 GiB, except where the old code spilled (64 w/SM, B = 16: now
  19–38% faster), but digest (a)'s main kernel at 1.3 GB, 32 w/SM is 719.8 µs at B = 4 in job 9094 against 650.8 µs
  in job 9042 (B = 8: 570.6 vs 555.3 µs; B = 16: 508.6 vs 510.5 µs), so the Stage 2 table is data of the older code.
  The cache-hard first source (9111/9112) kept the NH keys in registers in the table modes and lacked the
  shared-memory controls.
- **Analysis scripts:** `report_cache_hard.py`, `plot_followups.py`, `digest_strength*.py` changed only in paths and
  header comments. `report_cache_hard.py` reproduces `report_9114_9115.txt` and `report_9116_9117.txt` byte for byte;
  the shipped `report_9111_9112.txt` is its fresh output, which differs from the recorded one only in a label ("load
  stamps" → "stamps entry->barrier"). `compare7` reproduces `9121_9122_s9_compare.json` byte for byte.
- **Not included:** the per-launch CSV rows, the per-job figures and the job logs (release asset below); the working
  notes of the study.

- **H100 NVL update (2026-12-13).** `lane_chain.py` and `lane_chain_kernels.cuh` are byte-identical to the module the
  `nvl_lean.py` sweep ran (build tag `3c25bf2563` under its original path). New: option G (`Chain(..., G=, Q=)`,
  `set_slices`), modes 16–21, the host replay with G and with the shared and lean modes mapped to the mode they compute
  (`SHMAP`). Modes 0–15 compute exactly what they computed before, but their compiled code changed (same GPU and
  toolchain, section 4 of `report_nvl.py`): registers per thread of mode 15 at B = 8 from 50 to 56; at B = 16 still 64,
  now with 8 B of local memory (its accesses outside the main loop in the disassembly); mode 1 at B = 16 from 46 to 53.
  Their speed in this revision was not compared with the published revision under the same conditions. The
  `nvl_slices.py` sweep ran an earlier revision of the module (modes 0–15 and option G; build tag `bf5cd7afd0`); the
  later changes reach modes 1 and 15 only through compile-time switches that are off for them, but that revision's
  machine code was not compared with this one. `lane_chain.py check` was not rerun on this revision; it now also runs
  modes 17 and 20; the new modes were checked by `nvl_slices.py check` and `nvl_lean.py check`. Modes 16 and 19 (the
  tensor work behind the next loads; diagnostic) have no rows here. `nvl_slices.py` and `nvl_lean.py` ran as `e6.py` and
  `e10.py` of a working copy and differ only in the module import, the docstrings and usage strings. In the three rows
  the GPU's UUID is replaced by `GPU-10`; nothing else changed.
## Release asset `lane_chain`
`lane_chain.tar.gz`, unpacked with `tar -xzf lane_chain.tar.gz -C challenges/lane_chain` (4.9 MB, 58 files):
`results/lane_chain/*.csv` (one row per timed launch, every job), the per-job figures (`9020_s1.png` … `9109_s7.png`),
the bring-up and measurement logs (`check1.txt` … `check11.txt`, `measure_*.txt`); `results/cache_hard/*.csv`, its logs
and the summary figures of the first source and the repeats. The logs are the jobs' output without the cluster
wrapper's banner, with paths replaced by placeholders (`<original tree>`); their clock times are the server's UTC.
