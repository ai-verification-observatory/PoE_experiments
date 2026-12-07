# Two external memory-challenge designs against read-only time, like for like on our H100

How expensive is a memory challenge for the honest prover, measured against the time it takes just to read the same
bytes in the same pattern? This study runs two published GPU memory-challenge designs on our H100, each next to a
read-only reference of its own shape, in the same job and interleaved launch by launch. It also runs our lane-chained
challenge (`../lane_chain/`, mode 15) at both shapes.

- **verification-arena's probe chase** costs **1.20×** the read-only chain of the same shape (4,224 chains ×
  1,200 rounds × 8 probes of 128 B; 2,302.9 µs vs 1,916.6 µs). **Ours costs 1.04×** at the same shape (1.02× without
  its fixed 28.7 µs response hash).
- **Amodo Memory-Accounting's static chain** costs **42×** the read-only floor of its shape (one chain of 128 dependent
  1 MiB reads; 15,565 µs vs 368.6 µs) and 269× a bulk read of the same bytes. 83% of its time is spent in the per-link
  int8 tensor-core matmul with per-output mixing and hashing.
- A single chain of dependent 1 MiB links is slow even when it only reads: 6.4× a bulk read, because every link needs a
  grid-wide synchronisation. Designs with many independent lanes (verification-arena, ours) read close to bulk speed:
  the read-only chain of shape A is 1.12× bulk.

All numbers: one H100 80GB HBM3 SXM (GPU-05, 132 SMs, 50 MB L2, 700 W cap, driver 580.173.02, torch
2.14.1+cu130), 2026-12-06 around 12:00 CET, jobs 9481 (shape A) and 9482 (shape B); bring-ups 9479 and 9480.

## The designs

**verification-arena** ([github.com/sg-ai-safety-hub/verification-arena](https://github.com/sg-ai-safety-hub/verification-arena),
commit 9dfbc91) is a testbed for software-only compute verification, initialised with memory exhaustion and link
exhaustion (H200 NVL, Qwen2.5-32B). Its residency challenge is a probe chase (`schemes/memory_link_exhaustion/gpu/cuda/chase.cu`):
the arena is a table of 64 MiB granules; a challenge picks a window of nb = 11 consecutive 4 GiB blocks (44 GiB) from
the nonce, and runs K = 4,224 chains (132 × 32, one warp each) for P = 1,200 rounds. Per round a chain draws 8 chunk
indices of 128 B from its state, the 32 lanes load the 8 chunks, each lane mixes its words in (t = rotl(t ⊕ w, 23) · c
in the final configuration, `VARENA_CHASE_MIX=1`), and the warp sum of the lanes weighted by 31^popcount(lane) is the
next state. The answer is the 4,224 final states (5.19 GB read per answer); integer arithmetic, replayable on a CPU
(their `encodings/ref.py`). Their published figure: the chase kernel alone takes 3.30 ms on an H200 NVL with its
key-value and noise-ring features on (docs/RESULTS.md); they have no read-only measurement of their own.

**Amodo Memory-Accounting** ([github.com/Amodo-Design/Memory-Accounting](https://github.com/Amodo-Design/Memory-Accounting),
commit c2c06a2; protocol in [their blog post](https://amododesign.com/notes/2026-11-24-memory-accounting/)) is a Proof
of Specific Memory: the stored array is VDE-encoded (p = 2^89 − 1), and a challenge is one chain of n = 128 links. Per
link the prover fetches the 1 MiB block chosen by the previous digest, replaces every 32-byte group by its keyed
BLAKE3 image (`img = 1`), multiplies the block (1,024 × 1,024 int8) by a nonce-derived 1,024 × 2,048 int8 matrix on the
tensor cores (WMMA), mixes each output and folds them with a polynomial hash mod 2^61 − 1, and a finish kernel folds
the partials into a SipHash digest that picks the next block. The honest path never decodes the encoding (mode 0).
Their published figure: an honest static round trip of 17,530 µs on an H200 NVL, network and pre-armed CUDA graph
included (blog appendix).

**Ours** is the lane-chained challenge of `../lane_chain/` in mode 15 (`nomix_ii`, TN = 8): 4,224 warps as independent
lanes, each step reads B = 8 random 128-B blocks of a 48,000 MiB region, an FP16 tensor-core op and one keyed 64-bit
fold row per round give the next addresses, and the response is the keyed BLAKE3 of the lane records (two small
kernels, about 28 µs).

## How the comparison was run

**One job per shape**, every variant on the same region: 48,000 MiB of random finite E4M3 bytes (lane_chain's filler,
seed 20261204). Each variant ran 21 timed launches, interleaved launch by launch with the others, each with a fresh
nonce and a 256 MiB L2-evicting write before it; host-side preparation (nonce slot, parameter block, bulk offset) is
done before the flush, outside the timed window; time = CUDA events around the main kernel (and the response hash,
for ours), median of the 21. Power and clocks come from a separate back-to-back window of about 1.5 s per variant (the
GPU's energy counter). The node was shared with jobs on other GPUs; no quiet window was sought.

**Shape A, verification-arena** (`verification_arena.py`):
- **A1**: their `chase.cu` and `bfly.cuh`, copied verbatim, built as their `build.py` builds them for the final
  configuration (`-O3 -lineinfo -DVARENA_CHASE_MIX=1 -DVARENA_CHASE_WIDE=1`, sm_90a) and launched with exactly the
  arguments of their `chase_honest_launch`: 528 CTAs of 8 warps, K 4,224, P 1,200, nb 11, nonce and answers in pinned
  host memory. The region is seen through their granule table (`ch_granules_mix` of 750 filler granules: 768 entries,
  12 blocks of 64).
- **A2, the read-only reference**: lane_chain mode 1 (`chain`) with the same lanes, rounds and probes (4,224 × 1,200
  × 8 × 128 B = 5,190,451,200 B): every step's addresses come from the data just read, with no mixing.
- **A3, ours**: lane_chain mode 15 at the same shape (S 1,200, B 8, 32 warps per SM).
- **bulk**: a grid-stride streaming read of the same byte count from a nonce-chosen offset.

**Shape B, Amodo** (`amodo_accounting.py`):
- **B1**: their `posm.cu`, `posm_core.h`, `codec89.h`, `field89.h`, copied verbatim, built as their `core/backend.py`
  builds them (`#include <torch/extension.h>` prepended, `-O3 -DPOSM_VDE_BITS=89 -DPOSM_GROUP64=0 -DPOSM_PACKED128=1`)
  and driven as their `prover/strategies.py` DeviceProver drives them: `chain_multi`, tensor-core path, CUDA graph,
  264 groups of 256 threads; parameters from their `pack_params` for a 48,000-block contiguous array, 1 MiB blocks,
  n 128, k 1,024, r 2,048, g 1, VDE encoding, image on, mode 0, keys `Keys.deterministic(20261124)`.
- **B2, the read-only reference**: our kernels (`readonly_floor_kernels.cuh`), one chain of 128 dependent 1 MiB reads.
  Link l reads all 65,536 16-byte words of block j_l, S_l = Σ_p (w0_p + ka + p·G1)(w1_p + kb + p·G2) mod 2^64,
  d_{l+1} = fmix64(S_l ⊕ d_l ⊕ (l + 1)·STEP), j_{l+1} = ⌊d_{l+1} · nblk / 2^64⌋. Three launch structures, two geometries
  each: a CUDA graph of a read and a finish kernel per link (Amodo's structure), a graph of one fused kernel per link
  (the last CTA folds), and one persistent cooperative kernel with a grid-wide sync per link (grid checked against the
  co-resident capacity before every launch). **The fastest, persistent 132 × 512, is the floor.**
- **B3, ours**: lane_chain mode 15 at S 32 (138,412,032 B, 3.1% more than 128 MiB: S must be a multiple of 4), and the
  read-only lane chain at the same S (B3ref). This is 4,224 lanes of 32 dependent steps, not one chain of 128 links.
- **bulk**: streaming reads of 134,217,728 B and 138,412,032 B.

## Results

Table 1 (`tables.py`; the summary of record is `results/cr_xcmp_points.csv`). Time = median of 21 launches of the
main kernel, plus the response hash for ours; × read-only: shape A against A2, shape B against the floor (persistent
132 × 512); × bulk: against the bulk read of the same byte count. W and MHz: the back-to-back power window.

| shape | design | bytes | time µs (main / hash) | min–max µs | TB/s | × read-only | × bulk | W | MHz median / min |
|---|---|---|---|---|---|---|---|---|---|
| A | read-only lane chain (lane_chain mode 1, S 1200, B 8) | 5,190,451,200 | 1,916.6 | 1,910.4–1,930.4 | 2.708 | 1.000 | 1.12 | 629.4 | 1980 / 1980 |
| A | **verification-arena** `chase_honest` | 5,190,451,200 | 2,302.9 | 2,290.9–2,316.6 | 2.254 | **1.202** | 1.35 | 620.9 | 1980 / 1980 |
| A | **ours**: lane_chain mode 15 (S 1200, B 8) | 5,190,451,200 | 1,989.5 (1,960.5 / 28.7) | 1,982.1–1,997.2 | 2.609 | **1.038** | 1.16 | 678.6 | 1950 / 1725 |
| A | bulk streaming read | 5,190,451,200 | 1,711.8 | 1,705.0–1,721.7 | 3.032 | 0.893 | 1.00 | 548.4 | 1980 / 1980 |
| B | **Amodo** honest static chain (graph path, image on) | 134,217,728 | 15,564.7 | 15,447.0–15,860.8 | 0.008623 | **42.2** | 269.5 | 270.5 | 1980 / 1980 |
| B | read-only chain: graph of read + finish kernels per link, 256 × 256 | 134,217,728 | 493.8 | 490.3–499.3 | 0.2718 | 1.340 | 8.55 | 181.1 | 1980 / 1980 |
| B | read-only chain: graph of read + finish kernels per link, 128 × 512 | 134,217,728 | 494.8 | 490.6–498.8 | 0.2713 | 1.342 | 8.57 | 180.3 | 1980 / 1980 |
| B | read-only chain: graph of one fused kernel per link, 256 × 256 | 134,217,728 | 513.6 | 508.9–519.0 | 0.2613 | 1.393 | 8.89 | 180.9 | 1980 / 1980 |
| B | read-only chain: graph of one fused kernel per link, 128 × 512 | 134,217,728 | 534.2 | 528.8–538.8 | 0.2512 | 1.449 | 9.25 | 195.0 | 1980 / 1980 |
| B | read-only chain: persistent kernel, grid sync per link, 264 × 256 | 134,217,728 | 422.3 | 418.1–428.5 | 0.3178 | 1.146 | 7.31 | 213.0 | 1980 / 1980 |
| B | read-only chain: persistent kernel, grid sync per link, 132 × 512 (**the floor**) | 134,217,728 | 368.6 | 364.9–373.6 | 0.3641 | 1.000 | 6.38 | 217.4 | 1980 / 1980 |
| B | ours: lane_chain mode 15, S 32 (4,224 lanes × 32 steps) | 138,412,032 | 92.5 (64.1 / 28.4) | 91.4–94.3 | 1.497 | — | 1.59 | 536.9 | 1980 / 1980 |
| B | read-only lane chain, S 32 (lane_chain mode 1) | 138,412,032 | 63.3 | 61.9–65.0 | 2.186 | — | 1.09 | 597.5 | 1980 / 1980 |
| B | bulk streaming read, 128 MiB | 134,217,728 | 57.8 | 56.5–58.7 | 2.324 | — | 1.00 | 510.0 | 1980 / 1980 |
| B | bulk streaming read, 138 MB | 138,412,032 | 58.3 | 56.6–60.4 | 2.374 | — | 1.00 | 504.4 | 1980 / 1980 |

- **Shape A:** verification-arena 1.202× the read-only chain; ours 1.038× with the response hash, 1.023× for the
  main kernel alone.
- **Shape B, per link:** Amodo 121.6 µs, the floor 2.88 µs (the graph of read + finish kernels 3.86 µs), a bulk read
  0.45 µs per MiB.
- **Ours at shape B** is 1.013× its own read-only lane chain for the main kernel and 1.460× with the hash, which is a
  fixed ~28 µs and weighs heavily at this small size. Its ratio to the shape-B floor (0.25) would compare different
  structures, so the table leaves it out.

**Where Amodo's time goes** (Table 2, `tables.py`): a CUPTI profile of 3 chains on the plain multi-kernel enqueue
(a CUDA graph hides per-kernel times); the sum, 15,755 µs per chain, is close to the 15,565 µs timed through the graph.

| kernel | calls per chain | µs per chain | µs per link | share |
|---|---|---|---|---|
| `posm_link_partial_tc_kernel`: int8 WMMA matmul, per-output mixing, polynomial hash | 128 | 13,130.5 | 102.6 | 83.3% |
| `posm_link_finish_kernel`: one CTA folds the partials, next block | 128 | 1,620.3 | 12.7 | 10.3% |
| `posm_prepare_kernel`: fetch + BLAKE3 image of 32,768 groups | 128 | 970.6 | 7.6 | 6.2% |
| per-chain setup: matrix, column constants, power table, init | 1 each | 20.2, 5.5, 4.6, 2.8 | | 0.2% |
| parameter copy (host to device) | 1 | 0.9 | | 0.0% |

The matmul per link is 1,024 × 1,024 times 1,024 × 2,048 int8 = 4.29 G op; at 102.6 µs per partial launch that is an
effective 41.9 T op/s, about 2% of the H100's dense int8 peak (1,979 T op/s, spec). The kernel also mixes and hashes
each of the 2,097,152 outputs of a link.

**Estimates before the measurement vs outcome.** From the published H200 figures we had estimated verification-arena at
about 1.6–1.7× a same-shape read-only chain (about 2.5× a bulk read), and Amodo at about 50–130× a chained-read floor
(about 500× a bulk read). Measured: 1.20× (1.35× bulk) and 42× (269× bulk). The verification-arena estimate was too
high: its published times include the key-value and ring features and serving.

## Correctness checks

Every variant's output was checked before and after the timed launches; all 15 points are verified (`verified` in the
summary rows; details under `verify` in the job JSONs).
- **verification-arena (A1):** a numpy port of their `ref.py` `ch_chain` replays 12 sampled chains of a verification
  launch and of the last timed launch, every probe address and word (115,200 probes each): the chain states equal the
  GPU's; a repeated launch gives the same answers. Offline, `reference_check.py` runs **their own `ref.py`** on the
  probed chunks of two chains saved from the GPU (`results/9481_xva_probes.npz`, 2 chains × 1,200 rounds × 8 probes): it
  gives the GPU's chain states. The port itself equals `ref.py` on the granule table, the window geometry (202 nonces)
  and 6 whole chains at P = 1,200 on synthetic contents.
- **Amodo (B1):** a numpy port of their `core/reference.py` `chain` replays all 128 links of a verification challenge
  and of the last timed challenge (about 23 s on the host each): the 128-bit digest and the whole 128-block trace equal
  the GPU's. `reference_check.py` checks the port against **their `reference.py` and `params.py`**: splitmix64,
  siphash24_128, the chain keys, the mod 2^61 − 1 arithmetic, the matrix at k 1,024 × r 2,048, the BLAKE3 images,
  `pack_params` at the experiment geometry (3 nonces) and 6 whole chains at three small shapes with the image on.
- **Read-only floors (B2):** a host replay of every link (digest and trace), verification and last timed challenge.
- **Ours (A2, A3, B3, B3ref):** lane_chain's own verification (a trace launch with the same nonce, 12 sampled lanes
  replayed on the host, a repeated launch identical). **Bulk:** the host sum of the range.
- **Bring-up** (`check`, jobs 9479 and 9480), each first under compute-sanitizer memcheck (0 errors), then at full speed:
  shape A 48 verified launches (bulk on 14 ranges up to 5.19 GB; the chase at nb 1, 2, 11 × five (K, P) × 2 nonces,
  replayed and repeated; lane_chain modes 1 and 15 at S 4 and 12); shape B 44 (bulk on 10 ranges; B1 with n 3, 5 and
  128 through the graph and n 2 without, 2 nonces each; all six B2 configurations at n 3 and 128; lane_chain modes 15
  and 1 at S 32). The chase, B1 and B2 ran over the full 48,000 MiB region (offsets beyond 2^32).
- `reference_check.py` was rerun on the public files (CPU, about 40 s): every check passes.

## Caveats

- **verification-arena** ran without its key-value block table, tagged key-value reads and noise-ring guard (its final
  configuration uses `kv-table 3` and `ring-chase-guard 24`); the granule table holds filler granules only. Its filler
  is our random bytes, not its butterfly encoding (the chase reads raw words, so the content does not change its
  traffic). It was launched directly, not through its CUDA graph. With those features on it is likely slower than our
  2.30 ms.
- **Amodo** ran on the plain graph path of `chain_multi`, not its armed graph with a host-flag wait node; the 35-word
  parameter block was uploaded before the timed window (theirs: inside it). This favours Amodo. Its array is one
  contiguous block of random bytes (no segment table, not an encoded model image); the honest path never decodes, so
  the content does not change the work. The start block j0 comes from splitmix64(nonce ⊕ 0x4A30) and the keys from
  `Keys.deterministic` (reproducible) instead of a fresh random draw.
- **The shape-B floor** was searched only over two persistent geometries; a cluster or distributed-shared-memory
  reduction or other grid sizes might go lower, which would raise Amodo's ratio.
- **GPU time only**: no host launch, response transfer or network. One GPU, one job per shape.
- **Power** comes from back-to-back windows, not from the timed single launches. Our A3 window hit the 700 W cap
  (81% of samples, clock down to 1,725 MHz); the interleaved timed launches show no such slowdown in their spread.
- **Published figures**, for context only (not like for like): verification-arena's chase 3.30 ms on an H200 NVL with
  its features on (ours 2.30 ms on the H100 SXM with them off); Amodo's honest static round trip 17,530 µs on an H200
  NVL including the network and the armed graph (ours 15,565 µs of GPU time).
- **The job JSONs' totals** (`median_total_us`, and the ratios `x_readonly`, `x_floor`, `x_bulk` computed from them)
  include the empty interval between the last two CUDA events (about 2.85 µs) for variants without a response hash,
  e.g. Amodo 41.9× the floor and 256× bulk there. The summary of record and the tables above leave it out.

## Files

| Public | Private name (in the rows) | What it is |
|---|---|---|
| `verification_arena.py` | `cr_xva.py` | shape A: launchers of A1 (their chase), A2/A3 (lane_chain) and bulk, the port of their `ref.py`, `check` and `measure` |
| `verification_arena_chase.cu`, `verification_arena_bfly.cuh` | `cr_xva_chase.cu`, `cr_xva_bfly.cuh` | verification-arena's `chase.cu` and `bfly.cuh` at 9dfbc91, verbatim (Apache-2.0) |
| `amodo_accounting.py` | `cr_xam.py` | shape B: launchers of B1 (their chain), B2, B3 and bulk, the port of their `reference.py`/`params.py`, `check`, `measure` and the per-kernel split |
| `amodo_posm.cu`, `amodo_posm_core.h`, `amodo_codec89.h`, `amodo_field89.h` | `cr_xam_posm.cu`, `cr_xam_posm_core.h`, `cr_xam_codec89.h`, `cr_xam_field89.h` | Amodo's kernels at c2c06a2, verbatim (no licence in their repository; provenance in the headers and `../../THIRD_PARTY.md`) |
| `readonly_floor_kernels.cuh` | `cr_xam_kernels.cuh` | ours: the B2 read-only chain (three launch structures) and the bulk read |
| `reference_check.py` | `cr_xcmp_refcheck.py` | CPU check of both ports against the authors' reference code (clones at `<AMODO_SRC>`, `<VARENA_SRC>`) |
| `tables.py` | (new) | recomputes the summary of record from the per-launch rows and prints Tables 1 and 2 |
| `../lane_chain/lane_chain.py` | `cr_chain.py` | our challenge (modes 1 and 15), imported, not copied; `core_b3` from `../read_physics/` |
| `results/9481_xva.csv`, `results/9482_xam.csv` | | one row per timed launch (84 and 231): variant, nonce, bytes, main kernel and hash intervals |
| `results/9481_xva.json`, `results/9482_xam.json` | | job summaries: GPU state before and after, source hashes, region checksum, per-variant medians, verification, kernel resources, power windows, timed nonces; 9482 also the B1 split and keys |
| `results/9481_xva_probes.npz` | | the probes (chunk indices, words) and final states of two A1 chains, read by `reference_check.py` |
| `results/cr_xcmp_points.csv`, `.json` | | the summary of record (one row per variant), reproduced by `tables.py` |

Labels in the rows: `cr_xva`, `cr_xam` are the old module names, `cr_chain_hash` is the hash of `lane_chain.py`'s
sources (`cr_chain` then); variants `A1_chase`, `A2_chain`, `A3_nomix`, `B1_posm`, `B2_<structure>_<grid>x<threads>`,
`B3_nomix_S32`, `B3ref_chain_S32`, `bulk*` as above.

## Running it

From the repository root, with `PYTHONPATH=.`, on one H100 80 GB (the region takes 48,000 MiB of HBM; nvcc and ninja on
`PATH`; `pynvml` for the power windows):
```bash
python memory_challenges/comparison/tables.py                       # CPU, seconds: Tables 1 and 2 from the rows
python memory_challenges/comparison/verification_arena.py check     # bring-up: every kernel against the host replays
python memory_challenges/comparison/verification_arena.py measure   # shape A (writes results/<job>_xva.*)
python memory_challenges/comparison/amodo_accounting.py check
python memory_challenges/comparison/amodo_accounting.py measure     # shape B (writes results/<job>_xam.*)
AMODO_SRC=<clone of Memory-Accounting at c2c06a2> VARENA_SRC=<clone of verification-arena at 9dfbc91> \
  python -I memory_challenges/comparison/reference_check.py memory_challenges/comparison/results/9481_xva_probes.npz
```
- `measure --no-power` skips the power windows. `<job>` is `SLURM_JOB_ID` if set, else `local`.
- Kernels are compiled on first use with `torch.utils.cpp_extension.load_inline` into `build/` next to the sources
  (about 45 s for the chase, 55 s for Amodo's kernels; `TORCH_CUDA_ARCH_LIST=9.0a`). Amodo's headers are written under
  their include names (`posm_core.h`, ...) into the build folder, as is verification-arena's `bfly.cuh`.
- Run `check` first, optionally under `compute-sanitizer --tool memcheck` with `HK_SANITIZE=1`: the kernels compute
  addresses from data they read.
- `reference_check.py` needs only the CPU. It imports Amodo's pure-Python `memory_accounting.core` from `<AMODO_SRC>`
  and loads verification-arena's `ref.py` by path from `<VARENA_SRC>`; run it with `python -I` from outside the clones.

## Differences from the measured code
The rows record the sha256 of the measured sources (`module_hash`): `cr_xva` (= `cr_xva.py`, `cr_xva_bfly.cuh`,
`cr_xva_chase.cu`) `79b4b5aea6d1aa51987bd1c697b4357db373ff110fee6ca80716abdfd43c6ac3`; `cr_xam` (= `cr_xam.py` and its
five `cr_xam_*` sources) `86240751b7153d034e67c0198af8f53007cf684f1a128380e3d1263bd237a0bf`; `cr_chain`
`5f6bbcf5343c144e71c21ad551b018f7a99135e4b90a3ac945c8a670abb1ac7d`. The public files differ from them only by:
- the cluster's sanitizer gate removed: `check` no longer writes a ledger entry, `measure` no longer requires one for
  itself and for `cr_chain`; the `--ref cr_chain` argument, which only named the imported module for that gate, is no
  longer needed (extra arguments are ignored, as before);
- `module_hash` hashes an explicit list of the module's files instead of a glob over the private name prefix;
- imports: `cr_chain` → `lane_chain` (`../lane_chain/`), `core_b3` from `../read_physics/`; file names; the output
  folder `results/` (was `results/cr_xcmp/`); build folders and extension module names;
- `reference_check.py`: the two clones come from `AMODO_SRC` and `VARENA_SRC` instead of positional arguments, our
  modules' folder from the script's own location, and the repository root is put on `sys.path` (`read_physics`
  imports `common.paths`); probe files are still positional arguments;
- comments and usage lines, including the first lines of `readonly_floor_kernels.cuh`.

No kernel source, launch argument, constant, seed or timing step changed. The CUDA and C++ sources embedded in the
modules are unchanged (their error messages still say `cr_xva` / `cr_xam`) apart from the absolute include paths, so
the recorded extension tags of the chase (`a475da8478`) and of B2/bulk (`3a5842db74`) are path dependent and differ;
Amodo's extension source has no path in it and its tag, `9321bb8a62`, is reproduced from the public files. The six
third-party files are byte-identical to the measured copies, which are byte-identical to the originals apart from the
3-line provenance header. `tables.py` reproduces `results/cr_xcmp_points.csv` and `.json` field for field.
