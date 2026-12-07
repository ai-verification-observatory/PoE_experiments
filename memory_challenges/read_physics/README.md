# Challenge reads: how fast an honest H100 answers a sparse memory challenge

A verifier checks that the declared, rotated weights are resident in HBM by challenging them directly, at random, with
a tight deadline. Per MLP row the prover reads one aligned unit of U bytes at a keyed offset and folds it into the
response; an honest prover only reads, a cheater with a compact form must rebuild the challenged bytes first. This study
measures the honest side on real weights: the read itself, the cost of hashing it, the cost of computing a response on
the tensor cores while reading (near-ridge challenges), and what a cheater could compute next to a full-rate
challenge. The designs that came out of the red-team exercise (`../tile_challenge/`) build on these kernels.

All measurements: one H100 SXM 80 GB (HBM3, 3.35 TB/s spec, 700 W cap), the real Qwen3-32B BF16 checkpoint resident
(62 GB, 3,604,480 MLP rows, 50.33 GB), 30 fresh-seed repeats per point. Tables and figures: `analysis.ipynb` (CPU,
seconds).

## Results
**1. Honest read speed** (`core.py`, job 3448; `core_ro.py`, job 4105):

| Read | Time | Rows/s | Useful TB/s | Bulk ÷ challenge |
|---|---|---|---|---|
| U = 32 B, NH hash | 126.1 µs | 28.6 G | 0.92 | 130× |
| U = 64 B, NH hash | 128.8 µs | 28.0 G | 1.79 | 127× |
| U = 128 B, NH hash | 181.2 µs | 19.9 G | 2.55 | 90× |
| U = 64 B, best read-only (ridge, m = 0) | 124.5 µs | 28.9 G | 1.85 | |
| U = 128 B, best read-only (ridge8, m = 0) | 172.0 µs | 21.0 G | 2.68 | |
| bulk, every byte | 16.35 ms | | 3.08 (92% of spec) | 1 |

- A one-row challenge through the same launch path takes 10.6 µs: the fixed latency.
- The NH hash costs nothing measurable: read-only twins of the same kernels match it within 0.2% (U = 32, 64, bulk)
  and 1.1% (U = 128). The ridge kernels' 3–4% lead comes from their load structure.
- **Keyed BLAKE3** (the verifier must not see plaintext, and the response must be collision resistant for prover and
  verifier, so every challenged byte goes through BLAKE3 itself): the best bit-exact kernels of four optimisation
  tracks (`b3_u32.py`, `b3_u64.py`, `b3_u128.py`, `b3_bulk.py`, harness `bench_b3.py`, reference `core_b3.py`) take
  184.4 µs (U = 32), 182.0 µs (U = 64), 325.1 µs (U = 128) and 28.1 ms (bulk): 1.47×, 1.47×, 1.9× and 1.7× the
  read-only time. Hashing at about 22–27 G compressions/s under the 700 W cap is the limit. (The challenge designs
  in `../tile_challenge/` avoid this: they fold with exact integer arithmetic and hash only 16 group sums.)

**2. Number format vs kernel** (`fmt_iso.py`, jobs 3561–3563; A-B-A: BF16, the same weights in FP8, BF16 reloaded):
the read time does not depend on the format (≤ 0.4%); the 5% gap between `core` U = 128 and `ridge8` is the kernel.

**3. Near-ridge challenges** (`ridge.py` BF16 U = 64, job 3505; `ridge8.py` FP8 U = 128, jobs 3541/3542): per row the
kernel reads one unit and computes y = w·X on the tensor cores, X with m columns derived from the nonce, fused with
the read. Can the response keep the tensor cores busy, so that a cheater has no idle compute left?
- **No, on H100 with these kernels.** The largest m within 5% of read-only is 64 for both: BF16 128.9 µs (+3.5%,
  115 TFLOP/s, 0.16 of cuBLAS), FP8 178.6 µs (+3.8%, 331 TFLOP/s, 0.26 of cuBLAS FP8).
- ≥ 80% of cuBLAS needs m = 512 (BF16, 1.66× the read-only time) or m ≥ 384 (FP8, 1.9×).
- **Power:** the FP8 read alone draws about 624 W of the 700 W cap; any m ≥ 16 run back to back hits the cap, and
  m = 64 becomes +8.5%.
- Anchors: the response matches a float64 reference within 2⁻¹⁸·Σ|w·x| (BF16) or 2⁻⁸·Σ|w·x| (FP8) on every checked row;
  outputs are bitwise deterministic; our FP8 quantiser reproduces Qwen3-8B-FP8 bit for bit (job 3528); telemetry costs
  < 0.4%.

**4. Cheater proxy** (`proxy.py`, jobs 3566–3569): the read-only kernels restricted to N_r SMs at 1 CTA per SM, next to a
stream of cuBLAS FP8 GEMMs on the other SMs. A full-rate challenge needs every SM: at 1 CTA per SM on all 132 SMs the
read already takes 1.24×, and on 100 SMs 1.48–1.54×; a single challenge released with the GEMM stream takes 1.64–1.72×
at N_r = 100 while the GEMMs reach only about 30% of their back-to-back rate. **No partition stays within +10%.**

**The GPU fault of 2026-11-02.** A first FP8 kernel (ridge8 v3) faulted with an illegal memory access: ptxas reused
accumulator registers as scratch while earlier wgmma instructions were still in flight, on the timing path only. The
reported numbers use v1, which a SASS hazard scan (`tools/ridge8_sass_check.py`) clears; v3 is removed from this
repository.

**5. Sparse 128-B reads: volume per launch and concurrency within a launch** (`volume_sweep.py`, job 8965; 2026-12-04;
filler, not the checkpoint). Are sparse HBM reads efficient only above some total volume per launch? And how many reads
must one launch keep in flight to reach peak, which is what a chained challenge without a global barrier needs
(`../lane_chain/`)?
- **Setup:** the read-only challenge kernel `core_ro.Challenge`, unchanged (U = 128, subset mode, evict-first loads,
  bounds checks on), over 48,000 MiB of random filler (the size of the red-team table) viewed as 512-B rows: a launch
  reads S random 128-B blocks anywhere in the region (rows drawn with replacement: about 16% repeats at 4 GiB, mostly
  far apart in time). A fresh seed and a 256 MiB L2-evicting write before every timed launch, CUDA events around one
  launch, 1 warm-up + 15 timed launches per point (7 for the five candidate configurations). The GPU was idle at the
  start (0% utilisation, 4 MiB used); other jobs ran on other GPUs of the node. Every configuration's responses equal
  `core_ro.reference` (check job 8964, under compute-sanitizer, then at full speed), and the full region was checked the
  same way inside the measurement.
- **Full configuration** (the fastest of five candidates at 2 GiB): 4 threads per row, 4 rows per thread, 256-thread
  blocks, 4 blocks per SM (32 warps per SM): 830.5 µs = 2.59 TB/s at 2 GiB.
- **Sweep 1, volume per launch** (full configuration, median of 15):

  | Volume | 128 KiB | 512 KiB | 2 MiB | 8 MiB | 32 MiB | 128 MiB | 512 MiB | 2 GiB | 4 GiB |
  |---|---|---|---|---|---|---|---|---|---|
  | Time (µs) | 11.6 | 11.7 | 11.9 | 13.7 | 23.9 | 64.9 | 220.4 | 826.7 | 1,604.0 |
  | TB/s | 0.011 | 0.045 | 0.18 | 0.61 | 1.41 | 2.07 | 2.44 | 2.60 | 2.68 |

  An empty launch of the same kernel (S = 1) takes 8.8 µs, a trivial torch kernel 4.7 µs. Fit time = a + volume / BW
  over all nine points: a = 14.0 µs, BW = 2.69 TB/s; the effective bandwidth reaches 50% of BW at 36 MiB and 90% at
  322 MiB per launch (fit on ≥ 8 MiB only: a = 16.0 µs, BW = 2.69 TB/s, 41 and 370 MiB).
- **Sweep 2, concurrency within one launch** (2 GiB per launch; active warps from grid size and occupancy; R = 1, 2, 4
  rows in flight per thread, T = 8 threads per row unless noted):

  | Active warps per SM | 0.5 | 1 | 2 | 4 | 8 | 16 | 32 | 48 | 64 |
  |---|---|---|---|---|---|---|---|---|---|
  | TB/s (range over R) | 0.045–0.049 | 0.091–0.098 | 0.18–0.20 | 0.37–0.39 | 0.71–0.76 | 1.29–1.38 | 2.02–2.14 (2.59 at T = 4) | 2.16 | 2.37–2.48 |

- **Reading.** Per launch, yes: about 14 µs of fixed cost per launch (8.8 µs of it an empty launch of the same kernel)
  means a launch needs about 36 MiB to reach half of peak and about 320 MiB to reach 90%. Within a launch, bandwidth
  grows linearly with active warps up to about 16 per SM and saturates at 32–64. Rows in flight per thread (R) bought
  almost nothing: each row's address comes from a dependent hash-and-modulo chain, so a warp effectively keeps one step
  (4 rows at T = 8, 8 rows at T = 4) outstanding. Counted that way, Little's law fits with a latency of 0.69–0.77 µs
  unloaded rising to 1.7–1.8 µs near peak; about 4.3 MB in flight (33,792 reads of 128 B, 256 per SM) gives
  2.37–2.59 TB/s, 2.2 MB gives 2.02–2.14, 1.1 MB gives 1.29–1.38. The lane-chained challenge (`../lane_chain/`) builds
  on this: each warp is a lane that keeps one step of B blocks in flight, and it reaches 2.77–2.82 TB/s at 4 GiB with
  8 MiB or more in flight.
- **Caveats:** active warps are computed from grid and occupancy, not measured; the "effective in flight" count is an
  inference from R making no difference; rows drawn with replacement; one job; other jobs on the node.
- Rows and figures: `results/volume_sweep/8965.csv` (515 launches), `8965.json` (summary: medians, fit, sweep 2 with
  the geometry of every configuration), `8965.png` (the measurement's own figure, sweep 2 against nominal bytes in
  flight), `8965_v2.png` (sweep 2 against active warps per SM); `plot_volume_sweep.py 8965` prints every number above
  from `8965.json` and redraws `8965_v2.png` (CPU, a second). Logs: `log_check.txt` (job 8964), `log_measure.txt`
  (job 8965), `log_check_first.txt` (job 8963, an earlier check whose full-speed pass did not run); the cluster
  wrapper's banner is cut from them and paths are placeholders.
- `volume_sweep.py` is the measured `cr_volume.py` (sha256 `8c3c1fd1fa81…`, recorded in `8965.json` as
  `cr_volume_hash`) with the cluster's sanitizer gate removed (the ledger record, and the refusal to run unless
  `core_ro` had a recorded sanitizer pass), output and file names changed (`results/cr_volume/` →
  `results/volume_sweep/`) and the header comment rewritten; the kernel and the sweeps are unchanged. The `core_ro.py`
  it drives differs from the measured revision (`core_ro_hash` in `8965.json`) only by its header comment, the
  `reads_common` import and the same gate removal. `plot_volume_sweep.py` is the measured `plot_cr_volume.py` with its
  path fixed and the printout added.

## Files
| Path | What |
|---|---|
| `reads_common.py` | shared harness: the real weights (or filler of the same shapes) on the GPU, the MLP row table, timing, result rows |
| `core.py`, `core_run.py`; `core_ro.py` | the NH challenge and bulk read (with slow references); their read-only twins |
| `ridge.py`, `ridge_run.py`; `ridge8.py`, `ridge8_run.py`, `ridge8_sweep.py` | the near-ridge kernels (BF16, FP8) and their drivers (anchors, sweeps, telemetry) |
| `fmt_iso.py`, `proxy.py` | format vs kernel; the cheater proxy |
| `volume_sweep.py`, `plot_volume_sweep.py` | sparse 128-B reads: volume per launch and concurrency within a launch (result 5; measured as `cr_volume.py`, `plot_cr_volume.py`); the CPU printout and figure |
| `core_b3.py`, `bench_b3.py`, `b3_u32.py`, `b3_u64.py`, `b3_u128.py`, `b3_bulk.py` | keyed BLAKE3 (reference and kernels); the BLAKE3 round is Pearl Research Labs' CUDA code (ISC licence, `../../THIRD_PARTY.md`) |
| `tests/verify_b3_*.py`, `tools/ridge8_sass_check.py` | independent checks of the BLAKE3 kernels; the SASS hazard scan |
| `results/*.jsonl` | the rows the notebook reads (`ridge.jsonl`: job 3505 only; all ridge jobs and the 50 Hz NVML traces are in the release asset `read_physics`) |
| `results/volume_sweep/` | the rows, figures and logs of result 5 (jobs 8964, 8965; measured as `results/cr_volume/` and `results/cr_volume_*.txt`) |

## Running it
From the repository root, `PYTHONPATH=.`, `POE_MODEL_CACHE` pointing at a Hugging Face cache with `Qwen/Qwen3-32B` (and
`Qwen/Qwen3-8B`, `Qwen/Qwen3-8B-FP8` for the quantiser anchor); one H100 80 GB:
```bash
python memory_challenges/read_physics/core_run.py check_small              # bring-up on small synthetic tensors
python memory_challenges/read_physics/core_run.py measure final
python memory_challenges/read_physics/core_ro.py check && python memory_challenges/read_physics/core_ro.py measure --tag final
python memory_challenges/read_physics/ridge_run.py final 10 {} 5:1024:4,5:512:8
python memory_challenges/read_physics/ridge8_run.py check_small 1
python memory_challenges/read_physics/ridge8_run.py sweep 1 0,16,32,48,64,96,128,192,256,384,512 cublas,windows,tele_ab
python memory_challenges/read_physics/fmt_iso.py run
python memory_challenges/read_physics/proxy.py run 128
python memory_challenges/read_physics/bench_b3.py b3_u64 --bringup && python memory_challenges/read_physics/bench_b3.py b3_u64 --tag final
python memory_challenges/read_physics/ridge_run.py report 3505            # reprint a job's tables (no GPU)
python memory_challenges/read_physics/volume_sweep.py check               # result 5 (filler: no model cache needed)
python memory_challenges/read_physics/volume_sweep.py measure
python memory_challenges/read_physics/plot_volume_sweep.py 8965           # result 5's numbers and figure (no GPU)
```
- Kernels are compiled on first use with `torch.utils.cpp_extension.load_inline` into `build/` next to the sources
  (about 40 s each; `TORCH_CUDA_ARCH_LIST=9.0a`, nvcc and ninja on `PATH`). Run each kernel's check or bring-up first,
  optionally under `compute-sanitizer --tool memcheck` with `HK_SANITIZE=1`: the kernels derive addresses from keyed
  offsets, and every address is checked on the host against the row table first.
- Telemetry: NVML through `common/nvml_sidecar.py` (the sampler of our unpublished timing harness, vendored); DCGM through a private
  `nv-hostengine` if `dcgmi` is installed (optional).
