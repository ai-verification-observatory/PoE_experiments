# The memory challenge, as code

The challenge designs that came out of the red-team exercise (`../redteam/README.md`): the honest prover's kernels on
one H100, the verifier's CPU reference of the digest, and the honest timings that set the deadlines.

- **T2** (0.1–1 ms from key to digest): a key-drawn mix of **v1_sparse** and **mode S**.
- **T3** (1–20 ms): a **chain of R full v1_sparse rounds**; R = 3 is the recommended design, R = 34 the long variant.

| File | What it is |
|---|---|
| `sparse.py` | honest kernels and read-only twins of v1_sparse, mode S, their mix, v1_bulk and the T1 subsets; `check` and `measure` (`rt_v1` in the rows; release v16) |
| `chain.py` | honest kernels of the T3 chain (cooperative launch, or one launch per round), its chained read-only twin and an R-pass ridge8 comparator (`rt_t3` in the rows; release v2) |
| `verifier.py` | the table loaders both import (declared codes or seeded filler), and the first verifier benchmark (v0's NH challenge; `rt_honest` in the rows) |
| `reference.py`, `reference.json` | slow CPU reference of v1_sparse (two independent folds), checked against the official BLAKE3 test vectors, with its property tests and their recorded output |
| `results/` | the rows of the jobs cited below (summaries, verification, configuration); per-iteration samples are in the release asset `tile_challenge` |

The kernels also import the read kernels of `../read_physics/` (`core.py`, `core_ro.py`, `ridge.py`, `ridge8.py`,
`core_b3.py`, `reads_common.py`), which time the read-only comparators.

## The specification

**Table.** 384 code tensors in table order, t = 3ℓ + j (layer ℓ = 0..127; gate j = 0, up 1, down 2), each the row-major
uint8 array of its committed codes (`../declared_table/`): gate and up 25600 × 5120, down 5120 × 25600, 50.33 GB in
all. Scales are not read. Notation: B3(K, m) is the standard keyed BLAKE3 hash, first 32 bytes; integers are little
endian; mix64 is murmur3's fmix64; GOLD and PICK are the constants of `../read_physics/core.py`.

**v1_sparse.**
- **Segments:** each tensor is cut into 5,120-byte segments, local index s = byte offset // 5120 (gate and up: s = row;
  down: s = 5·row + col // 5120), so no segment straddles a row. Global index G = 76800·ℓ + 25600·j + s, 0 .. 9,830,399.
  Segment G holds 40 aligned units of 128 bytes; unit u starts at tensor byte 5120·s + 128·u.
- **Keys:** position table T = B3(K, "RTv1-tab" ‖ i as u32) for i = 0..159, concatenated (5,120 bytes = 1,280 u32);
  A[p] = T[2p], B[p] = T[2p+1] for word position p = 0..639. Segment seed k0 = bytes 0..7 of B3(K, "RTv1-seg") as u64.
  Per segment: h = mix64(k0 ⊕ (G·GOLD mod 2⁶⁴)), unit u_G = (h >> 32) mod 40, h2 = mix64(h ⊕ PICK),
  α_G = lo32(h2), β_G = hi32(h2).
- **Reducer:** word i = 0..15 of the challenged unit (bytes 8i..8i+7) gives x = low u32, y = high u32. With
  p = 16·u_G + i: term = ((x + A[p] + α_G) mod 2³²) · ((y + B[p] + β_G) mod 2³²), the exact 64-bit product.
  Group sums S_k = Σ terms over G with k = G // 614400 (layers 8k .. 8k+7), mod 2⁶⁴, k = 0..15. Integer arithmetic:
  any summation order gives the same S_k.
- **Response:** R = B3(K, S_0 ‖ … ‖ S_15), a 128-byte preimage. 9,830,400 units = 1.258 GB are read, 2.5% of the
  table; every byte is challenged with probability 1/40.

**Mode S** (the second T2 type): 2,560-byte segments (gate and up 2 per row, down 10), G = 153600·ℓ + 51200·j + s over
0 .. 19,660,799, 40 aligned 64-byte sectors per segment. Labels "RTv2g-tab" (i = 0..79, 2,560 bytes, p = 0..319) and
"RTv2g-seg"; 8 words per sector, p = 8·u_G + i; S_k over G // 1,228,800. Same response. It reads the same 1.258 GB.

**T2 mix.** Mode bit M = byte 0 of B3(K, "RTv2g-mode") AND 1: M = 1 selects v1_sparse, M = 0 mode S. Each type has
its own deadline; a cheater must pass both with one stored layout.

**T3 chain** (`chain.py`). Labels "RTv4T3-seg" (k00) and "RTv4T3-tab" (T, i < 160; A, B as v1). Round r < R is a
complete v1_sparse over all 9,830,400 segments with seed k0_r: k0_0 = k00, k0_{r+1} = mix64(k00 ⊕ mix64((r + 1)·GOLD ⊕
Z_r)), where Z_r = Σ_k S^r_k mod 2⁶⁴. Chain hash c_{−1} = 32 zero bytes, c_r = B3(K, c_{r−1} ‖ S^r_0 ‖ … ‖ S^r_15)
(160 bytes, 3 compressions); the response is c_{R−1}. Round r + 1's units are unknown until round r is summed, so a
cheater cannot amortise work across rounds.

**v1_bulk** (the comparison, not a recommended design): the same reducer over every word of every segment
(p = 0..639), 16.38 ms.

**Choices the design left open**, as fixed by `reference.py` (marked AMBIG-n there): the tags are ASCII and i is
appended as 4 little-endian bytes (2); T[q] is little-endian u32 word q of the concatenated outputs (3); k0 is the
first 8 output bytes as a little-endian u64 (4); the response preimage is S_0 first, each as a little-endian u64 (5);
key words are the 32 key bytes as 8 little-endian u32 (6). Small test shapes keep the 5,120-byte segments, 40 units,
640 word positions and 25,600-byte down rows; only the segments per tensor shrink (1).

**Deadline rule.** The verifier times at least 200 honest responses per type on its own H100 SXM with the table
resident, fresh keys, after warm-up, from key delivery to digest; D = (1 + μ) × the median, with μ = 25% and 50% the
main scenarios. A wrong digest rejects at once; 3 late digests in any 20 consecutive challenges reject.

## Honest timings (one H100 SXM 80 GB, 700 W cap; medians of the rows in `results/`)

| Design | Device time | Read-only twin | Key to digest on the host | Jobs (table) |
|---|---|---|---|---|
| v1_sparse | 462.4–462.9 µs | 447.7–448.1 µs (+3.3%) | **474.4–476.4 µs** (474.8 µs on `block256`) | 4805, 4848–4925 (all six transform types) |
| mode S | 640.6–641.7 µs | 625.7–626.3 µs (+2.4%) | 651.6 µs (earlier job, not in these rows) | 4848–4925 |
| v1_bulk | 16.364–16.369 ms | 16.290–16.296 ms (+0.45%) | | 4877–4902 (stage d) |
| T3, R = 3 | 1,349.5 / 1,350.2 µs (cooperative) | 1,329.7 / 1,329.6 µs (+1.5%) | 1,358.9 / 1,359.5 µs | 5020 (kron), 5022 (hadamard) |
| T3, R = 34 | 15.157 ms (cooperative) | 14.998–15.003 ms (+1.0%) | | 4911, 5015, 5016 |

- Honest times agree within 0.4% across the six transform types (block32/128/256, hadamard, kron, resid), so the
  deadline does not depend on the table's contents.
- `sparse.py`'s stages: `g` = device timings in the one-allocation ("arena") layout (v1_sparse, mode S, the mix,
  chains, T1 windows, twins and the ridge comparators), `d` = bulk, `p` = key to digest through the pinned host path
  (`launch_sync`); `a`–`c`, `e`, `f` are the per-tensor stages of earlier releases.
- `verifier.py`'s rows (jobs 4661 filler, 4673 declared codes): v0's all-row NH challenge at U = 64 / 128 and the
  bulk read (16.30 ms), the basis of the first deadline rule.

## Running it

From the repository root, with `PYTHONPATH=.`, on one H100 80 GB (the table takes 50.33 GB of HBM):
```bash
python memory_challenges/tile_challenge/reference.py              # CPU only, about 40 s: rewrites reference.json
python memory_challenges/tile_challenge/sparse.py check           # every kernel on small tables against the CPU reference
python memory_challenges/tile_challenge/sparse.py measure --stage g --codes <POE_DECLARED_DIR>/block256_v1 --tag T
python memory_challenges/tile_challenge/sparse.py measure --stage p --codes <POE_DECLARED_DIR>/block256_v1 --tag T
python memory_challenges/tile_challenge/sparse.py measure --stage g --filler --tag T      # without a declared table
python memory_challenges/tile_challenge/chain.py check
python memory_challenges/tile_challenge/chain.py measure --codes <POE_DECLARED_DIR>/kron_v1 --rounds 3 --tag T
```
- `--codes` is a declared table written by `../declared_table/` (see there; about 47 GB per table); `--filler` uses
  seeded random bytes of the same shapes. The timings do not depend on the contents.
- New kernels: run `check` first, optionally under `compute-sanitizer --tool memcheck` with `HK_SANITIZE=1` (it
  shrinks the largest cases). The kernels compute addresses from key-derived data; `check` compares every output with
  the CPU reference on small tables before anything is timed.
- Build: `torch.utils.cpp_extension.load_inline` compiles the CUDA source on first use into `build/` next to the file
  (`TORCH_CUDA_ARCH_LIST=9.0a`, nvcc and ninja on `PATH`).

## How the public files differ from the code that produced the rows
The rows record the sha256 of every source a run imported (`module_hash`, `pins`). They are the hashes of the
measured releases: `sparse.py` = `rt_v1.py` release v16, sha256 `b5456888d51ffc8294b4862b1e2eaf6b2344474c7a3cd15b4e66d705003d7d7f`;
`chain.py` = `rt_t3.py` release v2, `c3a74285cc6dfa7e8c479baaa6122246999931ad762225905824c6d2705768eb`. The files
here differ from those releases only by:
- the cluster's sanitizer gate removed (a ledger of compute-sanitizer passes that `measure` required);
- fixed sha256 pins of the imported sources turned into recorded hashes (the read kernels changed below);
- `ridge8.py`'s variant v3 removed (it faulted a GPU on 2026-11-02 and backs no number; the comparators use v1);
- `challenge_reads/common.py` renamed `reads_common.py`; file names (`rt_v1.py` → `sparse.py`, `rt_t3.py` →
  `chain.py`, `rt_honest.py` → `verifier.py`, `checks/v1_reference.py` → `reference.py`); build folders; the path of
  the BLAKE3 test vectors (`common/blake3_test_vectors.json`); comments.
No kernel source, reducer or key schedule changed. `reference.py` reproduces the recorded `reference.json` bit for bit
(only its run time differs).

Labels in the rows: `rt_v1`, `rt_t3`, `rt_honest` are the old module names; tags name the declared table
(`block256` is the v0 table, `*_v1` the v1 tables, `_r3` the 3-round runs); `blue` in strings means the defender.
