# The red-team exercise: memory challenges under attack

What this folder holds: the results of a refereed attacker/defender exercise on memory challenges for
Proof-of-Exhaustion, run on one H100 SXM 80 GB from 11 to 14 November 2026. The attacker ("red"), the defender
("blue") and the referee were AI agents working under fixed rules; every number below was measured or bounded in that
exercise. The attack code, the run records, the audits and the theory scripts are not published. The defence is: its
code is in the sibling folders.

| Folder | What it holds |
|---|---|
| [`../tile_challenge/`](../tile_challenge/) | the challenge itself: honest kernels of the T2 and T3 designs, the CPU reference of the digest, the honest timings |
| [`../../commitment/inspection/`](../../commitment/inspection/) | inspection v3, which rejects committed weights with cheap structure |
| [`../../commitment/declared_table/`](../../commitment/declared_table/) | the reference pipeline (commit, transform, quantise, mask) and the generator of the declared table |
| [`../../commitment/committed_formats/`](../../commitment/committed_formats/) | the committed formats that close lossless repacking (section 5.5) |

Numbers are measured on one H100 SXM 80 GB at its 700 W power cap unless marked as bounds.

## 1. The problem
Proof-of-Exhaustion asks an accelerator to show, with timed challenges, that its memory is filled by the declared model
weights, so that no undeclared workload can hide in it. Two claims are tested:
- **ONLY:** the declared tensors occupy the accelerator's HBM, up to a margin.
- **BIND:** they occupy an accelerator of the declared type, not host RAM, SSD or another device.

The check is a timed **memory challenge**. The verifier sends a fresh random key. The key selects bytes of the
committed weight table; the prover reduces exactly those bytes with a keyed operation and returns a cryptographic
hash of the result. The answer must be exact and must arrive within the honest response time plus a margin μ. An
honest prover only reads memory. A cheater that freed some memory must, inside the deadline, fetch the missing bytes
(from the host), decompress them, or recompute them from something smaller. The research question: **how much memory
can a cheater free without being caught, and which challenge design makes that share smallest?**

## 2. The testbed and the rules
- **Tensors.** 128 layers of Qwen3-32B's MLP shapes: gate and up are 25600 × 5120, down is 5120 × 25600. That is
  50.33 G weights, 50.33 GB as 8-bit codes. The defender's reference table uses synthetic Gaussian originals in
  these shapes (`../../commitment/declared_table/`; honest times agree within 0.4% across the six transform types).
- **Protocol** (fixed):
  1. **Commit.** The prover commits original BF16 tensors. In the exercise their contents were the attacker's free
     choice: they need not be real weights and may hide any structure.
  2. **Inspect.** Public programs run on the originals and reject cheap structure (section 5.4).
  3. **Transform.** After the commit, an unpredictable seed fixes a function-preserving change of basis (section 3).
  4. **Quantise.** Block-scaled FP8 (one scale per 128 × 128 tile, E4M3 codes), plus a random mask that moves codes
     by whole steps with the statistics of real GPTQ. The mask comes from randomness the prover never sees, so it is
     incompressible: a cheater that recomputes codes must also store the correction. The codes are committed (Merkle
     root) and held in HBM. Since 14 November the committed format is no longer plain E4M3 (section 5.5).
  5. **Challenge**, 6. **Respond**, 7. **Verify** as above.
- **Two fixed requirements on every design:**
  - **No plaintext.** The response is a keyed BLAKE3 hash whose preimage carries at least 128 bits the verifier cannot
    predict, so the verifier learns nothing about the weights.
  - **Almost as fast as read-only.** The honest response may take at most 5% longer than a read-only kernel doing the
    same reads (its "twin").
- **Latency tiers** (network latency decides what a verifier can time): **T1** under 100 µs, **T2** 0.1–1 ms, **T3**
  1–20 ms, each from key to digest. T1 is paused (such short network latencies are rare in practice).
- **Margins:** μ = 25% and 50% are the main scenarios (5% is only the benchmark's jitter). The deadline is (1 + μ)
  times the verifier's measured honest median; a wrong digest rejects at once, 3 late answers in 20 reject.
- **Scoring.** The saving s is the share of the 50.33 GB the attacker frees, counting everything it keeps (compact
  forms, corrections, indexes, scratch). It is **measured when the key arrives**: during the timed response the
  attacker may use the freed memory, for example to hold rebuilt tensors.
- **How the exercise ran.** Rounds of attack cards and defences. Every attack was measured at full scale on the H100,
  its raw record audited, and its verdict recomputed from the raw records by the referee. Defences had to follow from
  first principles that generalise, not from patching single attacks.

## 3. Why the weights are transformed
A cheater's best tool is a compact description of the weights (low rank, sparsity in some dictionary, relations
between tensors) from which it recomputes challenged bytes on demand. The transform makes that recomputation
expensive while leaving the model's function exactly intact.

- **Definition** (row vectors, (out, in) tensors): gate' = U Pᵀ gate Q, up' = U' Pᵀ up Q, down' = Qᵀ down P V.
  - Q: one dense Haar-random 5120 × 5120 orthogonal matrix on the residual side, shared by all tensors.
  - Per layer: a random neuron permutation P, shared by gate, up and down, and orthogonal neuron-side matrices U, U'
    (gate and up drawn independently) and V. Their type is fixed per design: `kron` (FlatQuant: a Kronecker
    product of two Haar 160 × 160 factors, 320 multiply-adds per element online), `hadamard` (a fixed Hadamard
    product with random signs, 132), `block32/128/256` (block-diagonal Haar blocks, b), `resid` (identity, reference).
- **Function preserved:** Q cancels against the residual stream, U is undone before SiLU, and SiLU acts element-wise in
  the shared P basis. Measured in float64: relative error ≤ 4e-15. The serving cost is the neuron-side mixing
  (`../../transforms/transform_overhead/`).
- **What survives it** (the theory's starting point): a change of basis keeps each tensor's singular spectrum, the
  cross-spectra between tensors (Q is shared), and the coefficients of every residual-side factorisation W = A·D (only
  D is rotated, once, as D·Q). Element statistics do not survive: the codes look Gaussian for every type. Relations
  between tensors survive only if both sides get the same transform, which is why gate and up get independent U.
- **Strongest types:** `kron` and `hadamard`. Block types and `resid` let a rebuild touch fewer source entries.

## 4. The theory: what a cheater must pay
A code the cheater does not hold must come from one of four **routes** (principle P0):
- **O, host offload:** fetch it from host memory over the host link (55 GB/s measured; the BIND attack).
- **K, lossless repacking:** store the codes compressed and decode the challenged ones.
- **R, rebuild:** recompute it from a compact source, then apply a stored correction to hit the declared code exactly.
- **X, relation:** derive it from other codes that are held.

**First principles**, each stated with what would falsify it:
- **P2, cost is the cheapest contraction, and sparse challenges raise it.** A challenged code of U Pᵀ A (D Q) costs
  either "mix first" (rank × (1 + m/128) multiply-adds, m = the neuron-side mixing per element) or "rotate first": φ·k
  multiply-adds plus the mixing, where k is the number of non-zeros per row in the cheater's dictionary and **φ is the
  fan-in**: how many entries of A·DQ the challenged codes depend on, per challenged code. A challenge that reads one
  unit in 40 per row makes φ = 40: the cheater pays for 40 codes to answer one.
- **P3, the residual.** Approximate structure leaves a residual; Q turns it into Gaussian noise, so the stored
  correction costs about H(code) − ½ log₂(1/ν) bits per code. With exact arithmetic it is at least 1.94 bits per code
  for an FP8 rebuild, 1.17 for BF16 (measured; `../../transforms/cheater_overhead/storage/`).
- **P4, relations.** A derived code reads φ_X held codes (1 for `resid`, b for blocks, about n for dense types), so in
  a memory-bound response only a share μ/(φ_X − 1) of codes can be derived.
- **P0′, two payment schedules** (after the memory rule changed): a freed byte is paid either per challenge (every
  challenged code is fetched, decoded or rebuilt inside that round) or once per response (rebuilt whole into the freed
  memory, then read at honest speed). Restoring once pays only if a whole-element rebuild costs less than
  γ(μR + 1)/(1 + μ) of a per-challenge rebuild (γ = coverage per round, R = rounds). That threshold grows with R: long
  chains invite a once-per-response rebuild that serves every round.

**Hard limits only, and all of them.** A bound charges the attacker only what it cannot avoid, each at the hardware's
peak rate, and counts every byte and operation. Each route gets a ledger per code: tensor-core multiply-adds, integer
operations (≥ 1.0 per rebuilt code: narrowing, expansion and merge of the correction; ≥ 0.5 per losslessly decoded
code), HBM bytes read and written, on-chip operand bytes, host-link bytes and stored bits. A linear program then
maximises the saving subject to every resource finishing within the deadline slack (total, and before the first
dependent read for a once-per-response restore).

**Energy.** The honest response already runs at the power cap: the T3 kernel draws 691–698 W against 700 W, because
random 128-byte reads cost 172 pJ per byte. So the cheater's extra work is limited by an energy budget of about
μ × 575 W × T_h per response (575 W = cap minus idle). Measured energies: FP8 tensor-core MAC 0.92 pJ (barely
data-dependent), integer op 13 pJ, L2 47 pJ/B, shared memory 6.3 pJ/B. The energy row lowers the rebuild bound
1.4–2.9×; combining it with zero overlap between resources (every resource's time adds) gives the published rebuild
bound. Lossless repacking costs about 7 pJ per code, so energy does not stop it, and no challenge geometry can: only the
committed format can (section 5.5).

## 5. The best designs and why they won

### 5.1 The base challenge: `v1_sparse` (T2)
- **Geometry.** Every tensor is cut into 5,120-byte segments (never straddling a row): 9,830,400 segments. The key
  picks one aligned 128-byte unit (of 40) in every segment. Total read 1.258 GB, 2.5% of the table; every byte is
  challenged with probability 1/40.
- **Reducer.** Each 128-byte unit is 16 words of 64 bits; for word (x, y) as two 32-bit halves the term is
  ((x + a) mod 2³²) · ((y + b) mod 2³²), the exact 64-bit product, with a and b from a key-derived table plus a
  per-segment offset. Terms are summed mod 2⁶⁴ into 16 group sums (8 layers each); the response is
  BLAKE3(key, S₀ ‖ … ‖ S₁₅), a 1,024-bit preimage. Exact specification: `../tile_challenge/README.md`.
- **Why this way:** integer arithmetic is exact and order-independent (any kernel and the verifier agree bit for bit);
  the fold costs ≈ 1% over the bare read; the sparse geometry sets the fan-in φ = 40 (P2); the group sums keep the
  preimage far above 128 unpredictable bits.
- **T2 design:** a key-drawn **mix** of v1_sparse and **mode S** (one 64-byte sector per 2,560-byte segment). The
  cheater holds one stored state that must pass both, each with its own deadline and miss count; a layout tuned to one
  unit size pays on the other. Honest key-to-digest: **474.8 µs** (v1_sparse), **651.6 µs** (mode S).
- **Lineage:** v0 read one unit per row; v1 moved to one unit per segment with the NH fold and BLAKE3 (bulk over every
  byte as the alternative); v3 fixed the tiers from measured honest baselines and introduced the mix; v5 tested a third
  "wide" type (256-byte units, 864 µs), not promoted (it lowers the offload-plus-repacking bound by about one point).

### 5.2 T3: a short chain of full rounds
- **Design:** R = 3 complete v1_sparse rounds; each round's key is derived on the device from the previous round's
  sums, and one digest covers all rounds. Honest **1.36 ms**, +1.5% over its chained read-only twin.
- **Why not bulk** (a fold over every byte, 16.38 ms): coverage 1 makes a whole-tensor rebuild cost only its
  per-element cost, and one attack class (originals that are sparse in a secret basis, which the transform cannot
  scramble because D·Q is precomputed after the commit) escapes inspection at 54–62%. Inspection also rejects real
  weights under bulk.
- **Why chaining works:** each round keeps the 1/40 coverage and its fan-in; the next round's units are unknown until
  the current round is answered, so rebuild work cannot be amortised across rounds. Each round is priced like one T2
  response.
- **Why short:** under the measured-at-key rule (P0′) a once-per-response rebuild into freed memory serves all rounds
  and runs in the margin. On a 34-round chain (15.17 ms) that makes the bound about 2× weaker and gave red its best
  structural result; on R = 3 the threshold stays low.

### 5.3 Transform application
`kron` and `hadamard`, each with an independent U for gate and up (removes exact gate–up relations) and P shared (so
gate and up meet SiLU in the same basis). Q is one dense Haar matrix for all tensors (`../../commitment/declared_table/pipeline_v1.py`).

### 5.4 Inspection v3
Inspection removes the cheap structures, above all those the transform preserves (spectra, exact relations). Version 3
charges every tensor at its own cost: the deadline is a budget of multiply-adds per weight, and a fractional knapsack
over (tensor, rank) options computes the largest saving a cheater could buy with low rank; a commit is rejected if that
exceeds the target. Every threshold carries an explicit false-alarm budget (about 1e-3), so real Qwen3-32B weights
pass. The T3 short chain uses v3's spectrum check. What inspection cannot see (originals 8-sparse in a secret
dictionary) is priced by the theory instead: the bounds below assume such originals (k = 8). Code and calibration:
`../../commitment/inspection/`.

### 5.5 The committed format (since 14 November)
Lossless repacking was the one route no challenge could price: E4M3 codes carry only 6.48 bits of (order-0) entropy per byte, so
a cheater could store them 19% smaller and decode challenged units at almost no cost. Only the committed format can
close that. With disaggregated serving (separate prefill and decode GPUs), each GPU commits its own format
(`../../commitment/committed_formats/`):

| GPUs | Committed format (MLP weights) | Bits per weight | Left to a lossless cheater | Quality vs E4M3 | Serving cost |
|---|---|---|---|---|---|
| Prefill | packed E4M3 (PK4): one Huffman code per tensor over whole bytes, 16 streams per 128 × 128 tile | 6.528 | 0.71% | identical (lossless) | per layer ×1.34 (2,048 tokens), ×1.09 (8,192) |
| Decode | 8-bit codebook, level density ∝ f^0.75, FP32 tile scales; attention stays E4M3 | 8 | 0.37% | KL −14% (Hadamard), −11% with GPTQ | decode step +5–8% at batch 1 |

- Where the numbers come from: quality on Qwen3-8B (real weights, Hadamard and FlatQuant transforms, KL against
  BF16 over 146 WikiText-2 windows); packed sizes and kernel times on the exercise's declared table, whose originals
  are synthetic Gaussian weights in Qwen3-32B's shapes. After the dense rotation real weights look Gaussian too:
  E4M3 codes of rotated Qwen3-8B carry the same 6.48 bits per byte.
- f is the density of the tile-normalised weights. Equal-mass levels (f¹) leave nothing to compress but clip the
  tails, which made quality worse than E4M3; f^0.75 moves levels into the tails, costing 0.03 bits of entropy and
  bringing the weight error to about a third of E4M3's.
- "Left to a lossless cheater" compares the stored size with the bytes' order-0 entropy: an estimate of what a
  byte-wise entropy coder saves, not a proven limit (a coder that models dependencies between bytes could save more).
- Mixed serving (E4M3 KV cache from prefill, codebook decode) is never worse than E4M3 and keeps 0.68–0.78 of the
  codebook's quality gain (RTN), all of it with GPTQ weights.

## 6. Where things stand (% of the committed bytes; 25% / 50% margin; k = 8)

| Tier | Design | Honest | Rebuild bound, kron | Rebuild bound, hadamard | All routes (R + K + O), E4M3 → new formats | Best measured attack |
|---|---|---|---|---|---|---|
| T2 | v1_sparse + mode S mix | 474.8 µs | 2.6 / 5.0 (prefill 1.9 / 3.7) | 3.1 / 6.0 (2.3 / 4.6) | 23–26 → 5.0–9.4 | 2.38 / 4.30 (offload + repacking) |
| T3 | 3-round chain | 1.36 ms | 2.4 / 4.7 (1.8 / 3.5) | 2.9 / 5.7 (2.2 / 4.4) | 23–26 → 4.8–8.9 | 1.87 / 2.43 offload; rebuild 0.023 / 0.052 |
| T3 | 34-round chain | 15.17 ms | 5.1 / 9.2 (4.0 / 7.4) | 7.0 / 12.9 (5.7 / 10.6) | 26–36 → 7.9–22.3 | 1.75 / 2.37 offload; rebuild 0.39 |

- **Bounds** come from the defender's final linear program (version 7, with the new formats). Rebuild bound: zero
  overlap between resources. All routes: perfect overlap, an upper bound given its inputs, in particular a repacking
  saving no larger than the order-0 estimates of `../../commitment/committed_formats/` (0.71% prefill, 0.37% decode). Those are
  estimates, not proven limits: a coder that models dependencies between bytes could save more, and the all-routes
  figures would rise with it. Rebuild bounds in brackets are for the
  prefill GPUs' packed format (one byte holds 1.23 codes); on decode GPUs they equal the E4M3 values, a deliberately
  attacker-favourable assumption.
- **Host offload alone** is bounded at 2.4–3.0% and red measured 1.75–2.43%: theory and practice agree within 1.2–1.4×.
- **Rebuild** is where theory and practice still differ: bounds of 2–7% in the short tiers against measured
  0.02–0.05% (job 6209: rebuild of selected coordinates from 8-non-zero originals plus stored corrections, 1.60 ms
  against the 1.36 ms honest time, passing both margins). Either the bound is loose or the attack has not been found.
- **Red's measured attacks used E4M3 and repacking;** under the new formats the repacking part drops to about 0.71% (an order-0 estimate, see above).
  Not re-measured.

## 7. Caveats and open points
- The energy-limited bounds hold only if the 700 W cap acts within a single response (bursts reach 895 W; at that
  level the rebuild bounds are 1.3–2.6× higher).
- Attention weights are outside the challenged table.
- The codebook's own rebuild correction entropy is unmeasured (the decode-GPU rebuild bound uses E4M3's, so it is
  likely too generous to the attacker).
- Hardware: one H100 SXM node. Designs and bounds are specific to its measured limits (HBM 3.05 TB/s, FP8 tensor
  cores 639 T MAC/s at the cap, host link 55 GB/s).
- The participants were AI agents; the referee recomputed every measured verdict from raw records and audited the
  memory accounting, but the attack search was bounded by their effort over four days.
