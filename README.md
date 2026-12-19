# Proof-of-Exhaustion: transforms, commitment, memory challenges and memory accounting

Proof-of-Exhaustion (PoE) asks an accelerator to show, with timed memory challenges, that its memory is filled by the
declared model weights, so that no undeclared workload can hide in it. This repository holds the research behind it,
in five parts. [`transforms/`](transforms/): function-preserving transforms of the weights, what they cost an honest
prover in quality and speed, what a cheater who rebuilds the transformed weights must store and compute, and whether
a prover that skips them is detectable in its outputs.
[`commitment/`](commitment/): the commitment to the declared weights and its checks: the declared table, the
committed formats and the inspection of committed weights. [`challenges/`](challenges/): timed memory challenges that
read the committed weights, how fast an honest GPU answers them, and how they work during serving.
[`accounting_protocol/`](accounting_protocol/): an accounting protocol for all of a serving GPU's memory (weights, KV
cache, activations and the rest); its [Qwen3-32B demo](accounting_protocol/coverage_lab/DEMO.md) runs live vLLM
inference and checks each observed challenge and commitment by replay on a fresh worker.
[`incompressible_encodings/`](incompressible_encodings/): whether a prover can keep weights or KV compressed and
rebuild them in time to answer.

Most studies ran on one H100 SXM 80 GB at its 700 W power cap. The accounting protocol, the incompressible encodings
(apart from their 7 December record), the lane chain's update of 13 December 2026, the network timing and some of the
fold-audit jobs ran on H100 NVL servers. Each study's README names the GPU of its runs; where one says only "one
H100", it is the H100 SXM, as the rows record it (`NVIDIA H100 80GB HBM3`, `sxm-node`) wherever they record the GPU.
Each study folder has a README (question, answer, tables, how to rerun) and, where there is one, an analysis notebook
that reads the saved rows and reruns on a CPU.

This repository is part of the [AI Verification Observatory](https://github.com/OpenLabAIVerification) (track:
memory exhaustion). Its [`poc-memory-exhaustion`](https://github.com/OpenLabAIVerification/poc-memory-exhaustion)
asks the same question with a filler state; here the challenged state is the served model's own weights.

## Claim, setting and adversary
| | |
|---|---|
| **Claim** | Timed, not cryptographic: during a challenge, the declared model weights are resident in the accelerator's HBM in their committed format. A prover that stored them in less space must fetch, decompress or rebuild the challenged bytes, and every such route measured or bounded here takes longer than the honest response plus the margin. |
| **Setting** | One H100 SXM 80 GB (700 W cap) and Qwen3 models (8B and 32B; the challenges on Qwen3-32B's MLP shapes, 128 layers). The weights are committed after function-preserving transforms chosen by the verifier (a residual Haar rotation and a neuron-side transform) and quantisation. The verifier holds the declared table, sends a fresh key, and recomputes the response. The accounting protocol and the incompressible-encodings study ran on H100 NVL boards (400 W cap). |
| **Adversary** | The operator, who wants HBM for an undeclared workload. It knows the protocol and the transforms, and may repack or compress the committed weights, offload them to host memory, store a compact form plus corrections and rebuild the declared weights online, or skip the rotated weights and rotate the activations instead. |
| **Mechanism** | The transforms, folded in before quantisation, make a rebuild from a compact form cost extra operations per weight and leave a correction diff to store ([`transforms/cheater_overhead/`](transforms/cheater_overhead/)); the committed formats leave 0.71% (prefill) and 0.37% (decode) to repack by an order-0 estimate; the challenge reads verifier-selected bytes of the declared table and returns a keyed hash within the honest time plus a margin ([`commitment/committed_formats/`](commitment/committed_formats/), [`challenges/`](challenges/)). |
| **Success criterion** | The honest prover answers close to the read-only time (lane chain: 1.03–1.05× the read-only chain for 2.6–5.2 GB), loses little quality and decode speed to the transforms, and pauses serving quickly; every cheater route is slower than the deadline, measured or by a hard-limit model that counts every byte moved and every operation at peak rates. |
| **Out of scope** | Correctness of the computation (proofs of inference) and attestation of hardware, firmware and drivers. All measurements are on H100 and Qwen3 models. |

## Open questions
Found in a review of this release (2026-12-06). Issues 1 and 2 have since been measured (2026-12-07; results in the
studies, summarised here); 3–7 are stated where they apply and not resolved by new measurements.
1. **Fold audits: detection by energy.** In the toy, folded weights differ from the null in the spread of their
   energies (8 times, whatever the mixer; 13 matrices detect it without any search). A cheater who rescales its rows to
   the null's energy distribution removes that for free; against it the searches find the same as before or more, and
   the escapes at d = 2048 hold (result 5). Open: energy and other statistics that no mixer changes, in trained models.
   [`commitment/inspection/fold_audits/`](commitment/inspection/fold_audits/)
2. **Version 1 (independent U for gate and up) with the kernels' 1 × 128 FP8 activations.** Quality (Qwen3-8B, FP8
   W8A8, RTN and GPTQ): +11% to +18% KL over residual-only, against +8% to +14% for version 0 with per-token
   activations; the transformed models' KL is unchanged, residual-only gains 3% from the finer scales. Latency
   (Qwen3-32B decode step): version 1 adds at most 0.25 percentage points; the version 0 Hadamard numbers were for
   kernels without the random signs, which cost 0.04 to 0.13 points. Open: version 0 at 1 × 128 (which would separate
   the two changes), version 1 in MXFP4 W4A8, and the committed-formats study, which still uses version 0 with
   per-token activations; quality is measured on 8B, latency on 32B.
   [`transforms/quality_neuron_side/`](transforms/quality_neuron_side/), [`transforms/transform_overhead/`](transforms/transform_overhead/),
   [`commitment/declared_table/`](commitment/declared_table/), [`commitment/committed_formats/`](commitment/committed_formats/)
3. **The lane-chained challenge is specified and measured for finite-E4M3 tables only.** Bytes 0x7F and 0xFF are NaN
   in E4M3; the decode codebook and packed streams use them. [`challenges/lane_chain/`](challenges/lane_chain/)
4. **The repacking saving left to a cheater (0.71% prefill, 0.37% decode) is an order-0 entropy estimate, not a bound**,
   so the red team's all-routes figures are conditional on it. [`commitment/committed_formats/`](commitment/committed_formats/),
   [`challenges/redteam/`](challenges/redteam/)
5. **The inference red team's hard-limit model at M = 64 compares with a predicted honest time** (618 µs); the measured
   honest kernel took 1,330 µs, which leaves the model room for a faster cheater. [`transforms/cheater_overhead/speed/`](transforms/cheater_overhead/speed/)
6. **The fused-prefill transform overhead (2c/d) is a work estimate**, not a measured or minimum overhead.
   [`transforms/transform_overhead/`](transforms/transform_overhead/)
7. **Inspection v3's false-alarm check is in-sample** (scored on the sets its thresholds were fitted on, counted per
   statistic); its 10⁻³ per commit is a model-based target. [`commitment/inspection/`](commitment/inspection/)
8. **Incompressible encodings in decode.** At the H100 NVL's 400 W cap no costed encoding meets 1.2× in decode, even
   in the best case; prefill meets it from about 512–2,048 tokens per pass. How much memory a cheater may free
   undetected is not decided. [`incompressible_encodings/`](incompressible_encodings/)
9. **How far do the serving results transfer?** The [live runs](accounting_protocol/coverage_lab/DEMO.md)
   used one H100 NVL and a local witness. Prefill and decode ran separately with prepared KV. The independent
   worker reproduced the live outputs in plaintext. Decode sequences differed from stock vLLM. The
   [controls](accounting_protocol/coverage_lab/DEMO.md#decode-controls) investigate attention grouping.
   Open questions include output quality, rare response delays, deadlines across boards, how much KV can
   leave undetected, challenging a whole NVLink domain and implementing a zero-knowledge proof.

## Decisions
| Date | Decision |
|---|---|
| 2026-11-16 | Publish the research as code and results: the challenges and inspection v3 as code, the red-team exercise as results; no seed is secret. |
| 2026-12-06 | Group the studies by role (honest cost, cheating, memory challenges); keep both challenge families (the tile designs from the red-blue exercise, the lane chain optimised for cache hardness) and the blind fold audits. |
| 2026-12-06 | Vendor the prompt corpus in `common/corpus/` (public domain; Project Gutenberg references removed). |
| 2026-12-06 | Measure review issues 1 and 2; issue 2 with the kernels' 1 × 128 activation scales on both sides, three draws, version 0 rows kept next to version 1. |
| 2026-12-06 | Keep review issue 3 (lane chain on finite-E4M3 tables only) as a stated limitation: an edge case for a proof of concept. |
| 2026-12-07 | Call the neuron-side Kronecker-product transform FlatQuant in the documentation; file and row names keep `kron`. |
| 2026-12-07 | Follow the AI Verification Observatory's conventions: `AGENTS.md`; code Apache-2.0, text and data CC BY 4.0. Host names, the node IP and GPU UUIDs replaced by labels in every file and release asset; a new history. |
| 2026-12-07 | Move into the AI Verification Observatory: `ai-verification-observatory/PoE_experiments` is the working repository from now on. |
| 2026-12-14 | Add the serving accounting protocol as an emulation: the verifier sees only commitments, every commit's update is checked at each challenge (the prover's history stays bounded), the activation workspace is challenged as it is and attributed offline, and the batching staging buffer is declared rather than challenged. |
| 2026-12-15 | Incompressible encodings: the verifier holds no weights and sees no plaintext; a cheater may rebuild after the challenge arrives; success is realistic serving below 1.2× the plain time (below 1.5× partial), and only a serving measurement counts. |
| 2026-12-15 | Incompressible encodings as a top-level study (`incompressible_encodings/`), with the 7 Dec record included. |
| 2026-12-15 | Accounting protocol: one commit per engine step (no grouped decode commits); the prover holds its public record (layout, engine settings, where the verifier's filler lies, the account profile) and commits to it at setup. |
| 2026-12-15 | Accounting protocol, revised: no draw after the reply; verification by replaying the committed inference behind the memory at a challenge and rerunning the whole challenge; an age limit per KV slot and on the workspace (prefill unit 0 steps, decode unit 256), stale content reset to the verifier's filler; scheduler events in the chain value; records kept; no reply deadline, response times reported. KV moved off the GPU and deadlines across boards are parked. |
| 2026-12-16 | Accounting protocol: the second source, `dynamic_hbm/` of the Codex branch that observed vLLM, archived unchanged inside the study (`accounting_protocol/second_source/`) instead of kept as a branch. |

## Layout
The studies are grouped by the part of the protocol they study: the transforms of the weights, the commitment to the
transformed and quantised weights and its checks, and the timed memory challenges on them. The accounting protocol
accounts for all of a serving GPU's memory, with the memory challenge as one part; the incompressible encodings ask
whether stored weights and KV can be encoded so that a cheater can't keep them compressed.

**Transforms** ([`transforms/`](transforms/))
| Folder | Question |
|---|---|
| [`transforms/quality_residual_rotation/`](transforms/quality_residual_rotation/) | What does a dense Haar rotation of the residual stream cost in quality, when folded into the BF16 master and quantised once (FP8, INT4, FP4A8), or into a published quantised checkpoint? |
| [`transforms/quality_neuron_side/`](transforms/quality_neuron_side/) | What does an extra transform on the MLP's hidden side cost (KL and benchmarks)? |
| [`transforms/transform_overhead/`](transforms/transform_overhead/) | What do hidden-side transforms cost the honest prover per MLP and per decode step (kernels)? |
| [`transforms/cheater_overhead/storage/`](transforms/cheater_overhead/storage/) | How many bits per weight of corrections must a cheater store who rebuilds the declared weights online? |
| [`transforms/cheater_overhead/speed/`](transforms/cheater_overhead/speed/) | Can such a cheater, rebuilding the declared weights and corrections inside every decode step, keep up with honest FP8 decode? (inference red team) |
| [`transforms/detectability/`](transforms/detectability/) | Can a verifier tell the honest prover from a bypass that rotates the vectors instead of the weights? |

**Commitment** ([`commitment/`](commitment/))
| Folder | Question |
|---|---|
| [`commitment/declared_table/`](commitment/declared_table/) | The reference pipeline (commit, transform, quantise, mask) and the generator of the declared table |
| [`commitment/committed_formats/`](commitment/committed_formats/) | Committed formats that leave a cheater nothing to repack: packed E4M3 for prefill, an 8-bit codebook for decode |
| [`commitment/inspection/`](commitment/inspection/) | Inspection v3: rejecting committed weights with cheap structure; blind audits of folded compact forms (toy) |

**Memory challenges** ([`challenges/`](challenges/); reading order in [`challenges/README.md`](challenges/README.md))
| Folder | Question |
|---|---|
| [`challenges/read_physics/`](challenges/read_physics/) | How fast does an honest H100 read and hash a sparse challenge; how does the read rate depend on volume and concurrency; can it compute a response on the tensor cores at the same time? |
| [`challenges/redteam/`](challenges/redteam/) | The red-team exercise (attacker vs defender, 11–14 November 2026): rules, theory, best designs, bounds and best measured attacks |
| [`challenges/tile_challenge/`](challenges/tile_challenge/) | The exercise's designs as code: honest kernels of T2 and T3, the CPU reference of the digest, honest timings |
| [`challenges/lane_chain/`](challenges/lane_chain/) | A lane-chained challenge without a global barrier, optimised for cache hardness: how close to the read-only time, and the final design |
| [`challenges/comparison/`](challenges/comparison/) | How do two external memory-challenge designs compare with ours, like for like on the same H100? |
| [`challenges/serving/`](challenges/serving/) | The challenge during busy vLLM serving: how fast can inference pause, what are the response times by serving phase, and what does an interruptible DeepGEMM change? |
| [`challenges/network_rtt/`](challenges/network_rtt/) | CPU-to-GPU round trips with concurrent UDP listeners: can an extra CPU reader prevent millisecond delays when a listener loses its CPU? (a CPU-only witness; a responder on a GPU that serves inference) |

**All of memory**
| Folder | Question |
|---|---|
| [`accounting_protocol/`](accounting_protocol/) | How much does memory accounting cost during live prefill and decode, how long does the witness wait, and can another worker reproduce each reply and step commitment? [Live results](accounting_protocol/coverage_lab/DEMO.md) and [earlier emulation](accounting_protocol/README.md#question) |

**Incompressible encodings**
| Folder | Question |
|---|---|
| [`incompressible_encodings/`](incompressible_encodings/) | Can stored weights and KV be encoded so that a cheater can't keep them compressed and rebuild them inside a challenge's deadline, and what does an honest server pay to decode them at the power cap? (cost model; an S2-64 decoder and its vLLM integration measured on an H100 NVL) |

[`common/`](common/) holds the modules used by more than one study (below).

## Folders before 19 December 2026
Until 19 December 2026 the studies were grouped by role (honest cost, cheating, memory challenges). Each study kept its
folder name; only the parent changed, except `cheating/overhead/`, now `transforms/cheater_overhead/`.

| Old path | New path |
|---|---|
| `honest_cost/quality_residual_rotation/` | [`transforms/quality_residual_rotation/`](transforms/quality_residual_rotation/) |
| `honest_cost/quality_neuron_side/` | [`transforms/quality_neuron_side/`](transforms/quality_neuron_side/) |
| `honest_cost/transform_overhead/` | [`transforms/transform_overhead/`](transforms/transform_overhead/) |
| `cheating/overhead/storage/` | [`transforms/cheater_overhead/storage/`](transforms/cheater_overhead/storage/) |
| `cheating/overhead/speed/` | [`transforms/cheater_overhead/speed/`](transforms/cheater_overhead/speed/) |
| `cheating/detectability/` | [`transforms/detectability/`](transforms/detectability/) |
| `cheating/inspection/` | [`commitment/inspection/`](commitment/inspection/) |
| `memory_challenges/declared_table/` | [`commitment/declared_table/`](commitment/declared_table/) |
| `memory_challenges/committed_formats/` | [`commitment/committed_formats/`](commitment/committed_formats/) |
| `memory_challenges/read_physics/` | [`challenges/read_physics/`](challenges/read_physics/) |
| `memory_challenges/tile_challenge/` | [`challenges/tile_challenge/`](challenges/tile_challenge/) |
| `memory_challenges/lane_chain/` | [`challenges/lane_chain/`](challenges/lane_chain/) |
| `memory_challenges/comparison/` | [`challenges/comparison/`](challenges/comparison/) |
| `memory_challenges/redteam/` | [`challenges/redteam/`](challenges/redteam/) |
| `memory_challenges/serving/` | [`challenges/serving/`](challenges/serving/) |
| `memory_challenges/network_rtt/` | [`challenges/network_rtt/`](challenges/network_rtt/) |
| `memory_challenges/README.md` | [`challenges/README.md`](challenges/README.md) |

## Setup
```bash
pip install -r requirements.txt            # torch 2.14.1 + CUDA 13; see the file for the rest
export PYTHONPATH=$PWD                      # run everything from the repository root (common/ is a package)
```
GPU work needs an H100 (the kernels target sm_90a: wgmma, TMA, clusters), `nvcc` and `ninja` on `PATH`. CUDA kernels are
compiled on first use with `torch.utils.cpp_extension.load_inline` into `build/` folders next to their sources.
Analysis notebooks run on a CPU from the shipped rows (they add the repository root to `sys.path` themselves).

## Placeholders
Every machine-specific location is an environment variable you set, with no default; `common/paths.py` stops with a
message naming the variable when one is needed and unset. The READMEs write them as `<NAME>`.

| Variable | What it points to | Needed by |
|---|---|---|
| `POE_MODEL_CACHE` | a Hugging Face hub cache with the model snapshots (e.g. `~/.cache/huggingface/hub`) | code that reads safetensors files directly: the serving accounting protocol's harness, challenge reads, the decode step, inspection calibration |
| `POE_DECLARED_DIR` | the root of the declared tables (about 47 GB each, written by `commitment/declared_table/`) | the challenge, the packed-format kernels, the generator |
| `POE_SCRATCH` | a local disk for large intermediate outputs (quantised models in transit, export streams, the inference red team's data sets) | every quality and cheating GPU job; the serving accounting protocol's kernel builds |
| `CUTLASS_DIR` | a CUTLASS 4.8.1 checkout (headers only) | the block-FP8 GEMM comparison |
| `EMULATOR_SRC` | a clone of github.com/NaciCankaya/hardware_rounding_error_predictor at commit 3f7cdf7 | the detectability cross-hardware check |
| `POE_VLLM_VENV` | the root of a Python 3.12 venv with `vllm==0.34.0` (torch 2.14.0+cu130) | the serving study (vLLM runs, the interruptible DeepGEMM) |
| `VARENA_SRC` | a clone of github.com/sg-ai-safety-hub/verification-arena at commit 9dfbc91 | the comparison's reference check (CPU) |
| `AMODO_SRC` | a clone of github.com/Amodo-Design/Memory-Accounting at commit c2c06a2 | the comparison's reference check (CPU) |
| `NVC_ENV` | a shell script that puts on `PATH` a Python with torch and numpy and the CUDA tools for building the kernels | `incompressible_encodings/nvl_constants/run.sh` |
| `S2W_VLLM_ENV` | a shell script that puts the vLLM environment's Python first on `PATH` and sets `HF_HOME` (vLLM 0.28.1rc1.dev472, torch 2.13.0+cu129, as recorded in the rows) | `incompressible_encodings/demo/decoder/run.sh`, `incompressible_encodings/demo/vllm/run_gpu.sh` |
| `S2W_GPU_UUID` | the UUID of the GPU to use (`nvidia-smi -L`) | `incompressible_encodings/demo/vllm/run_gpu.sh` |

Transformers and datasets use the usual `HF_HOME`; the first run downloads, later runs can set `HF_HUB_OFFLINE=1`.

## Release assets
Raw records that no notebook or table script reads, and files too large for git, are attached to the repository's
[GitHub release](https://github.com/OpenLabAIVerification/PoE_experiments/releases): one tarball per study, to unpack inside
that study's folder (`tar -xzf <asset>.tar.gz -C <study folder>`). The paths they add are listed in `.gitignore`.

| Asset | Unpack into | Contents | Unpacked |
|---|---|---|---|
| `transform_overhead.tar.gz` | `transforms/transform_overhead/` | the full row files of `blockhaar_b`, `bfp8_blockhaar_a/_b` and `bfp8_baseline` (every tag) | 10.0 MB |
| `overhead_storage.tar.gz` | `transforms/cheater_overhead/storage/` | the joint correction histograms (`results/hist/`, needed by notebook section 2), the per-tensor FP8 diff rows | 50.1 MB |
| `overhead_speed.tar.gz` | `transforms/cheater_overhead/speed/` | the development rows of the kernel versions that back no reported number (`results/dev/`) | 0.3 MB |
| `inspection.tar.gz` | `commitment/inspection/` | the per-cell outputs of the official inspection runs; the console logs of the fold audits (`fold_audits/logs/`) | 3.7 MB |
| `committed_formats.tar.gz` | `commitment/committed_formats/` | the Qwen3-8B job logs (GPTQ factorisation counts, llm-compressor logs) | 6.9 MB |
| `read_physics.tar.gz` | `challenges/read_physics/` | all near-ridge BF16 jobs (`results/ridge_all_jobs.jsonl`), the 50 Hz NVML traces of the final jobs | 4.3 MB |
| `tile_challenge.tar.gz` | `challenges/tile_challenge/` | the per-iteration samples behind the honest medians | 10.9 MB |
| `lane_chain.tar.gz` | `challenges/lane_chain/` | per-launch timings, per-job figures, and the check and measure logs of both modules | 4.9 MB |
| `serving.tar.gz` | `challenges/serving/` | the verifier rows, responder dumps, step timelines, load records, vLLM logs and kernel-only traces of the serving runs; the per-trigger pause records and DeepGEMM suite outputs | 253 MB |

`SHA256SUMS` lists their checksums. Host names, the node IP and GPU UUIDs are replaced by labels as in the rows (below);
paths specific to the original server are replaced by placeholders (`<venv>`, `<home>`, `<HF_HOME>`,
`<POE_MODEL_CACHE>`, `<POE_SCRATCH>`, `<POE_DECLARED_DIR>`, `<original tree>`), as in the rows in git.

## Shared modules (`common/`)
- `master_rotation.py`: the high-precision quality pipeline (models, norm-gain folding and rotation, llm-compressor
  quantisation, WikiText evaluation) and the per-GEMM detectability measurement; `fp4a8.py`: MXFP4/MXFP8 quantisers and
  GPTQ on the MXFP4 grid; `neuron_quality.py`, `neuron_quality_tables.py`: the neuron-side transforms and their tables;
- `transforms.py`: Haar, Sylvester and Paley constructors; `paths.py`: the placeholders; `plotstyle.py`: the figure
  style; `nvml_sidecar.py`: the NVML sampler of our timing harness (not published), vendored;
  `blake3_test_vectors.json`: the official BLAKE3 test vectors; `corpus/`: the prompt text (four public-domain
  novels).

## Reading the rows
- Rows are JSON lines, one file per experiment; most carry provenance: job ids (Slurm job numbers of the original
  cluster), a host label, GPU labels, and commit hashes of the private history this repository was curated from (they
  do not resolve here).
- **Identifiers replaced.** In every row, log, README and release asset, the original host names are replaced by
  `sxm-node` (the H100 SXM server of almost every run), `nvl-node` (an H100 NVL) and `rtx-node` (an RTX server), the
  node IP by `<node-ip>`, and the GPU UUIDs by `GPU-01` to `GPU-09` (one label per physical GPU, the same in every
  file). The lane chain's H100 NVL update (2026-12-13) ran on another H100 NVL server, `nvl-node-2`, GPU `GPU-10`. The incompressible-encodings study (2026-12-14/15) ran on the same server, on `GPU-10`, `GPU-11` and `GPU-12`. Nothing else in these files changed; every table script prints the same output as before. The accounting studies
  use board labels. The [emulation](accounting_protocol/README.md#setup) uses `board a` and `board b`.
  The [full replay runs](accounting_protocol/coverage_lab/DEMO.md#runs-and-source-records) use `board c`.
- **Old folders.** Rows, logs and release assets made before 19 December 2026 name the old folders (`honest_cost/`,
  `cheating/`, `memory_challenges/`); their new paths are in [Folders before 19 December 2026](#folders-before-19-december-2026).
- **Labels kept from the original runs:** "M1" = quality (M1a FP8, M1b INT4, M1c gpt-oss MXFP4), "M2" = detectability;
  in the memory-challenge files "red" = the attacker, "blue" = the defender, "referee" = the exercise's judge; `rt_*`
  module names in the challenge rows; `cr_*` (lane chain, comparison, serving) and `ri_*` (inference red team) in
  the newer rows, which each study's README maps to its public file names; `codex_base` = the reference fused GEMM of the transform-overhead study.
- Much of the experimental work was carried out by AI coding agents under the author's direction, and the red-team
  exercise was a game between such agents. Their working notes are not included; their results are in the READMEs and
  rows.

## Licence
Code (Python, CUDA and shell sources, the code cells of the notebooks, `requirements.txt`): Apache License 2.0
(`LICENSE`). Specifications, documentation, data, results, logs, figures and notebook outputs, including the release
assets: CC BY 4.0 (`LICENSE-CC-BY-4.0.md`). Third-party code and data: `THIRD_PARTY.md` (Pearl Research Labs' BLAKE3 round,
ISC; CUTLASS example 67, BSD-3-Clause; the BLAKE3 test vectors, CC0; verification-arena's chase kernels,
Apache-2.0; Amodo Memory-Accounting's kernels, no licence file, provenance stated; DeepGEMM, MIT, as patched in the
serving study; the BLAKE3 portable C files in the accounting protocol's archived second source, CC0 or Apache-2.0;
the prompt corpus, public domain).
