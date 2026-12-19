# Third-party code and data

## BLAKE3 round and permutation: Pearl Research Labs
`challenges/read_physics/core_b3.py`, `b3_u32.py`, `b3_u64.py`, `b3_u128.py` and `b3_bulk.py`, and
`challenges/lane_chain/lane_chain_kernels.cuh`, `cache_hard_kernels.cuh` and
`challenges/serving/serve_challenge_kernels.cuh`, and the CUDA sources in
`accounting_protocol/src/b3k.py` (also compiled into `src/chal.py`), contain the
BLAKE3 round and message permutation of Pearl Research Labs' CUDA code
(github.com/pearl-research-labs/pearl, `miner/pearl-gemm/csrc/blake3/blake3.cuh`, commit d7c517d), used verbatim on
plain register arrays. Licence of that repository:

```
ISC License

Copyright (c) 2025-2026 Pearl Research Labs
Copyright (c) 2015-2016 The Decred developers

Permission to use, copy, modify, and distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

## CUTLASS sm90 GEMM kernels: NVIDIA
`accounting_protocol/pause_lab/igemm.py` contains short fragments of CUTLASS 4.2.1's
`cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp` and `..._cooperative.hpp` (as installed with vLLM,
`vllm/third_party/deep_gemm/include`) as patch anchors, and writes patched copies of those two files at build time;
`accounting_protocol/pause_lab/igemm_cutlass.diff` is the patch with CUTLASS context lines. The headers themselves are
not included. Licence: BSD-3-Clause, as in the next section.

## CUTLASS example 67: NVIDIA
`transforms/transform_overhead/hidden_kernels/bfp8_gemm_cutlass.cu` is adapted from CUTLASS 4.8.1,
`examples/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling`. The CUTLASS headers themselves are not included
(`CUTLASS_DIR` points at a checkout). Licence:

```
Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## BLAKE3 test vectors
`common/blake3_test_vectors.json` is the official test-vector file of the BLAKE3 reference implementation
(github.com/BLAKE3-team/BLAKE3, `test_vectors/test_vectors.json`), dedicated to the public domain under CC0 1.0 and
also available under the Apache License 2.0.

## BLAKE3 portable C implementation (archived second source)
`accounting_protocol/second_source/dynamic_hbm/q32/standalone/vendor/blake3/` holds the portable C files of the
BLAKE3 reference implementation, version 1.8.7 (github.com/BLAKE3-team/BLAKE3), as the archived branch
`codex/dynamic-hbm-qwen3-32b` vendored them, with their licence files: CC0 1.0, Apache License 2.0, and Apache License
2.0 with LLVM exception (`LICENSE_CC0`, `LICENSE_A2`, `LICENSE_A2LLVM` in that folder).
`accounting_protocol/second_source/dynamic_hbm/dist/qwen3-hbm.tar.gz` bundles the same files with their licences.

## Prompt corpus
`common/corpus/`: four novels from Project Gutenberg (IDs 135, 2600, 1184, 2701), in the US public domain, with
every Project Gutenberg header, footer and reference removed (`common/corpus/README.md`).

## Data fetched at run time, not included
- Model weights and datasets from the Hugging Face Hub (Qwen3, RedHatAI's quantised Qwen3 checkpoints, gpt-oss-20b,
  WikiText-2, `neuralmagic/LLM_compression_calibration`, the lm-evaluation-harness tasks), under their own licences.
- The tensor-core emulator github.com/NaciCankaya/hardware_rounding_error_predictor (Apache 2.0), used by
  `transforms/detectability/emulator_check/` and `transforms/quality_residual_rotation/low_precision.ipynb`.

## verification-arena: sg-ai-safety-hub
`challenges/comparison/verification_arena_chase.cu` and `verification_arena_bfly.cuh` are verbatim copies of
`schemes/memory_link_exhaustion/gpu/cuda/chase.cu` and `bfly.cuh` of github.com/sg-ai-safety-hub/verification-arena at
commit 9dfbc91469c4c4e388fab4827f72da4813d04164; the only change is a 3-line provenance header.
`verification_arena.py` ports `mix64`, `ch_scale`, `ch_granules_mix`, `ch_geometry` and `ch_chain` of
`schemes/memory_link_exhaustion/encodings/ref.py` to numpy and passes the launch arguments of `chase_honest_launch`.
Licence: Apache License 2.0, the same text as this repository's `LICENSE`; that repository's licence names no
copyright holder and it has no NOTICE file.

## Memory-Accounting: Amodo Design
`challenges/comparison/amodo_posm.cu`, `amodo_posm_core.h`, `amodo_codec89.h` and `amodo_field89.h` are
verbatim copies of `memory_accounting/kernels/posm.cu`, `posm_core.h`, `codec89.h` and `field89.h` of
github.com/Amodo-Design/Memory-Accounting at commit c2c06a22871be4ae1529a4f13e830b4b58b05e3a; the only change is a
3-line provenance header. `amodo_accounting.py` ports `splitmix64`, `siphash24_128`, `red61`, `chain_polyk`,
`chain_mixkey`, `chain_foldk`, `matrix`, `image_group`, `entry` and `chain` of `memory_accounting/core/reference.py`,
and `Keys.deterministic`, `pack_params` and `P_FIELDS` of `core/params.py`, to numpy, and builds and launches the
kernels as `core/backend.py` and `prover/strategies.py` do. That repository has no licence file at this commit; the
files are included from the public repository with their provenance stated.

`challenges/comparison/reference_check.py` imports both projects' reference code from clones the user supplies
(`AMODO_SRC`, `VARENA_SRC`); none of that code is shipped.

## DeepGEMM: DeepSeek (as vendored in vLLM 0.34.0)
`challenges/serving/deepgemm_interruptible_1d2d.cuh` and `deepgemm_interruptible_sched.cuh` are modified copies
of `deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh` (sha256 fe9a88b1…) and `deep_gemm/scheduler/gemm.cuh` (sha256 7b53d5a9…)
of DeepGEMM 2.8.1 (github.com/deepseek-ai/DeepGEMM) as vendored in vLLM 0.34.0 (`vllm/third_party/deep_gemm/`); the
modification adds cooperative preemption at tile boundaries. `challenges/serving/deepgemm_patch/*.diff` contain
upstream lines as context. The vendored copy ships no licence file and its headers carry no notice.
Licence (upstream `LICENSE`, main branch, read 2026-12-06; vLLM's vendored copy ships none):

```
MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## vLLM
The serving study runs vLLM 0.34.0 (Apache License 2.0) from its own venv (`POE_VLLM_VENV`) and hooks into it at run
time (`challenges/serving/serve_vllm_hooks.py`, `pause_vllm.py`); no vLLM code is copied, apart from the
DeepGEMM files above.


## FlashAttention 3 prefill headers

The generators in `accounting_protocol/fa3_stop/` use short patch anchors from
`hopper/flash_fwd_launch_template.h`, `hopper/flash_fwd_kernel_sm90.h`,
`hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` and `hopper/utils.h` in
[vllm-flash-attn](https://github.com/vllm-project/flash-attention/tree/506341a143fcabd4bb79052a7605ada727d6b3f5/hopper).
The build generates private copies at run time. The upstream headers and binaries
are external dependencies. The header notices and licence follow.

```
Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
Copyright (c) 2024, Tri Dao.

BSD 3-Clause License

Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```
