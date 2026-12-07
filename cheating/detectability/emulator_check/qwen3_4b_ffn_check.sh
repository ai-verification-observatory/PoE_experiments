#!/bin/bash
# Double-check of the hardware_rounding_error_predictor emulator on this software stack (see the M2 validation section
# of honest_cost/quality_residual_rotation/low_precision.ipynb): Qwen3-4B's layer-20 FFN block on 256 WikiText tokens, on one H100.
#   1. the repo's ffn_chain_test.py: capture with HF transformers -> CUTLASS ground truth -> CPU emulator (CUTLASS target)
#   2. naive_cublas.py: the emulator against cuBLAS as HF and M2 call it, no dispatch catalog, with the kernels cuBLAS picks
#   3. splitk_search.py: which split-K structure reproduces cuBLAS's split-K kernels
# Needs a GPU, nvcc (CUDA_HOME), ninja on PATH (the MUFU tables are built with torch's load_inline) and CUTLASS headers.
# Uses the caller's Hugging Face cache (HF_HOME).
# Usage: CUTLASS=<CUTLASS_DIR> WORK=<empty dir, ~1 GB> EMU_REPO=<EMULATOR_SRC> CUDA_HOME=<cuda> [PY=python] qwen3_4b_ffn_check.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
EMU_REPO=${EMU_REPO:?a clone of github.com/NaciCankaya/hardware_rounding_error_predictor (commit 3f7cdf7)}
CUTLASS=${CUTLASS:?path to a CUTLASS checkout (v4.8.1 used)}
WORK=${WORK:?working directory for a copy of the repo and its data}
PY=${PY:-python}
export CUDA_HOME=${CUDA_HOME:?the CUDA toolkit (nvcc)} NVCC_APPEND_FLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
export PATH=$CUDA_HOME/bin:$PATH TORCH_EXTENSIONS_DIR=$WORK/torch_extensions OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
command -v ninja > /dev/null || { echo "ninja is not on PATH"; exit 1; }
mkdir -p $WORK && cp -r $EMU_REPO/. $WORK/repo && cd $WORK/repo
echo "== $(date -u +%H:%M:%S) $(hostname), $(nvidia-smi --query-gpu=name,uuid --format=csv,noheader)"
echo "== emulator $(git log -1 --format=%h), torch/CUDA/transformers $($PY -c 'import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__)')"
nvcc -o cutlass_gemm_flex cutlass_gemm_flex.cu -I $CUTLASS/include -I $CUTLASS/tools/util/include -arch=sm_90 -std=c++17 -O2
$PY ffn_chain_test.py all 256
$PY -I $HERE/naive_cublas.py $WORK/repo/ffn_chain_data/seq256 $WORK/repo 2>&1 | grep -v USDT
$PY -I $HERE/splitk_search.py $WORK/repo/ffn_chain_data/seq256 $WORK/repo 2>&1 | grep -v USDT
echo "== $(date -u +%H:%M:%S) done"
