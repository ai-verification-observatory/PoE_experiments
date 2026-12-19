// Adapted from CUTLASS 4.8.1, examples/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling.
// Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause (full text in THIRD_PARTY.md at the repository root)
// CUTLASS 4.8.1 SM90 block-scaled FP8 GEMM (example 67, groupwise variant: KernelTmaWarpSpecialized{Cooperative,Pingpong}
// FP8Blockwise mainloop) for the GEMM comparison of the block-FP8 run (README.md). One configuration per compiled
// extension, selected with -D flags by bfp8_gemm_cutlass.py:
//   BG_TM, BG_TN      tile M, N (tile K = 128 = the scale group)
//   BG_CM, BG_CN      cluster shape
//   BG_PINGPONG       1: Pingpong schedule, 0: Cooperative
//   BG_SWAP           0: D = x W^T as is (A = x8 [M, K] row-major with 1 x 128 scales, B = W8 [N, K] with 128 x 128)
//                     1: swap A and B for small M: D^T = W8 x8^T (A = W8 with 128 x 128 scales, B = x8 with 1 x 128
//                        scales, D column-major = out [M, N] row-major), so the token count is the wgmma N dimension
// Operands: x8 [M, K] e4m3 row-major; xs FP32 token-major, element (m, kb) at xs + kb * ld + m (ld % 4 == 0 for TMA);
// W8 [N, K] e4m3 row-major; Ws FP32 [N/128, K/128] row-major; out [M, N] BF16 row-major. Host checks in Python.
#include <cuda_runtime.h>
#include <stdint.h>
#include "cutlass/cutlass.h"
#include "cutlass/arch/config.h"
// nvcc 13.4 makes CUTLASS enable its SM107 oversized-smem path, but these CUDA headers lack the attribute it names;
// the path is SM107-only (never taken on SM90), so disable it.
#undef CUDA_OVERSIZED_SMEM_ENABLED
#include "cutlass/numeric_types.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

using ElementA = cutlass::float_e4m3_t;
using ElementB = cutlass::float_e4m3_t;
using ElementD = cutlass::bfloat16_t;
using ElementC = void;
using ElementAccumulator = float;
using ElementCompute = float;
using TileShape = Shape<Int<BG_TM>, Int<BG_TN>, _128>;
using ClusterShape = Shape<Int<BG_CM>, Int<BG_CN>, _1>;
using LayoutA = cutlass::layout::RowMajor;      // A is K-major in both orientations
using LayoutB = cutlass::layout::ColumnMajor;   // B is K-major in both orientations
#if BG_SWAP
using LayoutD = cutlass::layout::ColumnMajor;
// A = weights: 128 x 128 blocks, K-major scales (Ws row-major); B = activations: 1 x 128 groups, token-major scales
using ScaleConfig = cutlass::detail::Sm90BlockwiseScaleConfig<128, 1, 128, cute::GMMA::Major::K, cute::GMMA::Major::MN>;
#else
using LayoutD = cutlass::layout::RowMajor;
// A = activations: 1 x 128 groups, token-major scales; B = weights: 128 x 128 blocks, K-major scales (Ws row-major)
using ScaleConfig = cutlass::detail::Sm90BlockwiseScaleConfig<1, 128, 128, cute::GMMA::Major::MN, cute::GMMA::Major::K>;
#endif
using LayoutC = LayoutD;
using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());
constexpr int AlignA = 16, AlignB = 16, AlignD = 8, AlignC = 8;

#if BG_PINGPONG
using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedPingpongFP8Blockwise;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecialized;
#else
using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedCooperativeFP8Blockwise;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecializedCooperative;
#endif

using FusionOperation = cutlass::epilogue::fusion::Sm90EVT<cutlass::epilogue::fusion::Sm90AccFetch>;
using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute,
    ElementC, LayoutC, AlignC, ElementD, LayoutD, AlignD, EpilogueSchedule, FusionOperation>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    ElementA, cute::tuple<LayoutA, LayoutSFA>, AlignA,
    ElementB, cute::tuple<LayoutB, LayoutSFB>, AlignB,
    ElementAccumulator, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    KernelSchedule>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
using StrideA = typename Gemm::GemmKernel::StrideA;
using StrideB = typename Gemm::GemmKernel::StrideB;
using StrideC = typename Gemm::GemmKernel::StrideC;
using StrideD = typename Gemm::GemmKernel::StrideD;

static typename Gemm::Arguments make_args(int64_t x8, int64_t xs, int64_t w8, int64_t ws, int64_t out, int M, int N,
                                          int K, int ld) {
  const int KB = K / 128;
  // token-major activation scales with column stride ld: ((1, M), (128, K/128), L) -> m + kb * ld
  auto act_layout = make_layout(make_shape(make_shape(Int<1>{}, M), make_shape(Int<128>{}, KB), 1),
                                make_stride(make_stride(_0{}, _1{}), make_stride(_0{}, ld), ld * KB));
#if BG_SWAP
  const int PM = N, PN = M;     // problem: D^T [N, M] = W8 [N, K] x8^T
  auto sfa = ScaleConfig::tile_atom_to_shape_SFA(make_shape(PM, PN, K, 1));
  LayoutSFB sfb = act_layout;
  const void* pa = (const void*)w8; const void* pb = (const void*)x8;
  const float* psa = (const float*)ws; const float* psb = (const float*)xs;
#else
  const int PM = M, PN = N;
  LayoutSFA sfa = act_layout;
  auto sfb = ScaleConfig::tile_atom_to_shape_SFB(make_shape(PM, PN, K, 1));
  const void* pa = (const void*)x8; const void* pb = (const void*)w8;
  const float* psa = (const float*)xs; const float* psb = (const float*)ws;
#endif
  StrideA sA = cutlass::make_cute_packed_stride(StrideA{}, make_shape(PM, K, 1));
  StrideB sB = cutlass::make_cute_packed_stride(StrideB{}, make_shape(PN, K, 1));
  StrideD sD = cutlass::make_cute_packed_stride(StrideD{}, make_shape(PM, PN, 1));
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {PM, PN, K, 1},
      {(const ElementA*)pa, sA, (const ElementB*)pb, sB, psa, sfa, psb, sfb},
      {{}, nullptr, sD, (ElementD*)out, sD}};
  return args;
}

// -1: CUTLASS cannot implement the problem (nothing launched); otherwise the workspace size in bytes
int64_t workspace(int64_t x8, int64_t xs, int64_t w8, int64_t ws, int64_t out, int64_t M, int64_t N, int64_t K, int64_t ld) {
  auto args = make_args(x8, xs, w8, ws, out, (int)M, (int)N, (int)K, (int)ld);
  if (Gemm::can_implement(args) != cutlass::Status::kSuccess) return -1;
  return (int64_t)Gemm::get_workspace_size(args);
}

// 0 on success; a positive cutlass::Status code or -1 when not launched
int64_t run(int64_t x8, int64_t xs, int64_t w8, int64_t ws, int64_t out, int64_t M, int64_t N, int64_t K, int64_t ld,
            int64_t wksp, int64_t stream) {
  auto args = make_args(x8, xs, w8, ws, out, (int)M, (int)N, (int)K, (int)ld);
  Gemm gemm;
  if (gemm.can_implement(args) != cutlass::Status::kSuccess) return -1;
  cutlass::Status st = gemm.initialize(args, (void*)wksp, (cudaStream_t)stream);
  if (st != cutlass::Status::kSuccess) return 1000 + (int64_t)st;
  st = gemm.run((cudaStream_t)stream);
  if (st != cutlass::Status::kSuccess) return 2000 + (int64_t)st;
  return 0;
}

int64_t smem_bytes() { return (int64_t)sizeof(typename GemmKernel::SharedStorage); }
