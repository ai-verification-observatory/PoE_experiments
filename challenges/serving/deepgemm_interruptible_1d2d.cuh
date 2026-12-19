#pragma once

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/scheduler/gemm.cuh>

namespace deep_gemm {

// ---- interruptible patch r5 (serving study, 2026-12-06): cooperative preemption of the persistent FP8 GEMM ----------
// Tiles are handed out by an atomic cluster-ticket counter (ticket t = blocks t * kNumTMAMulticast + rank, the same
// pairs as the static schedule); a CTA leaves at a tile boundary while the challenge's pause flag is set and the
// challenge is not yet resident, provided at least `reserve` CTAs of the oversubscribed grid have not started (they
// finish the remaining tiles after the challenge); otherwise it waits (bounded) for the flag to clear. Rank 0 of a
// cluster decides for both CTAs (DSMEM mailbox + remote mbarrier arrive). Control words are self-resetting: the last
// CTA of a launch zeroes them (all control accesses follow cudaGridDependencySynchronize, so PDL chains are safe).
// No traps or asserts added; every spin is bounded by %globaltimer.
// Revision 2 (job 9661, full-speed pass: 132 pause-wait timeouts in some triggers): with the armwait trigger the flag
// is set by the armed kernel, and the challenge kernel is only launched after that kernel has ended. In that gap every
// freed SM went to an unstarted GEMM CTA, which saw the flag and exited at once; the churn used up the reserve within
// microseconds, the last CTAs waited on every SM (one DeepGEMM CTA fills an SM's shared memory), so the challenge could
// not become resident and the wait timed out. Now a CTA that sees the flag exits only once the challenge has started
// (at least one of its CTAs counted in cnt[0]; its pending CTAs then get every freed SM by stream priority) or
// kCpLaunchDelayNs after the first CTA saw the flag (stamp in cp_ctl[3]); until then it waits at the tile boundary.
// Revision 3 (job 9662, full-speed pass: 132 timeouts in one trigger at the end of a GEMM): a CTA first checks whether
// any tile is left and, if none, exits whatever the flag (the synthetic kernel did; this port did not). Before, CTAs that
// started after the last ticket was taken found the reserve rule false (all CTAs started) and waited on every SM.
// Revision 4 (job 9666, vLLM traced wave: 8 of 2543 triggers stalled 50 ms, first challenge CTA at 50 ms, all in
// decode CUDA graphs under CUPTI tracing; none in the untraced wave): the 15 us fallback exit let CTAs leave before the
// challenge kernel had been launched (its launch was late), the churn used up the reserve and the waits ran into the
// bound. Now a CTA exits only once the challenge has started, waits only while the challenge is fully resident (it
// then cannot block it), and otherwise keeps computing; nothing waits on the reserve rule any more.
// Revision 5 (job 9670, r4 suite: all checks passed, but the patched pause latency fell behind unpatched, worst p99
// 2.8 ms): without any exit before the challenge starts, the challenge often could not start at all (its first CTAs
// found no free SM: the armed kernel had shared an SM with a GEMM CTA), so the GEMM ran to its end. Fallback exits
// after kCpLaunchDelayNs are back, capped at `reserve` CTAs per pause (cp_ctl[4]), so one pause cannot use up the
// reserve whatever the launch delay.
static constexpr uint32_t kCpEnd = 0xffffffffu, kCpMail = 8, kCpLaunchDelayNs = 15000;
CUTLASS_DEVICE uint64_t cp_dg_gt() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
CUTLASS_DEVICE uint32_t cp_dg_ld(const uint32_t* p) {
    uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
CUTLASS_DEVICE uint32_t cp_dg_smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

template <uint32_t kNumFormerIters, uint32_t kGap, uint32_t kEnd, typename func_t>
CUTLASS_DEVICE void dispatch_num_former_iters(uint32_t num_former_iters, const func_t& func) {
    if (num_former_iters == kNumFormerIters) {
        func(cute::Int<kNumFormerIters>{});
        return;
    }

    if constexpr (kNumFormerIters + kGap <= kEnd)
        dispatch_num_former_iters<kNumFormerIters + kGap, kGap, kEnd>(num_former_iters, func);
}

template <cute::UMMA::Major kMajorSFB,
          uint32_t SHAPE_M, uint32_t SHAPE_N, uint32_t SHAPE_K,
          uint32_t kNumGroups,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t kSwizzleAMode, uint32_t kSwizzleBMode, uint32_t kSwizzleDMode,
          uint32_t kNumStages,
          uint32_t kNumTMAThreads, uint32_t kNumMathThreads,
          uint32_t kNumTMAMulticast, bool kIsTMAMulticastOnA,
          uint32_t kNumSMs, GemmType kGemmType,
          typename cd_dtype_t>
CUTLASS_GLOBAL __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1) void
sm90_fp8_gemm_1d2d_impl(float* sfb, int* grouped_layout,
                        uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_a,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_b,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_d,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_sfa,
                        uint32_t* cp_ctl, uint32_t* cp_stats, uint32_t* cp_hits, const uint32_t* cp_cnt,
                        uint32_t cp_chal_grid, uint32_t cp_grid, uint32_t cp_reserve, uint64_t cp_timeout_ns) {
    // cp_ctl (device u32[8], zero before the first launch, self-resetting): [0] cluster tickets taken, [1] CTAs
    // started, [2] CTAs finished, [3] pause stamp (revision 2), [4] fallback exits in this pause (revision 5). cp_stats (optional, u32[8]): [0] tiles, [1] pause exits (CTAs), [2] pause waits,
    // [3] wait timeouts, [4] mailbox timeouts. cp_hits (optional, u32[num_blocks]): +1 per computed tile.
    // cp_cnt (optional): the challenge's counters ([0] started, [2] pause_done, [5] pause flag).
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
    // Scaling checks
    DG_STATIC_ASSERT(BLOCK_K == 128, "Only support per-128-channel FP8 scaling");
    DG_STATIC_ASSERT(
        math::constexpr_ceil_div(BLOCK_N, BLOCK_K) == 1 or
        (math::constexpr_gcd(BLOCK_N, BLOCK_K) == BLOCK_N - BLOCK_K), "Too much B scales in a single block");

    // C/D type: only BF16 without accumulation
    DG_STATIC_ASSERT(cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t>, "Invalid C/D data dtype");

    // Types
    using WGMMA = typename mma::sm90::FP8MMASelector<BLOCK_N>::type;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    DG_STATIC_ASSERT(BLOCK_M % WGMMA::M == 0 or BLOCK_M < WGMMA::M, "Invalid block size");

    // Overwrite shape constants if the compiler gives
    shape_m = SHAPE_M != 0 ? SHAPE_M : shape_m;
    shape_n = SHAPE_N != 0 ? SHAPE_N : shape_n;
    shape_k = SHAPE_K != 0 ? SHAPE_K : shape_k;

    // Shared memory
    static constexpr bool kMustUseUniformedScaleB = (BLOCK_K % BLOCK_N == 0);
    static constexpr uint32_t SMEM_D_SIZE = math::constexpr_align(BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(__nv_bfloat16)), 1024u);
    static constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3);
    static constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(__nv_fp8_e4m3);
    static constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = BLOCK_M * sizeof(float);
    static constexpr uint32_t ALIGNED_SMEM_SFA_SIZE_PER_STAGE = math::constexpr_align(SMEM_SFA_SIZE_PER_STAGE, 128u);
    const uint32_t shape_k_scales = math::ceil_div(shape_k, BLOCK_K);
    const uint32_t shape_n_sfb = math::ceil_div(shape_n, BLOCK_K);
    const uint32_t smem_sfb_size = math::align<uint32_t>(shape_k_scales * (kMustUseUniformedScaleB ? 1 : 2) * sizeof(float), sizeof(Barrier));

    // NOTES: Make sure we have enough shared memory for WGMMA padding
    static constexpr uint32_t WGMMA_A_SIZE_PER_STAGE = WGMMA::M * BLOCK_K * sizeof(__nv_fp8_e4m3);
    DG_STATIC_ASSERT(WGMMA_A_SIZE_PER_STAGE <= SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE * kNumStages, "Memory Out of bound for WGMMA");

    // Configs
    const uint32_t num_total_k_blocks = math::ceil_div(shape_k, BLOCK_K);
    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_a);
        cute::prefetch_tma_descriptor(&tensor_map_b);
        cute::prefetch_tma_descriptor(&tensor_map_sfa);
        cute::prefetch_tma_descriptor(&tensor_map_d);
    }
    __syncwarp();

    // Align to 1024 bytes for swizzle-128B
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    DG_STATIC_ASSERT(SMEM_D_SIZE % 1024 == 0, "Shared memory of A/B must be aligned to 1024 bytes");

    // Data on shared memory
    auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer);
    auto smem_a = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });
    constexpr uint32_t SMEM_SF_OFFSET = SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
    auto smem_sfa = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer + SMEM_SF_OFFSET + i * ALIGNED_SMEM_SFA_SIZE_PER_STAGE);
    });
    auto smem_sfb = reinterpret_cast<float*>(smem_buffer + SMEM_SF_OFFSET + kNumStages * ALIGNED_SMEM_SFA_SIZE_PER_STAGE);

    // Fill barriers
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(reinterpret_cast<uint8_t*>(smem_sfb) + smem_sfb_size);
    __shared__ uint32_t cp_tile[kNumStages];             // block index (or kCpEnd) of the tile whose first stage this is
    __shared__ uint32_t cp_mail[kCpMail];                // rank 0 -> rank 1 decisions (DSMEM)
    __shared__ alignas(8) uint64_t cp_mail_bar_raw[kCpMail];
    auto cp_mail_bar = reinterpret_cast<Barrier*>(cp_mail_bar_raw);
    auto full_barriers     = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + i; });
    auto empty_barriers    = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + kNumStages + i; });

    // Initialize barriers
    DG_STATIC_ASSERT(kNumTMAMulticast <= 32, "Too many TMA multicast");
    if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
        // NOTES: we always use `lane_idx` to arrive for the `lane_idx`-th CTA in the cluster,
        // even with TMA multicast disabled, we want to make the behavior aligned
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++ i) {
            full_barriers[i]->init(1);
            empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kCpMail; ++ i)
            cp_mail_bar[i].init(1);

        // Make initialized barrier visible in async proxy
        cutlass::arch::fence_barrier_init();
    }

    // Synchronize all threads to make barrier visible in normal memory model
    (kNumTMAMulticast > 1) ? comm::cluster_sync_with_relaxed_arrive() : __syncthreads();

    // Register reconfigurations
    constexpr uint32_t kNumTMARegisters = 40;
    constexpr uint32_t kNumMathRegisters = kNumMathThreads == 128 ? 248 : 232;

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();
    if (threadIdx.x == 0) atomicAdd(cp_ctl + 1, 1u);     // CTAs started (after the PDL wait: previous launch reset)

    // Block scheduler
    uint32_t m_block_idx, n_block_idx;
    auto scheduler = sched::Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumGroups, kNumTMAMulticast, kIsTMAMulticastOnA, kNumSMs>(shape_m, shape_n, shape_k, grouped_layout);

    // Pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    if (warp_idx >= kNumMathThreads / 32) {
        // TMA warp-group for loading data
        cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();

        // NOTES: only one thread (or warp) will be used
        // We use the third warp, as warp 0/1 may be doing WGMMA with `BLOCK_M == 32`
        if (warp_idx == kNumMathThreads / 32 + 2 and cute::elect_one_sync()) {
            // interruptible patch: cooperative schedule (cluster tickets from cp_ctl[0]; rank 0 decides, rank 1 follows)
            const uint32_t cp_rank = kNumTMAMulticast > 1 ? cute::block_rank_in_cluster() : 0u;
            const uint32_t cp_num_tickets = math::ceil_div(scheduler.num_blocks, kNumTMAMulticast);
            uint32_t cp_seq = 0;
            bool cp_ignore_pause = false;
            while (true) {
                uint32_t cp_v = kCpEnd;
                if (cp_rank == 0) {
                    while (true) {
                        if (cp_dg_ld(cp_ctl + 0) >= cp_num_tickets) { cp_v = kCpEnd; break; }   // none left (rev. 3)
                        if (cp_cnt != nullptr and not cp_ignore_pause and cp_dg_ld(cp_cnt + 5) != 0u) {
                            uint32_t ts = cp_dg_ld(cp_ctl + 3);             // first observer stamps the pause
                            if (ts == 0u) {
                                const uint32_t now = static_cast<uint32_t>(cp_dg_gt()) | 1u;
                                const uint32_t old = atomicCAS(cp_ctl + 3, 0u, now);
                                ts = old == 0u ? now : old;
                            }
                            int cp_act = 0;                                  // 0 compute on, 1 exit, 2 wait (r4)
                            while (true) {                                   // bounded by kCpLaunchDelayNs
                                const uint32_t done = cp_dg_ld(cp_cnt + 2), started = cp_dg_ld(cp_cnt + 0);
                                const bool resident = started >= (done + 1u) * cp_chal_grid;
                                const bool chal_started = started > done * cp_chal_grid;
                                const bool can_exit = cp_dg_ld(cp_ctl + 1) + cp_reserve <= cp_grid;
                                if (resident) { cp_act = 2; break; }         // challenge fully on: wait, bounded
                                if (chal_started) { cp_act = can_exit ? 1 : 0; break; }
                                if (static_cast<uint32_t>(cp_dg_gt()) - ts >= kCpLaunchDelayNs) {
                                    // not started within the delay (r5): at most `reserve` CTAs per pause leave anyway
                                    // (the challenge's first CTAs may need an SM no GEMM CTA holds, e.g. when the armed
                                    // kernel sat beside one); the cap keeps a late launch from churning the reserve away
                                    if (can_exit and cp_dg_ld(cp_ctl + 4) < cp_reserve and
                                        atomicAdd(cp_ctl + 4, kNumTMAMulticast) < cp_reserve) cp_act = 1;
                                    break;
                                }
                                if (cp_dg_ld(cp_cnt + 5) == 0u) break;
                                __nanosleep(200);
                            }
                            if (cp_act == 1) {                               // free the SM(s) for the challenge
                                if (cp_stats != nullptr) atomicAdd(cp_stats + 1, kNumTMAMulticast);
                                cp_v = kCpEnd;
                                break;
                            }
                            if (cp_act == 2) {
                                const uint64_t t0 = cp_dg_gt();              // bounded wait for the flag to clear
                                while (cp_dg_ld(cp_cnt + 5) != 0u and cp_dg_gt() - t0 < cp_timeout_ns) __nanosleep(500);
                                if (cp_stats != nullptr) atomicAdd(cp_stats + 2, 1u);
                                if (cp_dg_ld(cp_cnt + 5) != 0u) {
                                    if (cp_stats != nullptr) atomicAdd(cp_stats + 3, 1u);
                                    cp_ignore_pause = true;
                                }
                                continue;
                            }
                            // cp_act == 0: challenge not started within kCpLaunchDelayNs, or no CTA may leave:
                            // take the next tile (re-checked at the next boundary)
                        }
                        if (cp_cnt != nullptr and cp_dg_ld(cp_ctl + 3) != 0u and cp_dg_ld(cp_cnt + 5) == 0u) {
                            atomicExch(cp_ctl + 3, 0u);                      // pause over: clear the stamp and
                            atomicExch(cp_ctl + 4, 0u);                      // the fallback-exit count
                        }
                        const uint32_t t = atomicAdd(cp_ctl + 0, 1u);
                        cp_v = t < cp_num_tickets ? t : kCpEnd;
                        break;
                    }
                    if constexpr (kNumTMAMulticast > 1) {                   // mailbox to rank 1
                        const uint32_t slot = cp_seq % kCpMail;
                        uint32_t rmail = cute::set_block_rank(cp_dg_smem_addr(&cp_mail[slot]), 1);
                        uint32_t rbar = cute::set_block_rank(cp_dg_smem_addr(&cp_mail_bar[slot]), 1);
                        asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(rmail), "r"(cp_v) : "memory");
                        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rbar) : "memory");
                    }
                } else {
                    const uint32_t slot = cp_seq % kCpMail, parity = (cp_seq / kCpMail) & 1u;
                    const uint32_t bar = cp_dg_smem_addr(&cp_mail_bar[slot]);
                    const uint64_t t0 = cp_dg_gt();
                    uint32_t ready = 0;
                    while (not ready) {
                        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                                     " selp.u32 %0, 1, 0, p;\n}" : "=r"(ready) : "r"(bar), "r"(parity) : "memory");
                        if (not ready and cp_dg_gt() - t0 > 4u * cp_timeout_ns + 100000000ull) break;
                    }
                    if (ready) {
                        cp_v = *reinterpret_cast<volatile uint32_t*>(&cp_mail[slot]);
                    } else {
                        if (cp_stats != nullptr) atomicAdd(cp_stats + 4, 1u);
                        cp_v = kCpEnd;
                    }
                }
                ++ cp_seq;
                if (cp_v == kCpEnd) {                                       // end / pause exit: tell the math warps
                    empty_barriers[stage_idx]->wait(phase ^ 1);
                    cp_tile[stage_idx] = kCpEnd;
                    full_barriers[stage_idx]->arrive();
                    break;
                }
                const uint32_t cp_blk = cp_v * kNumTMAMulticast + cp_rank;
                if (cp_blk >= scheduler.num_blocks)                         // rank 1 past the last tile: next is the end
                    continue;
                scheduler.cp_set_block(cp_blk, m_block_idx, n_block_idx);
                // Assign TMA multicast number into A and B
                // NOTES: there may be additional odd rows/columns or cases where multicast is not possible.
                const bool is_tma_multicast_valid = scheduler.is_tma_multicast_valid(m_block_idx);
                const uint32_t num_tma_multicast_a = (kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
                const uint32_t num_tma_multicast_b = (not kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
                DG_STATIC_ASSERT(kNumTMAMulticast <= 2, "Scheduler does not support > 2 TMA multicast");

                for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait consumer release
                    empty_barriers[stage_idx]->wait(phase ^ 1);
                    if (k_block_idx == 0) cp_tile[stage_idx] = cp_blk;     // published by this stage's arrive

                    // Issue TMA A
                    constexpr bool kIsBatchedMM = (kGemmType == GemmType::Batched);
                    const uint32_t batch_idx = (kIsBatchedMM ? scheduler.current_group_idx : 0);

                    constexpr bool kWithGroupOffsetA = kGemmType == GemmType::MGroupedMasked;
                    auto& full_barrier = *full_barriers[stage_idx];
                    const uint32_t k_idx = k_block_idx * BLOCK_K;
                    tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode, __nv_fp8_e4m3, kIsBatchedMM>(&tensor_map_a, &full_barrier,
                             smem_a[stage_idx], k_idx, scheduler.get_global_idx<kWithGroupOffsetA>(shape_m, BLOCK_M, m_block_idx),
                             num_tma_multicast_a, batch_idx);
                    tma::copy<BLOCK_M, BLOCK_K, 0>(&tensor_map_sfa, &full_barrier,
                             smem_sfa[stage_idx], m_block_idx * BLOCK_M, scheduler.template get_global_idx<kWithGroupOffsetA, sched::IndexType::SF_K>(shape_k_scales, 1, k_block_idx),
                             num_tma_multicast_a);

                    // Issue TMA B
                    tma::copy<BLOCK_K, BLOCK_N, kSwizzleBMode, __nv_fp8_e4m3, kIsBatchedMM>(&tensor_map_b, &full_barrier,
                             smem_b[stage_idx], k_idx, scheduler.get_global_idx<true>(shape_n, BLOCK_N, n_block_idx, m_block_idx),
                             num_tma_multicast_b, batch_idx);
                    full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE);
                }
            }

            // To safely deconstruct distributed shared barriers, we need another round of empty waits
            if constexpr (kNumTMAMulticast > 1) {
                for (uint32_t i = 0; i < kNumStages; advance_pipeline(i))
                    empty_barriers[stage_idx]->wait(phase ^ 1);
            }
        }
    } else {
        // Math warp-groups for WGMMA
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        // NOTES: use `__shfl_sync` to encourage NVCC to use unified registers
        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
        const auto r_0 = warp_idx * 16 + lane_idx / 4, r_1 = r_0 + 8;

        auto a_desc = mma::sm90::make_smem_desc(smem_a[0] + math_wg_idx * WGMMA::M * BLOCK_K, 1);
        auto b_desc = mma::sm90::make_smem_desc(smem_b[0], 1);
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);

        // Persistently schedule over blocks (interruptible patch: the block index comes with the tile's first stage)
        while (true) {
            full_barriers[stage_idx]->wait(phase);
            const uint32_t cp_blk = *reinterpret_cast<volatile uint32_t*>(&cp_tile[stage_idx]);
            if (cp_blk == kCpEnd)
                break;
            scheduler.cp_set_block(cp_blk, m_block_idx, n_block_idx);
            // Decide the number of scales B to load
            // interruptible patch: upstream trap on shape_n % 8 removed; the host checks N % 8 == 0 before every launch
            uint32_t num_former_iters = BLOCK_N / 8, num_full_iters = num_former_iters;
            if constexpr (not kMustUseUniformedScaleB) {
                num_former_iters = min(BLOCK_N, BLOCK_K - n_block_idx * BLOCK_N % BLOCK_K) / 8;
                num_full_iters = min(shape_n - n_block_idx * BLOCK_N, BLOCK_N) / 8;
            }
            uint32_t num_sfb = shape_k_scales * (num_former_iters >= num_full_iters ? 1 : 2);

            // Load B scales with math warp-groups
            // NOTES: except the first warp, we want to overlap loading B scales with TMA stores between tasks
            if (threadIdx.x >= 32) {
                auto previous_group_offset = scheduler.template get_global_idx<true, sched::IndexType::SF_K>(shape_n_sfb * shape_k_scales, 0, 0, m_block_idx);
                const uint32_t stride_n_sfb = kMajorSFB == cute::UMMA::Major::MN ? 1 : shape_k_scales;
                const uint32_t stride_k_sfb = kMajorSFB == cute::UMMA::Major::MN ? shape_n_sfb : 1;
                auto local_sfb = sfb + previous_group_offset + ((n_block_idx * BLOCK_N) / BLOCK_K) * stride_n_sfb;

                #pragma unroll
                for (uint32_t i = threadIdx.x - 32; i < num_sfb; i += kNumMathThreads - 32)
                    ptx::st_shared(smem_sfb + i, i < shape_k_scales ? local_sfb[i * stride_k_sfb] : local_sfb[(i - shape_k_scales) * stride_k_sfb + stride_n_sfb]);
            }
            cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);

            // Accumulation for WGMMA or CUDA promotion
            constexpr uint32_t WAVE_BLOCK_M = BLOCK_M <= WGMMA::M ? BLOCK_M : WGMMA::M * 2;
            DG_STATIC_ASSERT(BLOCK_M % WAVE_BLOCK_M == 0, "Invalid block sizes");
            float accum[WGMMA::kNumAccum], final_accum[WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M)] = {0};
            
            // Pick threads whose WGMMA results are to be stored in shared memory
            DG_STATIC_ASSERT(BLOCK_M >= 64 or kNumMathThreads == 128, "Only one math warp group for `BLOCK_M < 64`");
            constexpr uint32_t kNumWGMMAStoreThreads = WAVE_BLOCK_M * (128 / WGMMA::M);
            const bool do_wgmma_store = BLOCK_M >= WGMMA::M or warp_idx < kNumWGMMAStoreThreads / 32;

            // Empty barrier arrival
            auto empty_barrier_arrive = [&]() {
                if constexpr (kNumTMAMulticast == 1) {
                    lane_idx == 0 ? empty_barriers[stage_idx]->arrive() : void();
                } else {
                    auto target_cta = scheduler.is_peer_cta_alive ? lane_idx : cute::block_rank_in_cluster();
                    lane_idx < kNumTMAMulticast ? empty_barriers[stage_idx]->arrive(target_cta) : void();
                }
            };

            // Skip useless computations
            if (scheduler.is_computation_valid(m_block_idx, math_wg_idx * WGMMA::M)) {
                // The compiler must know the dynamic variable `num_former_iters`'s real value
                constexpr bool kShouldOptimize = BLOCK_K / math::constexpr_gcd(BLOCK_K, BLOCK_N) <= 4 and not kMustUseUniformedScaleB;
                constexpr uint32_t kGap = math::constexpr_gcd(BLOCK_K, BLOCK_N) / 8;
                constexpr uint32_t kEnd = kShouldOptimize ? BLOCK_K / 8 : 0;

                // Dispatch `num_former_iters` and launch MMAs
                dispatch_num_former_iters<0, kGap, kEnd>(kShouldOptimize ? num_former_iters : 0, [&](auto _) {
                    #pragma unroll 8
                    for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                        const auto a_desc_base_lo = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16);
                        const auto b_desc_base_lo = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16);

                        // Read B scales
                        float scale_b_0 = ptx::ld_shared(smem_sfb + k_block_idx), scale_b_1;
                        // NOTES: even some blocks do not need to read the second row, but we still load one to align with other blocks
                        if constexpr (not kMustUseUniformedScaleB)
                            scale_b_1 = ptx::ld_shared(smem_sfb + k_block_idx + shape_k_scales);

                        // Wait TMA arrivals
                        full_barriers[stage_idx]->wait(phase);

                        // TODO: remove some useless computation for unaligned Ms
                        #pragma unroll
                        for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                            auto m_offset = local_idx * WAVE_BLOCK_M;

                            // Read A scales
                            // NOTES: all shared memory read must be prior to `warpgroup_arrive` to avoid next scheduled block polluting the results
                            auto scale_a_0 = do_wgmma_store ? ptx::ld_shared(smem_sfa[stage_idx] + r_0 + m_offset) : 0;
                            auto scale_a_1 = do_wgmma_store ? ptx::ld_shared(smem_sfa[stage_idx] + r_1 + m_offset) : 0;

                            // Commit WGMMA instructions
                            #pragma unroll
                            for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
                                ptx::warpgroup_fence_operand(accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
                                a_desc.reg32_[0] = a_desc_base_lo + (m_offset * BLOCK_K + k * WGMMA::K) / 16;
                                b_desc.reg32_[0] = b_desc_base_lo + k * WGMMA::K / 16;
                                WGMMA::wgmma(a_desc, b_desc, accum, k);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
                                ptx::warpgroup_fence_operand(accum[i]);
                            ptx::warpgroup_wait<0>();

                            // Notify barrier arrival at the last warpgroup wave
                            if (local_idx == BLOCK_M / WAVE_BLOCK_M - 1)
                                empty_barrier_arrive();

                            // Skip promotion for the unfilled parts
                            if (not do_wgmma_store)
                                continue;

                            // Promote with scales
                            // NOTES: making it as predicates is very important for performance, comparing to two loops
                            float scale_0_0 = scale_a_0 * scale_b_0, scale_1_0 = scale_a_1 * scale_b_0;
                            float scale_0_1, scale_1_1;
                            if constexpr (not kMustUseUniformedScaleB)
                                scale_0_1 = scale_a_0 * scale_b_1, scale_1_1 = scale_a_1 * scale_b_1;

                            auto shifted_accum = final_accum + WGMMA::kNumAccum * local_idx;
                            #pragma unroll
                            for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                                // NOTES: for unrolled `num_former_iters` cases, we expect the compiler to automatically make it a constant
                                const bool predicate = kMustUseUniformedScaleB or i < num_former_iters;
                                shifted_accum[i * 4 + 0] += (predicate ? scale_0_0 : scale_0_1) * accum[i * 4 + 0];
                                shifted_accum[i * 4 + 1] += (predicate ? scale_0_0 : scale_0_1) * accum[i * 4 + 1];
                                shifted_accum[i * 4 + 2] += (predicate ? scale_1_0 : scale_1_1) * accum[i * 4 + 2];
                                shifted_accum[i * 4 + 3] += (predicate ? scale_1_0 : scale_1_1) * accum[i * 4 + 3];
                            }
                        }
                    }
                });
            } else {
                #pragma unroll
                for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                    full_barriers[stage_idx]->wait(phase);
                    empty_barrier_arrive();
                }
            }

            // TMA checks
            constexpr uint32_t kNumElemBytes = sizeof(nv_bfloat16);
            constexpr uint32_t TMA_D_BLOCK_N = kSwizzleDMode == 0 ? BLOCK_N : (kSwizzleDMode / kNumElemBytes);
            constexpr uint32_t WGMMA_M_PER_WARP = WGMMA::M / 4;
            DG_STATIC_ASSERT(BLOCK_M % 8 == 0, "Invalid swizzling atom");
            DG_STATIC_ASSERT(BLOCK_N % TMA_D_BLOCK_N == 0 and BLOCK_N / TMA_D_BLOCK_N <= 32,
                            "Unaligned TMA store or too many TMA store instructions");
            DG_STATIC_ASSERT(TMA_D_BLOCK_N % 8 == 0, "Invalid TMA block N");

            // Skip WGMMA store for the unfilled parts
            if (not do_wgmma_store)
                continue;

            // Wait last TMA store to be finished
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N)
                cute::tma_store_wait<0>();
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);

            // Write back to shared memory using STSM and issue TMA stores
            DG_STATIC_ASSERT(WGMMA::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");
            #pragma unroll
            for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                auto m_offset = local_idx * WAVE_BLOCK_M;
                auto shifted_accum = final_accum + WGMMA::kNumAccum * local_idx;
                #pragma unroll
                for (auto i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                    // Swizzle or padding into the correct address
                    uint8_t* smem_ptr = nullptr;
                    if constexpr (kSwizzleDMode > 0) {
                        // Calculate the swizzling atom offset and in-atom offset
                        constexpr uint32_t kNumBankGroupBytes = 16;
                        auto atom_offset = i / (TMA_D_BLOCK_N / 8), in_atom_offset = i % (TMA_D_BLOCK_N / 8);

                        // Calculate the index of the bank group to be written in the atom
                        auto bank_group_index = in_atom_offset + lane_idx * (kSwizzleDMode / kNumBankGroupBytes);

                        // Reshape the atom in another view and swizzle
                        //  - original: `(BLOCK_M, kSwizzleDMode / kNumBankGroupBytes)`
                        //  - new: `(BLOCK_M * kSwizzleDMode / kNumBankGroupBytes / 8, 8)`
                        constexpr bool kHasShortcut = (kSwizzleDMode / kNumBankGroupBytes) == 8;
                        auto row = kHasShortcut ? (in_atom_offset / 8 + lane_idx) : (bank_group_index / 8);
                        auto col = kHasShortcut ? (in_atom_offset) : (bank_group_index % 8);
                        col ^= row % (kSwizzleDMode / 16);

                        // Add back into the base pointer
                        // NOTES: think twice before modifying this, as changes may affect the number of instructions
                        smem_ptr = reinterpret_cast<uint8_t*>(smem_d) +                // Base pointer
                            warp_idx * (WGMMA_M_PER_WARP * kSwizzleDMode) +            // Warp offset
                            m_offset * kSwizzleDMode +                                 // Wave offset
                            atom_offset * BLOCK_M * kSwizzleDMode +                    // Swizzle atom offset (constants)
                            row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes; // In-atom offset
                    } else {
                        // No swizzling, just padding
                        smem_ptr = reinterpret_cast<uint8_t*>(smem_d + (m_offset + warp_idx * WGMMA_M_PER_WARP + lane_idx) * BLOCK_N + i * 8);
                    }

                    // NOTES: only 16 lanes' addresses are used
                    ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(
                        __float22bfloat162_rn({shifted_accum[i * 4 + 0], shifted_accum[i * 4 + 1]}),
                        __float22bfloat162_rn({shifted_accum[i * 4 + 2], shifted_accum[i * 4 + 3]}),
                        smem_ptr
                    );
                }
            }
            cute::tma_store_fence();
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);

            // Use TMA store to write back to global memory
            // TODO: compatible with FP32 output
            constexpr bool kWithGroupOffsetD = kGemmType == GemmType::MGroupedMasked;
            DG_STATIC_ASSERT(kNumWGMMAStoreThreads >= BLOCK_N / TMA_D_BLOCK_N, "Too many TMA blocks");
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N) {
                auto in_block_n_offset = threadIdx.x * TMA_D_BLOCK_N;
                auto smem_ptr = smem_d + in_block_n_offset * BLOCK_M;
                auto n_idx = n_block_idx * BLOCK_N + in_block_n_offset;
                auto m_idx = scheduler.get_global_idx<kWithGroupOffsetD>(shape_m, BLOCK_M, m_block_idx);
                if constexpr (kGemmType == GemmType::Batched) {
                    cute::SM90_TMA_STORE_3D::copy(&tensor_map_d, smem_ptr,
                                                  n_idx, m_idx, scheduler.current_group_idx);
                } else {
                    cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_ptr, n_idx, m_idx);
                }
                cute::tma_store_arrive();
            }
            if (threadIdx.x == 0) {
                if (cp_hits != nullptr) atomicAdd(cp_hits + cp_blk, 1u);
                if (cp_stats != nullptr) atomicAdd(cp_stats + 0, 1u);
            }
            __syncwarp();
        }
    }

    // interruptible patch: all threads done -> count finished CTAs; the last one resets the control words for the next launch
    asm volatile("bar.sync 15, %0;" :: "n"(kNumTMAThreads + kNumMathThreads) : "memory");
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(cp_ctl + 2, 1u) + 1u == cp_grid) {
            atomicExch(cp_ctl + 0, 0u);
            atomicExch(cp_ctl + 1, 0u);
            atomicExch(cp_ctl + 3, 0u);
            atomicExch(cp_ctl + 4, 0u);
            __threadfence();
            atomicExch(cp_ctl + 2, 0u);
        }
    }
#else
    // interruptible patch: upstream device assert removed; built for sm_90a only
#endif
}

};  // namespace deep_gemm

#pragma clang diagnostic pop
