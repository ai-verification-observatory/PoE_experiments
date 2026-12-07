# Helper of kronecker_b: the 32B kernel "k32n" (chained wgmma, role split U / V, 3 consumer warpgroups per SM).
#
# Per token X (gate | up, each 160 x 160, rows r, cols c), U = A1 (x) B1, V = A2 (x) B2:
#   U-role SM (S1, S2 + SiLU), one 64-row c' tile per warpgroup (tiles 0, 1, 2; tile 2 has 32 zero padding rows):
#     S1  Q^T = B1^T X^T      A = B1^T tile (smem, 192-row image), B = X (smem, TMA ring of 32-column chunks)   g, u
#     S2  [G^T; U^T] = Q^T A1  A = Q^T (registers, chained from S1: rows interleave g / u of the same c'), B = A1 (smem)
#         H^T = silu(G^T) * U^T -> global, written directly in the swizzled smem image the V role bulk-copies
#   V-role SM (S3, S4), one 64-row r2 tile per warpgroup (tile 2 padded):
#     S3  D3 = A2^T H          A = A2^T tile (registers), B = H^T rows (smem, bulk copy of the U output)
#     S4  Y = D3 B2            A = D3 (registers, chained), B = B2 (smem)          -> FP8 -> global (8-byte stores)
# Column permutations (absorbed into the factor images): H^T and Y are stored with each thread's 40 columns contiguous
# (logical column n = 8 jb + 2 p + e -> physical 40 p + 2 jb + e).
# Synchronisation: U -> V through per-token counters in global memory (each U warpgroup adds 1 after its H^T rows are
# stored; V waits for 3, then resets the counter to 0). U never waits on V (H^T has one buffer per token), so V CTAs
# only ever wait on CTAs with lower block indices. Every wait is bounded (2 s): a timeout sets a bit in *err and all
# later waits of the kernel return at once (wrong output, but no hang and no trap).
import os
from torch.utils.cpp_extension import load_inline
from hidden_kernels import kronecker_b_cuda as KC


def wgmma_fn_x(N, rs):
    # like kronecker_b_cuda.wgmma_fn, but B (and A for SS) given as 32-bit smem address base + offset + 64-bit descriptor
    # high bits (swizzle mode, stride): the descriptor is assembled inside the asm, so only the base registers stay live
    # across an unrolled k-loop (precomputed 64-bit descriptors were hoisted and exhausted the registers)
    nd = N // 2
    dl = ", ".join(f"%{i}" for i in range(nd))
    mk = lambda r, b, o, h: (f'"add.u32 t32, %{b}, %{o};\\n shr.u32 t32, t32, 4;\\n and.b32 t32, t32, 16383;\\n'
                             f' cvt.u64.u32 {r}, t32;\\n or.b64 {r}, {r}, %{h};\\n"')
    if rs:
        al = ", ".join(f"%{nd + i}" for i in range(4)); bb, bo, bh, si = nd + 4, nd + 5, nd + 6, nd + 7
        body = ('"{\\n.reg .pred p;\\n.reg .b32 t32;\\n.reg .b64 bd;\\n"\n' + mk("bd", bb, bo, bh) +
                f'\n"setp.ne.b32 p, %{si}, 0;\\n"\n'
                f'"wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{dl}}}, {{{al}}}, bd, p, 1, 1, 0;\\n}}\\n"')
        ins = '"r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bbase), "r"(boff), "l"(bhi), "r"(scale_d)'
        sig = f"DEVI void wgx_rs_{N}(float* d, const uint32_t* a, uint32_t bbase, uint32_t boff, uint64_t bhi, int scale_d)"
    else:
        ab, ao, ah, bb, bo, bh, si = nd, nd + 1, nd + 2, nd + 3, nd + 4, nd + 5, nd + 6
        body = ('"{\\n.reg .pred p;\\n.reg .b32 t32;\\n.reg .b64 ad, bd;\\n"\n' + mk("ad", ab, ao, ah) + "\n" +
                mk("bd", bb, bo, bh) + f'\n"setp.ne.b32 p, %{si}, 0;\\n"\n'
                f'"wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{dl}}}, ad, bd, p, 1, 1, 0, 0;\\n}}\\n"')
        ins = '"r"(abase), "r"(aoff), "l"(ahi), "r"(bbase), "r"(boff), "l"(bhi), "r"(scale_d)'
        sig = (f"DEVI void wgx_ss_{N}(float* d, uint32_t abase, uint32_t aoff, uint64_t ahi, uint32_t bbase, uint32_t boff, "
               f"uint64_t bhi, int scale_d)")
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return f"{sig} {{\n  asm volatile({body}\n  : {outs}\n  : {ins});\n}}\n"

K32N = r'''
namespace k32n {
constexpr int R = 160, NN = 25600, MATB = NN * 2;          // bytes of one bf16 160 x 160 matrix
constexpr int CH = 10240;                                   // X chunk: 160 rows x 32 columns bf16, SW64
constexpr int NS = 11;                                      // U: X ring slots (10 chunks per token)
constexpr int B1TB = 61440, FIMG = 51200;                   // 192-row / 160-row factor images, K = 160
constexpr int U_OFF_B1T = 0, U_OFF_A1 = B1TB, U_OFF_X = B1TB + FIMG, U_OFF_BAR = U_OFF_X + NS * CH;   // 225280
constexpr int NSV = 3;                                      // V: H^T ring slots (one token each)
constexpr int V_OFF_B2 = 0, V_OFF_H = FIMG, V_OFF_BAR = FIMG + NSV * MATB;                           // 204800
constexpr int OFF_PROF = U_OFF_BAR + 256;                   // PROF builds: u64 counters [3 warpgroups][8]
constexpr int SMEM = U_OFF_BAR + 512 + 1024;
static_assert(V_OFF_BAR <= U_OFF_BAR, "smem layout");
}
DEVI uint64_t n_gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI int n_ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI void n_red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEVI int n_atom_add_smem(int* p, int v) {
  int old; asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(smem_u32(p)), "r"(v) : "memory");
  return old; }
// relaxed counter (slot release): the caller's wgmma reads of the slot completed (wgmma.wait_group) before this
DEVI int n_atom_add_smem_rlx(int* p, int v) {
  int old; asm volatile("atom.relaxed.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(smem_u32(p)), "r"(v) : "memory");
  return old; }
DEVI void n_discard_l2(const void* p) { asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory"); }
DEVI void n_prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory"); }
DEVI void n_fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEVI uint32_t n_mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
// bounded mbarrier wait: after 2 s set *err |= code and abort (all later waits of this thread return at once)
DEVI void n_wait(uint32_t bar, uint32_t parity, int* err, int code, bool& abort) {
  if (abort || n_mbar_try(bar, parity)) return;
  const uint64_t t0 = n_gtimer();
  while (!n_mbar_try(bar, parity))
    if (n_gtimer() - t0 > 2000000000ull) { atomicOr(err, code); abort = true; return; }
}
// bounded spin until *f >= v (cross-CTA): returns at once if this thread aborted or any CTA has set *err
DEVI void n_spin_ge(const int* f, int v, int* err, bool& abort) {
  if (abort || n_ld_acquire(f) >= v) return;
  if (*(volatile int*)err) { abort = true; return; }
  const uint64_t t0 = n_gtimer();
  while (n_ld_acquire(f) < v) {
    if (*(volatile int*)err) { abort = true; return; }
    if (n_gtimer() - t0 > 2000000000ull) { atomicOr(err, 64); abort = true; return; }
  }
}
// K offset of k-step s (16 columns) in a K = 160 image with blocks SW128 (k 0..63), SW128 (64..127), SW64 (128..159)
// of `rows` rows each
DEVI uint32_t n_koff(int s, int rows) { return s < 4 ? 32 * s : s < 8 ? rows * 128 + 32 * (s - 4) : rows * 256 + 32 * (s - 8); }
DEVI uint64_t n_desc(uint32_t a, int s) { return s < 8 ? desc_sw128(a) : desc_sw64(a); }
constexpr uint64_t HI128 = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);   // descriptor high bits: SW128, SBO 1024
constexpr uint64_t HI64 = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);     // SW64, SBO 512
DEVI uint64_t n_hi(int s) { return s < 8 ? HI128 : HI64; }
// row offset (row multiple of 8) in such an image
DEVI uint32_t n_roff(int s, int row) { return s < 8 ? row * 128 : row * 64; }
// byte offset of the 16-byte chunk kc (K positions 8 kc .. 8 kc + 7) of row `row` in a 160-row K = 160 image
DEVI uint32_t n_chunk160(int row, int kc) {
  if (kc < 16) return (kc >> 3) * 20480 + row * 128 + (((kc & 7) ^ (row & 7)) << 4);
  return 40960 + row * 64 + (((kc - 16) ^ ((row >> 1) & 3)) << 4);
}

// PROF builds: per-phase clock64 sums of each warpgroup leader in shared memory (no registers held across phases
// except the last timestamp), flushed to global prof[role][warpgroup][8] at the end
#define NP(i) if (PROF && leader) { const long long now_ = clock64(); \
    atomicAdd(reinterpret_cast<unsigned long long*>(sgen + OFF_PROF) + 8 * w + (i), (unsigned long long)(now_ - tl_)); tl_ = now_; }
#define NP_INIT long long tl_ = 0; \
  if (PROF) { if (threadIdx.x < 24) reinterpret_cast<unsigned long long*>(sgen + OFF_PROF)[threadIdx.x] = 0; tl_ = clock64(); }
#define NP_FLUSH(role, ntok) if (PROF && leader) { \
    for (int i_ = 0; i_ < 7; i_++) atomicAdd((unsigned long long*)prof + (role * 3 + w) * 8 + i_, \
                                            reinterpret_cast<unsigned long long*>(sgen + OFF_PROF)[8 * w + i_]); \
    atomicAdd((unsigned long long*)prof + (role * 3 + w) * 8 + 7, (unsigned long long)(ntok)); }

// ---------------------------------------------------------------- U role ----------------------------------------------
template <int DBG, int PROF>
DEVI void k32n_u(const CUtensorMap* xmap, const uint8_t* __restrict__ xg, const uint8_t* __restrict__ b1t, const uint8_t* __restrict__ a1img,
                 uint8_t* __restrict__ hbuf, int* __restrict__ flags, const int M, const int NU, const int bid,
                 int* __restrict__ err, const uint32_t sbase, uint8_t* sgen, long long* prof) {
  using namespace k32n;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, w = warp >> 2, wi = warp & 3, q = lane >> 2, p = lane & 3;
  const bool leader = (threadIdx.x & 127) == 0;
  bool abort = false;
  NP_INIT
  const uint32_t bar_full = sbase + U_OFF_BAR, bar_f = bar_full + 8 * NS;
  int* cnt = reinterpret_cast<int*>(sgen + U_OFF_BAR + 8 * NS + 16);
  const int K = (M - 1 - bid) / NU + 1;                       // tokens of this CTA (bid < M)
  const int nch = 10 * K;
  auto issue = [&](int g) {                                   // chunk g: token g / 10, j = g % 10 (gate 0..4, up 5..9)
    const int k = g / 10, j = g - 10 * k, t = bid + k * NU, s = g % NS;
    mbar_expect_tx(bar_full + 8 * s, CH);
    tma_load_2d(xmap, bar_full + 8 * s, sbase + U_OFF_X + s * CH, 32 * (j % 5), t * 320 + (j / 5) * 160);
  };
  if (threadIdx.x == 0) {
    if (K > 1) n_prefetch_l2(xg + (size_t)(bid + NU) * 4 * MATB / 2, 2 * MATB);
    for (int s = 0; s < NS; s++) { mbar_init(bar_full + 8 * s, 1); cnt[s] = 0; }
    mbar_init(bar_f, 1); mbar_init(bar_f + 8, 1);
    fence_barrier_init();
    mbar_expect_tx(bar_f, B1TB); bulk_load(sbase + U_OFF_B1T, b1t, B1TB, bar_f);
    for (int g = 0; g < NS && g < nch; g++) issue(g);
    mbar_expect_tx(bar_f + 8, FIMG); bulk_load(sbase + U_OFF_A1, a1img, FIMG, bar_f + 8);
  }
  __syncthreads();
  // chunks g0 .. g0 + 4 are no longer read by this warpgroup; the third warpgroup to release a slot refills it
  auto release = [&](int g0) {
    if (leader) {
      #pragma unroll 1
      for (int g = g0; g < g0 + 5; g++) {
        const int s = g % NS;
        if (n_atom_add_smem_rlx(&cnt[s], 1) % 3 == 2 && g + NS < nch) issue(g + NS);
      }
    }
  };
  n_wait(bar_f, 0, err, 1, abort);
  // token t's H^T rows of this warpgroup are published (fence + release-add) by the leader only after the next token's
  // first MMA group is issued, so that the fence's wait for the stores overlaps tensor work
  int pend = -1;
  #pragma unroll 1
  for (int k = 0; k < K; k++) {
    const int t = bid + k * NU;
    if (threadIdx.x == 0 && k + 2 < K) n_prefetch_l2(xg + (size_t)(t + 2 * NU) * 2 * MATB, 2 * MATB);   // X two tokens ahead
    uint32_t qab[2][40];                                      // S2 A fragments of tiles alpha / beta (contiguous quads)
    #pragma unroll
    for (int ten = 0; ten < 2; ten++) {                       // S1 gate, then S1 up (one 80-register accumulator)
      const int g0 = 10 * k + 5 * ten;
      #pragma unroll 1
      for (int j = 0; j < 5; j++) n_wait(bar_full + 8 * ((g0 + j) % NS), ((g0 + j) / NS) & 1, err, 2, abort);
      NP(0)
      const uint32_t aw = opaque(sbase + U_OFF_B1T + 8192 * w), aw64 = opaque(sbase + U_OFF_B1T + 4096 * w);
      const uint32_t xs = opaque(sbase + U_OFF_X);
      // S1 in two N halves (r 80 nh .. 80 nh + 79 = S2 k-steps 5 nh .. 5 nh + 4): 40-register accumulators
      #pragma unroll
      for (int nh = 0; nh < 2; nh++) {
        float acc[40];
        wg_fence();
        #pragma unroll
        for (int st = 0; st < 10; st++) {
          const uint32_t slot = xs + ((g0 + st / 2) % NS) * CH;
          wgx_ss_80(acc, st < 8 ? aw : aw64, n_koff(st, 192), n_hi(st), slot, 5120 * nh + 32 * (st & 1), HI64, st);
        }
        wg_commit();
        if (ten == 0 && nh == 0 && pend >= 0) {
          if (leader) { __threadfence(); n_red_release_add(flags + pend, 1); }
          pend = -1;
        }
        wg_wait<0>(); fence_f<40>(acc);
        NP(1)
        // acc rows q / q + 8 = c' and c' + 8 (tiles alpha / beta), cols r = 80 nh + 16 sl + {2p, 2p + 8} + e; S2 k-step
        // quad of tile ab: {gate row, up row, gate row (k + 8), up row (k + 8)}
        #pragma unroll
        for (int sl = 0; sl < 5; sl++)
          #pragma unroll
          for (int ab = 0; ab < 2; ab++) {
            const int st = 5 * nh + sl;
            qab[ab][4 * st + ten] = pack_bf16(acc[8 * sl + 2 * ab], acc[8 * sl + 2 * ab + 1]);
            qab[ab][4 * st + 2 + ten] = pack_bf16(acc[8 * sl + 4 + 2 * ab], acc[8 * sl + 4 + 2 * ab + 1]);
          }
      }
      NP(2)
      release(g0);
      NP(3)
    }

    if (k == 0) n_wait(bar_f + 8, 0, err, 1, abort);
    // S2: tile alpha (rows q: gate of c' = 64w + 16wi + q, rows q + 8: up of the same c'), tile beta (c' + 8)
    #pragma unroll
    for (int ab = 0; ab < 2; ab++) {
      const uint32_t* qa = qab[ab];
      uint32_t hw[20];
      #pragma unroll
      for (int h = 0; h < 4; h++) {                           // N quarters (r' 40 h .. 40 h + 39): 20 accumulators
        const uint32_t a1s = opaque(sbase + U_OFF_A1);
        float d[20];
        wg_fence();
        #pragma unroll
        for (int st = 0; st < 10; st++) wgx_rs_40(d, &qa[4 * st], a1s, n_koff(st, 160) + n_roff(st, 40 * h), n_hi(st), st);
        wg_commit(); wg_wait<0>(); fence_f<20>(d);
        NP(4)
        #pragma unroll
        for (int jb = 0; jb < 5; jb++)
          hw[5 * h + jb] = pack_bf16(silu_mul(d[4 * jb], d[4 * jb + 2]), silu_mul(d[4 * jb + 1], d[4 * jb + 3]));
        NP(5)
      }
      const int cp = 64 * w + 16 * wi + q + 8 * ab;          // H^T row; physical columns 40 p .. 40 p + 39
      if (cp < R) {
        uint8_t* base = hbuf + (size_t)t * MATB;
        #pragma unroll
        for (int x = 0; x < 5; x++) {
          uint4* dst = reinterpret_cast<uint4*>(base + n_chunk160(cp, 5 * p + x));
          if (!DBG || gchk(dst, 16, hbuf, hbuf + (size_t)M * MATB, err, 16))
            *dst = make_uint4(hw[4 * x], hw[4 * x + 1], hw[4 * x + 2], hw[4 * x + 3]);
        }
      }
      NP(6)
    }
    named_bar_sync(1 + w, 128);                               // this warpgroup's H^T rows of token t are stored
    pend = t;
    NP(6)
  }
  if (leader && pend >= 0) { __threadfence(); n_red_release_add(flags + pend, 1); }
  NP_FLUSH(0, K)
}

// ---------------------------------------------------------------- V role ----------------------------------------------
template <int DBG, int PROF>
DEVI void k32n_v(const uint4* __restrict__ a2frag, const uint8_t* __restrict__ b2img, uint8_t* __restrict__ hbuf,
                 int* __restrict__ flags, uint8_t* __restrict__ out, const float* __restrict__ sp, const int M, const int NV,
                 const int vid, int* __restrict__ err, const uint32_t sbase, uint8_t* sgen, long long* prof) {
  using namespace k32n;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, w = warp >> 2, wi = warp & 3, q = lane >> 2, p = lane & 3;
  const bool leader = (threadIdx.x & 127) == 0;
  bool abort = false;
  NP_INIT
  const uint32_t bar_full = sbase + V_OFF_BAR, bar_f = bar_full + 8 * NSV;
  int* cnt = reinterpret_cast<int*>(sgen + V_OFF_BAR + 8 * NSV + 8);
  const int KV = (M - 1 - vid) / NV + 1;                      // tokens of this CTA (vid < M)
  auto issue = [&](int k) {                                   // H^T of token vid + k NV -> slot k % NSV
    const int t = vid + k * NV, s = k % NSV;
    n_spin_ge(flags + t, 3, err, abort);
    n_fence_proxy_async_global();
    const uint8_t* src = hbuf + (size_t)t * MATB;
    if (DBG && !gchk(src, MATB, hbuf, hbuf + (size_t)M * MATB, err, 8)) src = hbuf;
    mbar_expect_tx(bar_full + 8 * s, MATB);
    bulk_load(sbase + V_OFF_H + s * MATB, src, MATB, bar_full + 8 * s);
  };
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSV; s++) { mbar_init(bar_full + 8 * s, 1); cnt[s] = 0; }
    mbar_init(bar_f, 1);
    fence_barrier_init();
    mbar_expect_tx(bar_f, FIMG); bulk_load(sbase + V_OFF_B2, b2img, FIMG, bar_f);
  }
  __syncthreads();
  if (threadIdx.x == 0) for (int k = 0; k < NSV && k < KV; k++) issue(k);
  uint32_t a2f[40];
  #pragma unroll
  for (int s = 0; s < 10; s++) {
    const int idx = ((w * 4 + wi) * 10 + s) * 32 + lane;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (!DBG || gchk(a2frag + idx, 16, a2frag, a2frag + 3 * 4 * 10 * 32, err, 1)) v = a2frag[idx];
    a2f[4 * s] = v.x; a2f[4 * s + 1] = v.y; a2f[4 * s + 2] = v.z; a2f[4 * s + 3] = v.w;
  }
  const float inv_s = 1.f / sp[0];
  n_wait(bar_f, 0, err, 1, abort);
  #pragma unroll 1
  for (int k = 0; k < KV; k++) {
    const int t = vid + k * NV, s = k % NSV;
    n_wait(bar_full + 8 * s, (k / NSV) & 1, err, 2, abort);
    NP(0)
    // S3: D3 rows r2 (tile w), cols c'
    uint32_t df[40];
    {
      const uint32_t hs = opaque(sbase + V_OFF_H + s * MATB);
      float d[80];
      wg_fence();
      #pragma unroll
      for (int st = 0; st < 10; st++) wgx_rs_160(d, &a2f[4 * st], hs, n_koff(st, 160), n_hi(st), st);
      wg_commit(); wg_wait<0>(); fence_f<80>(d); fence_u<40>(a2f);
      NP(1)
      // release the slot: the third warpgroup resets the token's counter, drops its H^T lines from L2, refills the slot
      if (wi == 0) {
        int last = 0;
        if (lane == 0) last = n_atom_add_smem(&cnt[s], 1) % 3 == 2;
        last = __shfl_sync(0xffffffffu, last, 0);
        if (last) {
          for (int i = lane; i < MATB / 128; i += 32) n_discard_l2(hbuf + (size_t)t * MATB + i * 128);
          if (lane == 0) { flags[t] = 0; if (k + NSV < KV) issue(k + NSV); }
          __syncwarp();
        }
      }
      NP(2)
      #pragma unroll
      for (int i = 0; i < 40; i++) df[i] = pack_bf16(d[2 * i], d[2 * i + 1]);
      NP(3)
    }
    // S4 in two N halves: Y rows r2, cols n -> physical c3 = 40 p + 2 (10 h + jb) + e
    uint32_t ob[2][10];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t b2s = opaque(sbase + V_OFF_B2);
      float y[40];
      wg_fence();
      #pragma unroll
      for (int st = 0; st < 10; st++) wgx_rs_80(y, &df[4 * st], b2s, n_koff(st, 160) + n_roff(st, 80 * h), n_hi(st), st);
      wg_commit(); wg_wait<0>(); fence_f<40>(y);
      NP(4)
      #pragma unroll
      for (int jb = 0; jb < 10; jb += 2)
        #pragma unroll
        for (int hh = 0; hh < 2; hh++)
          ob[hh][5 * h + jb / 2] = (uint32_t)pack_fp8(y[4 * jb + 2 * hh] * inv_s, y[4 * jb + 2 * hh + 1] * inv_s) |
                                   ((uint32_t)pack_fp8(y[4 * jb + 4 + 2 * hh] * inv_s, y[4 * jb + 4 + 2 * hh + 1] * inv_s) << 16);
    }
    fence_u<40>(df);
    #pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int r2 = 64 * w + 16 * wi + q + 8 * hh;
      if (r2 < R) {
        uint2* dst = reinterpret_cast<uint2*>(out + (size_t)t * NN + r2 * R + 40 * p);
        #pragma unroll
        for (int x = 0; x < 5; x++)
          if (!DBG || gchk(dst + x, 8, out, out + (size_t)M * NN, err, 32)) dst[x] = make_uint2(ob[hh][2 * x], ob[hh][2 * x + 1]);
      }
    }
    NP(5)
  }
  NP_FLUSH(1, KV)
}

template <int DBG, int PROF>
__global__ void __launch_bounds__(384, 1)
k32n_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ gu, const uint8_t* __restrict__ b1t, const uint8_t* __restrict__ a1img,
            const uint4* __restrict__ a2frag, const uint8_t* __restrict__ b2img, uint8_t* __restrict__ hbuf,
            int* __restrict__ flags, uint8_t* __restrict__ out, const float* __restrict__ sp, int M, int NU, int NV,
            int* __restrict__ err, long long* prof) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* sgen = smem_raw + (sbase - smem_u32(smem_raw));
#ifndef K32N_ROLES
#define K32N_ROLES 3
#endif
#if K32N_ROLES & 1
  if ((int)blockIdx.x < NU) k32n_u<DBG, PROF>(&xmap, gu, b1t, a1img, hbuf, flags, M, NU, blockIdx.x, err, sbase, sgen, prof);
#endif
#if K32N_ROLES & 2
  if ((int)blockIdx.x >= NU) k32n_v<DBG, PROF>(a2frag, b2img, hbuf, flags, out, sp, M, NV, blockIdx.x - NU, err, sbase, sgen, prof);
#endif
}

void k32n_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor hbuf, torch::Tensor flags,
              torch::Tensor b1t, torch::Tensor a1img, torch::Tensor a2frag, torch::Tensor b2img, int64_t nu_max,
              int64_t nv_max, torch::Tensor err, bool dbg, torch::Tensor prof) {
  using namespace k32n;
  const bool prf = prof.numel() >= 48 && !dbg;
  const int64_t M = h8.size(0);
  TORCH_CHECK(M >= 1 && M <= (1 << 22), "kronecker_b k32n: bad M");
  TORCH_CHECK(gu.is_cuda() && gu.is_contiguous() && gu.scalar_type() == torch::kBFloat16 && gu.dim() == 2 &&
              gu.size(0) == M && gu.size(1) == 2 * NN, "kronecker_b k32n: gu must be M x 51200 bf16 contiguous");
  TORCH_CHECK(h8.is_cuda() && h8.is_contiguous() && h8.dim() == 2 && h8.size(1) == NN && h8.element_size() == 1, "kronecker_b k32n: h8");
  TORCH_CHECK(s.numel() == 1 && s.scalar_type() == torch::kFloat32, "kronecker_b k32n: s");
  TORCH_CHECK(err.numel() >= 1 && err.scalar_type() == torch::kInt32, "kronecker_b k32n: err");
  TORCH_CHECK(flags.numel() >= M && flags.scalar_type() == torch::kInt32 && flags.is_contiguous(), "kronecker_b k32n: flags");
  TORCH_CHECK(hbuf.numel() >= M * MATB && hbuf.is_contiguous(), "kronecker_b k32n: hbuf too small");
  TORCH_CHECK(b1t.numel() == B1TB && a1img.numel() == FIMG && b2img.numel() == FIMG &&
              a2frag.numel() * a2frag.element_size() == 3 * 4 * 10 * 32 * 16, "kronecker_b k32n: factor images");
  for (auto* t : {&gu, &h8, &hbuf, &b1t, &a1img, &a2frag, &b2img, &flags, &err})
    TORCH_CHECK(t->is_cuda() && ((uintptr_t)t->data_ptr() % 16) == 0, "kronecker_b k32n: buffer not 16-byte aligned / not on GPU");
  static bool attr = false;
  if (!attr) {
    for (auto f : {k32n_kernel<0, 0>, k32n_kernel<1, 0>, k32n_kernel<0, 1>})
      TORCH_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess, "smem attr");
    attr = true;
  }
  CUtensorMap xmap;
  make_map_2d(&xmap, gu.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, R, (uint64_t)M * 2 * R, 32, R, CU_TENSOR_MAP_SWIZZLE_64B);
  const int nu = (int)std::min<int64_t>(nu_max, M), nv = (int)std::min<int64_t>(nv_max, M);
  TORCH_CHECK(nu >= 1 && nv >= 1, "kronecker_b k32n: nu / nv");
  (dbg ? k32n_kernel<1, 0> : prf ? k32n_kernel<0, 1> : k32n_kernel<0, 0>)<<<nu + nv, 384, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      xmap, (const uint8_t*)gu.data_ptr(), (const uint8_t*)b1t.data_ptr(), (const uint8_t*)a1img.data_ptr(), (const uint4*)a2frag.data_ptr(),
      (const uint8_t*)b2img.data_ptr(), (uint8_t*)hbuf.data_ptr(), flags.data_ptr<int>(), (uint8_t*)h8.data_ptr(),
      s.data_ptr<float>(), (int)M, nu, nv, err.data_ptr<int>(), prf ? (long long*)prof.data_ptr() : nullptr);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "kronecker_b k32n: launch failed");
}
std::vector<int64_t> k32n_attrs() {
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, k32n_kernel<0, 0>);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, a.maxThreadsPerBlock};
}
'''

CPP = r'''
#include <torch/extension.h>
void k32n_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor hbuf, torch::Tensor flags,
              torch::Tensor b1t, torch::Tensor a1img, torch::Tensor a2frag, torch::Tensor b2img, int64_t nu_max,
              int64_t nv_max, torch::Tensor err, bool dbg, torch::Tensor prof);
std::vector<int64_t> k32n_attrs();
'''


def source():
    return KC.COMMON + "".join(wgmma_fn_x(N, rs) for N, rs in ((80, False), (160, True), (80, True), (40, True))) + K32N


def build(verbose=False, silu=None):
    # silu (or env KB_SILU, as kronecker_b_cuda.build): 0 = ex2.approx + Newton (FP32 accurate, default), 1 = tanh.approx
    silu = int(os.environ.get("KB_SILU", "0")) if silu is None else silu
    assert silu in (0, 1)
    name = f"kronecker_b_k32n_v4_s{silu}"
    bdir = f"{KC.BUILD}/{name}"
    os.makedirs(bdir, exist_ok=True)
    return load_inline(name, cpp_sources=CPP, cuda_sources=source(), functions=["k32n_run", "k32n_attrs"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                                          "-Xptxas=-v", f"-DKB_SILU={silu}"],
                       build_directory=bdir, verbose=verbose)
