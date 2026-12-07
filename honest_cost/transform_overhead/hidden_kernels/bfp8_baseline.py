# The block-scaled FP8 baseline kernel between the two MLP GEMMs (README.md), no transform (U = V = I):
# h = silu(gate) * up (FP32, baseline v2's ex2.approx + rcp.approx SiLU), then the 1 x 128 dynamic quantisation of
# common_bfp8.py into h8 (M x n e4m3) and hs (FP32, token-major, element (t, g) at g * hs.stride(1) + t).
# Every transform module is timed against the fastest correct RELEASED variant (bfp8_baseline_release.py) in the same
# job. Released variants are frozen: each lives in its own host file (bfp8_baseline_rK.py) and kernel file
# (bfp8_baseline_kK.cu) that are not edited after release; improvements are new variants.
#   k1: port of the per-tensor v2 kernel (baseline_kernel.cu): one warp tile per warp, row-major tiles, 16-byte loads
#       (prefill) / 8-byte loads (decode), per-group amax by xor shuffles, the group's first lane stores the scale.
#   k2a / k2b / k2c: decode-oriented (bfp8_baseline_k2.cu): one warp per 128-group (8-byte loads), amax by one
#       redux.sync.max.u32; k2a = k1's decode CTA layout with direct scale stores; k2b / k2c = CTAs of up to 8 / 4 rows
#       with the scales staged in shared memory and stored as runs of consecutive tokens.
#   k3_tTvV: k1's row-major warp tiles with VEC = V (8: 16-byte loads; 16: two 16-byte loads) at every M, T threads per
#       CTA, scale = max(amax, 1e-10) * (1/448) in every lane (bfp8_baseline_k3.cu).
#   k4_cI: k3's computation on a lean 2-D grid with RP rows per warp (vector scale stores of RP consecutive tokens), grid
#       order and NT tiles per warp as knobs (bfp8_baseline_k4.cu; configuration table in bfp8_baseline_r4.py).
#   k5_X: k3's VEC-8 tiles in a persistent grid-stride loop with register prefetch (bfp8_baseline_k5.cu / _r5.py).
#   k6_dI: DIAGNOSTICS (never released): k4_c2 plus one extra cost each, correct output (bfp8_baseline_k6.cu).
#   k7_cI: k4's computation with NV coalesced 512-column chunks per warp (8 NV elements per lane: per-tile overhead
#       amortised), WPB warps per CTA, grid order ORD (bfp8_baseline_k7.cu; configuration table in bfp8_baseline_r7.py).
#   k8_cI: k4's VEC-8 layouts with the per-tile instruction overhead trimmed (32-bit offsets with host-checked ranges)
#       (bfp8_baseline_k8.cu; configuration table in bfp8_baseline_r8.py).
#   k9_cI: k8's two-row (RP = 2) warps without branches: clamped-row loads, per-lane scale stores (bfp8_baseline_k9.cu).
#   k10_cI: k8 / k9 layouts with a two-stage radix-4 amax reduction (bfp8_baseline_k10.cu).
#   k11_cI: small-M latency kernel: one warp per (row, 128-group), 4 elements per lane, two-stage reduction (k11.cu).
#   auto (the default dispatch, first in VARIANTS): per model (n) and M the released configuration that was fastest in
#       the release benches (tags k8_rel, k9_rel, k10_rel; notes 13:33-13:45 UTC); host-side choice from h8.shape, no
#       device code of its own. Not itself released: the benches already take the per-cell minimum of RELEASED.
from hidden_kernels import bfp8_baseline_r1 as R1
from hidden_kernels import bfp8_baseline_r2 as R2
from hidden_kernels import bfp8_baseline_r3 as R3
from hidden_kernels import bfp8_baseline_r4 as R4
from hidden_kernels import bfp8_baseline_r5 as R5
from hidden_kernels import bfp8_baseline_r6 as R6
from hidden_kernels import bfp8_baseline_r7 as R7
from hidden_kernels import bfp8_baseline_r8 as R8
from hidden_kernels import bfp8_baseline_r9 as R9
from hidden_kernels import bfp8_baseline_r10 as R10
from hidden_kernels import bfp8_baseline_r11 as R11

_IMPL = {"k1": R1, "k2a": R2.Variant("k2a"), "k2b": R2.Variant("k2b"), "k2c": R2.Variant("k2c"),
         **{v: R3.Variant(v) for v in R3.CFG}, **{v: R4.Variant(v) for v in R4.VARIANTS},
         **{v: R5.Variant(v) for v in R5.CFG}, **{v: R6.Variant(v) for v in R6.VARIANTS},
         **{v: R7.Variant(v) for v in R7.VARIANTS},
         **{v: R8.Variant(v) for v in R8.VARIANTS},
         **{v: R9.Variant(v) for v in R9.VARIANTS},
         **{v: R10.Variant(v) for v in R10.VARIANTS},
         **{v: R11.Variant(v) for v in R11.VARIANTS}}
# auto: (largest M, variant) per model, first match wins; n = 12288 (8B), 25600 (32B), any other n uses the 8B table
_AUTO = {12288: [(2, "k10_c0"), (4, "k10_c0"), (48, "k10_c3"), (1023, "k10_c2"), (None, "k8_c0")],
         25600: [(2, "k10_c0"), (24, "k10_c3"), (48, "k10_c2"), (96, "k8_c0"), (192, "k10_c2"), (1023, "k9_c0"),
                 (None, "k8_c0")]}

def auto_variant(n, M):
    for m_max, v in _AUTO.get(n, _AUTO[12288]):
        if m_max is None or M <= m_max: return v

class _Auto:
    def ext(self):
        for v in {v for t in _AUTO.values() for _, v in t}: _IMPL[v].ext()
    def run(self, gu, h8, hs):
        _IMPL[auto_variant(h8.shape[1], h8.shape[0])].run(gu, h8, hs)

_IMPL = {"auto": _Auto(), **_IMPL}
VARIANTS = list(_IMPL)

def setup(key, variant):
    assert variant in _IMPL, variant
    impl = _IMPL[variant]; impl.ext()
    return dict(U=("identity",), V=("identity",), per_token=False, impl=impl)

def run(st, gu, h8, hs):
    st["impl"].run(gu, h8, hs)
