# Block-diagonal Haar hidden-side transform in BLOCK-SCALED FP8 (bfp8_blockhaar_a; README.md): U = blockdiag(B1),
# V = blockdiag(B2), B1 = haar(b, 10 + b), B2 = haar(b, 20 + b). Port of blockhaar_a (per-tensor FP8) with the output
# stage changed to Qwen's 1 x 128 format: per token and 128-channel group g, s = max(amax |y|, 1e-10) / 448,
# h8 = fp8(y * 448 / max(amax, 1e-10)), hs[t, g] at hs.data_ptr() + g * ld + t (ld = hs.stride(1), read from the tensor).
# Every (token, block) pair is one row of a GEMM (M*n/b) x b x b; row (t, j) of gate starts at gu[t, j*b], of up at
# gu[t, n + j*b], of the output at h8[t, j*b]. The kernels address these rows through TMA tensor maps over the 4-D view
# (b, n/b, gate|up, M) of gu and the 3-D view (b, n/b, M) of h8, with boxes of R_box rows of T_box tokens.
# A 128-channel group is 128/b consecutive rows of one token (b < 128: R_box is a multiple of 128/b so that tiles hold
# whole groups) or 128 consecutive columns of one row (b >= 128).
# Every factor is applied as a dense BF16 b x b matmul with FP32 accumulation (tensor cores): c = b, as declared.
# SiLU: g / (1 + exp(-g)) in FP32 with ex2.approx + div.approx (__expf / __fdividef) on every path, as baseline v2.
#   b <= 128   kernel A (bfp8_blockhaar_a_cuda): fused, persistent, B1^T and B2^T resident in SMEM, TMA producer, 2 consumer
#              warpgroups (wgmma), H in registers as the A operand of the V GEMM, group amax by quad / row shuffles, FP8 via
#              TMA store, scales staged in smem and written after the WG barrier by consecutive threads for consecutive
#              tokens of one group (v16). b = 32: kE (mma.sync, registers only, no smem) at every M (32B; 8B: M <= 2048,
#              kernel A (1, 4, 2 CTAs / SM) above), or kE2 (persistent kE with next-tile prefetch and 16-byte loads, K order
#              of the first GEMM permuted). 8B prefill (M >= tbm = 2048): kernel A tiles of tb = 8 tokens (one 32-byte hs
#              sector per group); 8B b64: kernel A (1, 4, 2 CTAs / SM) at every M (v17 = t13 / t14).
#   b = 256    M >= KF_MIN_M: kernel F (bfp8_blockhaar_a_kf): one fused persistent kernel, B1 resident, X streamed once,
#              B2 once per 128-row tile; each Y half (128 columns) of a row is one group.
#              2 <= M < KF_MIN_M: B-stationary split: K1 (B1 slice resident) -> H BF16 scratch, K2 (B2 128-column slice
#              resident = one group per row) -> FP8 + scales.
#   b >= 512   split GEMMs: K1 dual GEMM -> H BF16; K2 GEMM (128 x 256 tiles = 2 groups per row) -> FP8 + scales.
#              (b = 512 small M uses the B-stationary split.)
#   b >= 256, M = 1: kD (mma.sync, K split over 8 warps) -> H; kDq: 16 output columns per CTA, clusters of 8 CTAs share
#              the per-row partial amax of their 128-column group through distributed shared memory.
#   b = 64 / 128 / 256, M <= kn: kN (decode_n): one launch, one CTA per TPC 16-row tiles, the b columns of both GEMMs split
#              over b / 32 warps (full K per warp, mma.sync), H exchanged through smem (BF16), group amax across warps through
#              smem; GEMM1 16-byte loads in the permuted K order (B1 fragments from B1^T[:, P]). Checked first.
#   b = 32 / 64, M <= e3: kE3 (decode_small3): kE with 16-byte gate/up loads (permuted K order of GEMM1, as kE2), TPW tiles per
#              warp (b = 32: B fragments loaded once per warp), WPC warps per CTA, not persistent.
#   b >= 256, M <= d2 (per model, _D2CFG; checked before kD / slice / split): kD2 / kDq2 (decode v2): kD / kDq with b a template parameter (unrolled K, loads hoisted), 16-byte
#              loads in a permuted K order (B1 and B2 fragments permuted to match), tile 16 MR rows x 16 NC columns per CTA
#              (K1 config NC = 0: 8 columns), NW warps splitting K; the group amax crosses a cluster of 8 / NC CTAs (none for
#              NC = 8). kDq2 loads its B2 fragments first, then executes the PDL wait (data-dependent on them), then loads H.
# H (b >= 256) goes through a BF16 scratch buffer kept per M in the setup dict (re-written by every call).
# Option pdl (b >= 256, default on; t7): K2 (kDq2 / slice / split K2) is launched with programmatic dependent launch: K1 executes
# griddepcontrol.launch_dependents at entry, K2 executes griddepcontrol.wait before its first read of H (kS: after loading its
# resident B2 slice), so K2's launch and prologue overlap K1; the next call's K1 is a normal launch (waits for K2).
# Not for the kDq2 2x2x8 tile (option pdl22, default off: +1.7 us at 8B b1024 M = 8).
# Variants: VARIANTS (the six block sizes, default dispatch). Tuning variants (not in VARIANTS) append "@key=value"
# overrides of the dispatch parameters (see _OPTS), e.g. "b32@ke=0" or "b64@a_small=2x4"; they run the same kernels
# through run(), so bring-up covers them as variants of their own.
import torch
from hidden_kernels import common as C
from hidden_kernels import bfp8_blockhaar_a_cuda as K
from hidden_kernels import bfp8_blockhaar_a_kf as KF

VARIANTS = ["b32", "b64", "b128", "b256", "b512", "b1024"]

# default dispatch parameters per b (see run()); "e2": kE2 up to this M (b = 32; "ecps": its CTAs per SM, 0 = occupancy),
# "ke": kE up to this M (b <= 64), "a_small"/"a_large": kernel A
# (sub, stages[, CTAs per SM]) for M <= a_split / above, "kf": kernel F from this M on (b = 256), "dec": kD/kDq up to this M (b >= 256),
# "slice": B-stationary split up to this M (b = 512), "mr": kD rows per CTA / 16
_DEFAULTS = {
    32: dict(e3=0, tpw=1, wpc=4, e2=0, ecps=0, ke=1 << 30, a_small=(1, 6), a_large=(1, 6), a_split=512),
    64: dict(e3=0, tpw=1, wpc=4, kn=0, tpc=4, cpb=2, ke=0, a_small=(1, 4, 2), a_large=(2, 4), a_split=2048),
    128: dict(kn=0, tpc=2, cpb=4, ke=0, a_small=(1, 4), a_large=(1, 4), a_split=512),
    256: dict(kn=0, tpc=1, cpb=4, kf=256, dec=1, mr=1, pdl=1, pdl22=0, sw=128, sw64m=16),
    512: dict(dec=1, slice=512, mr=1, pdl=1, pdl22=0, sw=128, sw64m=16),
    1024: dict(dec=1, mr=1, pdl=1, pdl22=0, sw=64, slice=0, s2=2),   # slice: per model below (t11)
}
# kD2 / kDq2 tile per model and M (b >= 256): list of (M_max, (MR, NC, NW) of K1, (MR, NC, NW) of K2), used for M <= the
# last M_max (the default "d2"); "k1" / "k2" / "d2" override. From tune t4 (09:38): kD2 wins only at small row counts.
_D1 = ((1, 1, 8), (1, 1, 8)); _D22 = ((2, 2, 8), (2, 2, 8))
_D2CFG = {("8B", 256): [(1,) + _D1], ("8B", 512): [(1,) + _D1], ("8B", 1024): [(1,) + _D1],   # t8: 8B b256 / b512 slice from M = 2
          ("32B", 256): [(1,) + _D1], ("32B", 512): [(1,) + _D1], ("32B", 1024): [(1,) + _D1]}  # t11: b1024 slice from M = 2
_SLICE1024 = {"8B": 64, "32B": 32}      # t11: b1024 slice path (K1 kS 64-col, K2 kS streamed) for 2 <= M <= this (rows <= 800)
# v17: per-model overrides of _DEFAULTS (tune t13 / t14, 8B prefill; 32B within noise, unchanged). tb = kernel A tiles of tb
# tokens for M >= tbm (only M = 2048 / 8192 were timed with tb, so decode keeps pick_box). 8B b32: kE up to 2048, kernel A
# (1, 4, OCC 2) + tb 8 above; 8B b64: kernel A (1, 4, OCC 2) at every M + tb 8 for prefill; 8B b128: tb 8 for prefill.
_MODEL_OVR = {("8B", 32): dict(ke=2048, a_split=0, a_large=(1, 4, 2), tb=8, tbm=2048),
              ("8B", 64): dict(a_large=(1, 4, 2), tb=8, tbm=2048),
              ("8B", 128): dict(tb=8, tbm=2048)}
_D2CFG_V13 = {("8B", 1024): [(1,) + _D1, (16,) + _D22], ("32B", 1024): [(1,) + _D1, (8,) + _D22]}   # option v13=1
_OPTS = {"tb": int, "tbm": int, "e2": int, "ecps": int, "ke": int, "d2": int, "kn": int, "tpc": int, "cpb": int, "e3": int, "tpw": int, "wpc": int, "pdl": int,
         "pdl22": int, "sw": int, "s2": int, "sw64m": int, "v13": int,
         "k1": lambda v: tuple(int(x) for x in v.split("x")), "k2": lambda v: tuple(int(x) for x in v.split("x")), "a_split": int, "kf": int, "dec": int, "slice": int, "mr": int,
         "a_small": lambda v: tuple(int(x) for x in v.split("x")), "a_large": lambda v: tuple(int(x) for x in v.split("x"))}
# tuning variants (not in VARIANTS; each brought up as a variant of its own before it is timed)
# kernel A configs (sub, stages, OCC) instantiated: OCC 1: b32 (1,6) (2,6) (4,4); b64 (1,6) (2,4); b128 (1,4).
# OCC >= 2 (288 threads, one producer warp): b32 (1,6,2) (2,4,2) (1,4,2) (1,4,3) (1,6,3); b64 (1,4,2).
TUNE_VARIANTS = ["b32@e2=100000000", "b32@e2=100000000@ecps=4", "b32@e2=100000000@ecps=2", "b64@a_split=512"]
# kN configs instantiated (b, TPC, CPB): (64, 4, 2) (64, 2, 2) (128, 2, 4) (128, 2, 2) (128, 1, 4) (256, 1, 4)
TUNE_N = ["b64@kn=300", "b64@kn=300@tpc=2", "b128@kn=300", "b128@kn=300@cpb=2", "b128@kn=300@tpc=1", "b256@kn=300"]
# kE3 configs instantiated (b, TPW, WPC): (32, 1, 4) (32, 2, 4) (32, 1, 8) (32, 2, 8) (64, 1, 4) (64, 2, 4)
TUNE_PDL = ["b256@pdl=0", "b512@pdl=0", "b1024@pdl=0"]       # K2 launched without programmatic dependent launch (v9 default)
# path choices re-timed with PDL (t8): b256 / b512 slice from M = 2 (d2 = 1), b256 slice at M = 256 (kf = 512), b1024 split
# from M = 2 (d2 = 1), b1024 with PDL on the 2x2x8 tile
TUNE_P2 = ["b256@d2=1", "b256@kf=512", "b512@d2=1", "b1024@d2=1", "b1024@pdl22=1"]
# kernel S with 64-column B1 slices (sw = 64; b = 1024 K1 in the slice path, K2 = split kG (s2 = 0), kDq2 (s2 = 1, tile k2) or
# kS with streamed B2 chunks (s2 = 2))
TUNE_S64 = ["b1024@slice=300@d2=0", "b1024@slice=300@d2=0@s2=1", "b1024@slice=300@d2=0@s2=1@k2=1x1x8", "b512@sw=64@d2=0",
            "b256@sw=64"]
TUNE_S2 = ["b1024@slice=300@d2=0@s2=2", "b1024@slice=8192@d2=0@s2=2"]   # b1024 K2 = kS, B2 chunks streamed (RES = false)
# v15: kD2 (K1) with 8-column CTAs (k1 NC = 0: twice the CTAs at M = 1); kF for b256 from lower M (kf); kDq2 now always loads its
# B2 fragments before the (data-dependent) PDL wait
TUNE_V15 = ["b256@k1=1x0x8", "b512@k1=1x0x8", "b1024@k1=1x0x8", "b256@kf=16", "b256@kf=64"]
# v16 (small-block prefill): kernel A stages its scales in smem and writes them after the WG barrier, consecutive threads =
# consecutive tokens of one group; option tb = tokens per tile (T_box) for kernel A when M % tb == 0 (else pick_box), so that
# a group's scales of 8 tokens fill one 32-byte hs sector. b32 through kernel A (ke = 0) with OCC 2.
_KA32 = "b32@ke=0@a_split=0@a_large=1x4x2"
TUNE_V16 = [_KA32, _KA32 + "@tb=8", _KA32 + "@tb=4", "b32@ke=0@a_split=0@a_large=1x6x2@tb=8", "b64@tb=8", "b64@tb=4",
            "b64@a_split=8192@tb=8", "b128@tb=8", "b128@tb=4"]
TUNE_E3 = ["b32@e3=100000", "b32@e3=100000@tpw=2", "b32@e3=100000@wpc=8", "b32@e3=100000@tpw=2@wpc=8", "b64@e3=100000",
           "b64@e3=100000@tpw=2"]
# kD2 / kDq2 tiles (K1 config x K2 config, MR x NC x NW); K1 (1024, 4, *, *) and (1024, 2, 2, 16) are not instantiated (spill)
_D2T = ["1x1x8:1x1x8", "2x1x8:2x2x8", "2x2x8:2x2x8", "2x2x8:2x8x8", "2x2x8:4x4x8", "4x2x8:4x2x8"]
TUNE_D2 = ([f"b256@d2=300@k1={c.split(':')[0]}@k2={c.split(':')[1]}" for c in _D2T]
           + [f"b512@d2=300@k1={c.split(':')[0]}@k2={c.split(':')[1]}" for c in _D2T + ["1x1x16:1x1x16", "2x2x16:2x2x16"]]
           + [f"b1024@d2=300@k1={c.split(':')[0]}@k2={c.split(':')[1]}" for c in _D2T[:5] + ["2x2x8:4x2x8", "1x1x16:1x1x16", "1x1x16:2x2x16"]])


def parse_variant(variant, key="8B"):
    name, *ovr = variant.split("@")
    if not (name.startswith("b") and name[1:].isdigit() and int(name[1:]) in _DEFAULTS):
        raise ValueError(f"unknown variant {variant}")
    b = int(name[1:])
    opt = dict(_DEFAULTS[b])
    opt.update(_MODEL_OVR.get((key, b), {}))
    if b >= 256:
        opt["d2cfg"] = _D2CFG[(key, b)]; opt["d2"] = opt["d2cfg"][-1][0]
    if b == 1024:
        opt["slice"] = _SLICE1024[key]
        if "@v13=1" in variant:                                           # the v13 b1024 dispatch, for comparisons
            opt["d2cfg"] = _D2CFG_V13[(key, b)]; opt["d2"] = opt["d2cfg"][-1][0]; opt["slice"] = 0
    for o in ovr:
        k, v = o.split("=")
        if k not in _OPTS: raise ValueError(f"unknown option {k} in {variant}")
        opt[k] = _OPTS[k](v)
    return b, opt


def setup(key, variant):
    b, opt = parse_variant(variant, key)
    B1, B2 = C.haar(b, 10 + b), C.haar(b, 20 + b)                       # U = blockdiag(B1), V = blockdiag(B2)
    st = dict(U=("block", B1), V=("block", B2), per_token=False, b=b, n=C.MODELS[key]["n"], opt=opt,
              # B^T in BF16 (row = output column, K contiguous): the K-major wgmma B operand
              T1t=B1.t().contiguous().to(torch.bfloat16), T2t=B2.t().contiguous().to(torch.bfloat16),
              scratch={})
    st["T1f"] = K.frag_b(st["T1t"]); st["T2f"] = K.frag_b(st["T2t"])      # mma.sync fragment order (kD / kE paths)
    st["T1fp"] = K.frag_b(st["T1t"][:, K.perm_k(b)].contiguous())       # kE2 / kD2 / kN: B1 fragments, permuted K order
    if b >= 256:
        st["T2fp"] = K.frag_b(st["T2t"][:, K.perm_k(b)].contiguous())
    st["err"] = torch.zeros(1, dtype=torch.int32, device=C.DEV)           # bounded-wait timeout / bounds flag (stays 0)
    K.ext()                                                               # build / load the extensions
    if b == 256: KF.ext()
    return st


def error_flag(st):
    return bool(st["err"].item() != 0)


def pick_box(M, nb, rows, min_r=1):
    # (R_box, T_box), R_box * T_box = rows, R_box a power of two >= min_r (whole 128-channel groups per tile): tile = R_box
    # consecutive blocks of T_box consecutive tokens. Minimise the zero-filled (out-of-range) rows; ties -> larger R_box
    best = None
    r = 1
    while r <= min(rows, 256):
        t = rows // r
        if r >= min_r and r * t == rows and t <= 256:
            waste = (-(-nb // r) * r) * (-(-M // t) * t)
            key = (waste, -r)
            if best is None or key < best[0]: best = (key, r, t)
        r *= 2
    if best is None: raise ValueError(f"no tile box for M={M}, nb={nb}, rows={rows}, min_r={min_r}")
    return best[1], best[2]


def _scratch(st, M, n):
    t = st["scratch"].get(M)
    if t is None:
        t = torch.empty(M, n, device=C.DEV, dtype=torch.bfloat16); st["scratch"][M] = t
    return t


def check_args(st, gu, h8, hs):
    # host-side guards: every kernel indexes gu / h8 / hs by these shapes and uses 16-byte vector or TMA accesses, so
    # anything unexpected raises here instead of launching (a device fault drains the whole node)
    if not (isinstance(gu, torch.Tensor) and isinstance(h8, torch.Tensor) and isinstance(hs, torch.Tensor)):
        raise TypeError("gu, h8, hs must be tensors")
    if not (gu.is_cuda and h8.is_cuda and hs.is_cuda) or not (gu.device == h8.device == hs.device):
        raise ValueError("gu, h8, hs must be on the same CUDA device")
    if gu.dtype != torch.bfloat16 or h8.dtype != torch.float8_e4m3fn or hs.dtype != torch.float32:
        raise TypeError(f"dtypes: gu {gu.dtype} (bf16), h8 {h8.dtype} (float8_e4m3fn), hs {hs.dtype} (float32)")
    if gu.dim() != 2 or h8.dim() != 2 or hs.dim() != 2:
        raise ValueError("gu must be M x 2n, h8 M x n, hs (M, n/128)")
    M, n = h8.shape
    b = st["b"]
    if M < 1 or gu.shape[0] != M or gu.shape[1] != 2 * n or n != st["n"] or n % b or n % 128:
        raise ValueError(f"shapes: gu {tuple(gu.shape)}, h8 {tuple(h8.shape)}, n expected {st['n']}")
    if M * (n // b) >= 2 ** 31 or M * n >= 2 ** 31:
        raise ValueError("M too large for 32-bit row / element indexing")
    if not (gu.is_contiguous() and h8.is_contiguous()):
        raise ValueError("gu and h8 must be contiguous")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16:
        raise ValueError("gu and h8 must be 16-byte aligned")
    G = n // 128
    if tuple(hs.shape) != (M, G) or hs.stride(0) != 1 or hs.stride(1) < M:
        raise ValueError(f"hs must be (M, n/128) = ({M}, {G}) with strides (1, ld >= M), got {tuple(hs.shape)} {hs.stride()}")
    ld = hs.stride(1)
    if (G - 1) * ld + M >= 2 ** 31:
        raise ValueError("hs too large for 32-bit indexing")
    if hs.untyped_storage().nbytes() < (hs.storage_offset() + (G - 1) * ld + M) * 4 or hs.data_ptr() % 4:
        raise ValueError("hs storage too small or misaligned")


def run(st, gu, h8, hs):
    check_args(st, gu, h8, hs)
    M, n = h8.shape; b = st["b"]; nb = n // b; o = st["opt"]; err = st["err"]
    ext = K.ext()
    if b in (64, 128, 256) and M <= o["kn"]:
        ext.decode_n(gu, st["T1fp"], st["T2f"], h8, hs, b, o["tpc"], o["cpb"], err)   # kN: one launch, N split over warps
    elif b <= 64 and M <= o["e3"]:
        ext.decode_small3(gu, st["T1fp"], st["T2f"], h8, hs, b, o["tpw"], o["wpc"], err)   # kE3: kE, 16-byte loads, TPW tiles/warp
    elif b == 32 and M <= o["e2"]:
        ext.decode_small2(gu, st["T1fp"], st["T2f"], h8, hs, b, o["ecps"], err)   # kE2: persistent kE, prefetch, 16-B loads
    elif b <= 64 and M <= o["ke"]:
        ext.decode_small(gu, st["T1f"], st["T2f"], h8, hs, b, 0, err)     # kE: register-resident mma.sync, no smem
    elif b <= 128:
        cfg = o["a_small"] if M <= o["a_split"] else o["a_large"]
        sub, stages, occ = (tuple(cfg) + (1,))[:3]
        tb = o.get("tb", 0) if M >= o.get("tbm", 0) else 0              # v16: tiles of tb tokens (coalesced scale writes)
        if tb and M % tb == 0 and (64 * sub) % tb == 0 and (64 * sub // tb) % (128 // b) == 0 and nb % (64 * sub // tb) == 0:
            R, T = 64 * sub // tb, tb
        else:
            R, T = pick_box(M, nb, 64 * sub, 128 // b)
        ext.fused_small(gu, h8, hs, st["T1t"], st["T2t"], b, sub, stages, R, T, 0, occ, err)
    elif b == 256 and M >= o["kf"]:
        R, T = pick_box(M, nb, 128)
        KF.ext().fusedF_256(gu, h8, hs, st["T1t"], st["T2t"], R, T, 0, err)   # fused, software-pipelined (version 2)
    elif b >= 256 and M <= o["d2"]:
        k1, k2 = o.get("k1"), o.get("k2")
        if k1 is None or k2 is None:
            c1, c2 = next(((c1, c2) for mm, c1, c2 in o["d2cfg"] if M <= mm), o["d2cfg"][-1][1:])
            k1, k2 = k1 or c1, k2 or c2
        hb = _scratch(st, M, n)                                           # kD2 / kDq2: unrolled, hoisted 16-byte loads
        ext.decode2_k1(gu, st["T1fp"], hb, b, k1[0], k1[1], k1[2], err)
        pdl = o["pdl22"] if tuple(k2) == (2, 2, 8) else o["pdl"]     # t7: PDL costs +1.7 us with the 2x2x8 K2 tile (8B M = 8)
        ext.decode2_k2(hb, st["T2fp"], h8, hs, b, k2[0], k2[1], k2[2], err, pdl)
    elif M <= o["dec"]:
        hb = _scratch(st, M, n)                                           # kD / kDq: mma.sync, K split over 8 warps
        ext.decode_k1(gu, st["T1f"], hb, M, n, b, o["mr"], 0, err)
        ext.decode_k2(hb, st["T2f"], h8, hs, M, n, b, o["mr"], 0, err)
    elif b == 256 or (b in (512, 1024) and M <= o["slice"]):
        R, T = pick_box(M, nb, 64)
        hb = _scratch(st, M, n)
        sw = 64 if M <= o.get("sw64m", 0) else o["sw"]                   # t10: 64-column K1 slices for M <= 16 (b256 / b512)
        ext.slice_k1(gu, st["T1t"], hb, M, n, b, R, T, err, sw)          # K1: B1 slice (sw columns) resident
        if b < 1024 or o["s2"] == 2:                                     # b = 1024: kS K2 with B2 chunks streamed
            ext.slice_k2(hb, st["T2t"], h8, hs, M, n, b, R, T, err, o["pdl"])
        elif o["s2"] == 0:                                                # b = 1024: a 128-column B2 slice does not fit
            R2, T2 = pick_box(M, nb, 128)
            ext.gemm_k2(hb, st["T2t"], h8, hs, M, n, b, R2, T2, 0, err, o["pdl"])
        else:
            k2 = o.get("k2") or (2, 2, 8)
            ext.decode2_k2(hb, st["T2fp"], h8, hs, b, k2[0], k2[1], k2[2], err, o["pdl22"] if tuple(k2) == (2, 2, 8) else o["pdl"])
    else:
        R, T = pick_box(M, nb, 128)
        hb = _scratch(st, M, n)
        ext.gemm_k1(gu, st["T1t"], hb, M, n, b, R, T, 0, err)
        ext.gemm_k2(hb, st["T2t"], h8, hs, M, n, b, R, T, 0, err, o["pdl"])
