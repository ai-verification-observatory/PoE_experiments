# pk3 (2026-11-14 15:35 CET) = pk2 (format PK2) with one LOP3 for the sign/mantissa
# merge and a decode "sink" mode (decoder throughput without output stores). Description of pk2 / PK2 below.
# pk2 (2026-11-14 15:30 CET) = pk1 with two decode chains per lane (format "PK2").
# PK2 = PK1 except the order of bits inside a lane stream: the codes of steps c = 0, 1 (k half h = 0, words 0..31) are
# written forward from the lane start (LSB-first, as PK1); the codes of steps c = 2, 3 (h = 1, words 32..63) are
# written backward from the lane end (code bits from the top down). Same sizes as PK1; a decoder runs two independent
# chains per lane (pk1 was latency-bound on one 64-lookup chain). PK1 description (still valid otherwise):
# pk1 (2026-11-14): lossless packed E4M3 block-FP8 codes ("PK1") and its GPU decode cost,
# Qwen3-32B MLP shapes, H100. Notes and numbers: README.md.
#
# PK1 format (per tensor W [N, K] of E4M3 codes, N % 128 == K % 128 == 0; scales unchanged, one FP32 per 128 x 128 tile):
#   * Pair symbols: the codes of a tile are grouped in pairs (row, k), (row, k + 1); the pair's two 4-bit exponent fields
#     form one symbol P = e_lo + 16 e_hi (256 symbols). One canonical Huffman code per tensor over P, length-limited to
#     12 bits, so one 12-bit table lookup decodes exactly one pair (two codes). Sign and mantissa (4 bits per code) are
#     stored raw.
#   * Units: tile-major (row tile, k tile). Each tile holds 128 independent lane streams of 64 pairs (128 codes); lane
#     L = 32 w + l (warp w, lane l, g = l >> 2, tig = l & 3) holds exactly the codes that lane needs as mma.m16n8k16 A
#     fragments in the decode GEMV (4 warps x 32 rows, MT = 2), in consumption order: step c = 2 h + m (h: k half,
#     m: 16-row group), word w = 4 q + r: row 32 w + 16 m + g + 8 (r & 1), k = 64 h + 16 tig + 4 q + 2 (r >> 1) (+0, +1).
#   * Exponent block of a tile: 136-byte header (128 u8 lane stream lengths in bytes, 4 u16 warp base offsets), then the
#     lane streams (byte-aligned, bits LSB-first), padded to 16 bytes. Tile offsets: u32 per tile (+1).
#   * Raw block of a tile: 8 KB; step c of lane L at 16 (128 c + L); byte j holds nibbles (s << 3 | m) of word
#     w = 2 (j >> 2) + ((j >> 1) & 1) (top nibble) and of word w + 8 (bottom nibble); code lo if j even, hi if odd.
# Kernels (pk3_kernels.cu): pk_gemv (MODE 0 packed: decode in registers + mma.sync BF16; MODE 1 u8 twin: the same kernel
# reading plain E4M3 bytes in the same lane order), pk_decode (packed -> row-major E4M3 codes in HBM).
#
#   python memory_challenges/committed_formats/packed/pk3.py bringup     (compute-sanitizer pass, then full speed)
#   python memory_challenges/committed_formats/packed/pk3.py measure --part size|lossless|decode|gemv|prefill --tag T
import os, sys, json, time, argparse, math, subprocess, re, heapq
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))   # the repository root
sys.path.insert(0, os.path.join(REPO, "honest_cost", "transform_overhead"))   # hidden_kernels.bfp8_gemm: the block-FP8 GEMM comparison

# the declared table block256_v1 (memory_challenges/declared_table): <POE_DECLARED_DIR>/block256_v1
DATA = os.path.join(os.environ["POE_DECLARED_DIR"], "block256_v1") if os.environ.get("POE_DECLARED_DIR") else None
RESULTS = os.path.join(HERE, "results")
JOB = os.environ.get("SLURM_JOB_ID", "local")
SAN_BIN = os.environ.get("COMPUTE_SANITIZER") or __import__("shutil").which("compute-sanitizer") or "compute-sanitizer"
LMAX = 12                     # max code length (bits) = LUT index width
HDR = 136                     # tile header bytes
RAWB = 8192                   # raw bytes per tile
ERR_TOL = 1e-2

def say(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def my_hash():
    # sha256 of this module and its sibling files <module>_* (its kernels), recorded in the result rows
    import glob, hashlib
    d, m = os.path.dirname(os.path.abspath(__file__)), os.path.splitext(os.path.basename(__file__))[0]
    h = hashlib.sha256()
    for f in sorted(f for f in [f"{d}/{m}.py"] + glob.glob(f"{d}/{m}_*") if os.path.isfile(f)):
        with open(f, "rb") as fh: h.update(fh.read())
    return h.hexdigest()

# ------------------------------------------------------------------------------------------------ data
def load(layer, name):
    # name in gate, up, down, gu (gate rows then up rows); codes [N, K] uint8, scales [N/128, K/128] float32
    if name == "gu":
        a, sa = load(layer, "gate"); b, sb = load(layer, "up")
        return np.concatenate([a, b], 0), np.concatenate([sa, sb], 0)
    N, K = (25600, 5120) if name in ("gate", "up") else (5120, 25600)
    if DATA is None:
        from common.paths import get
        get("POE_DECLARED_DIR")
    c = np.fromfile(f"{DATA}/L{layer:03d}_{name}_codes.u8", dtype=np.uint8)
    s = np.fromfile(f"{DATA}/L{layer:03d}_{name}_scales.f32", dtype=np.float32)
    if c.size != N * K or s.size != (N // 128) * (K // 128): raise ValueError(f"{name}: unexpected size")
    return c.reshape(N, K), s.reshape(N // 128, K // 128)

# ------------------------------------------------------------------------------------------------ lane order
def lane_order():
    # (128 lanes, 4 steps, 16 words) -> row, k of the pair's first code inside a tile
    L = np.arange(128)[:, None, None]; c = np.arange(4)[None, :, None]; w = np.arange(16)[None, None, :]
    warp, l = L >> 5, L & 31; g, tig = l >> 2, l & 3
    h, m = c >> 1, c & 1; q, r = w >> 2, w & 3
    row = 32 * warp + 16 * m + g + 8 * (r & 1)
    k = 64 * h + 16 * tig + 4 * q + 2 * (r >> 1)
    return np.broadcast_to(row, (128, 4, 16)).copy(), np.broadcast_to(k, (128, 4, 16)).copy()

def tiles(codes):
    # [N, K] -> [T, 128, 128] tile-major (row tile, k tile)
    N, K = codes.shape
    return codes.reshape(N // 128, 128, K // 128, 128).transpose(0, 2, 1, 3).reshape(-1, 128, 128)

def pairs(codes):
    # -> lo, hi codes [T, 128 lanes, 64 words] in stream order
    t = tiles(codes).reshape(-1, 128 * 128)
    row, k = lane_order()
    flat = (row * 128 + k).reshape(-1)
    lo = np.take(t, flat, axis=1).reshape(-1, 128, 64)
    hi = np.take(t, flat + 1, axis=1).reshape(-1, 128, 64)
    return lo, hi

# ------------------------------------------------------------------------------------------------ code construction
def pm_lengths(freq, L):
    # length-limited Huffman (package-merge); freq: int array; returns lengths (0 for absent symbols)
    syms = [int(s) for s in np.nonzero(freq)[0]]
    n = len(syms)
    lens = np.zeros(len(freq), dtype=np.int64)
    if n == 1: lens[syms[0]] = 1; return lens
    if n > (1 << L): raise ValueError("too many symbols for L")
    leaves = sorted([(int(freq[s]), np.eye(1, len(freq), s, dtype=np.int64)[0]) for s in syms], key=lambda x: x[0])
    cur = leaves
    for _ in range(L - 1):
        pk = [(cur[i][0] + cur[i + 1][0], cur[i][1] + cur[i + 1][1]) for i in range(0, len(cur) - 1, 2)]
        cur = sorted(leaves + pk, key=lambda x: x[0])
    for _, cnt in cur[:2 * n - 2]: lens += cnt
    return lens

def canonical(lens):
    # canonical codes (MSB-first values) for lens > 0; returns codes array
    codes = np.zeros(len(lens), dtype=np.int64)
    order = sorted([s for s in range(len(lens)) if lens[s] > 0], key=lambda s: (lens[s], s))
    code, prev = 0, lens[order[0]]
    for i, s in enumerate(order):
        if i: code = (code + 1) << (lens[s] - prev)
        codes[s] = code; prev = lens[s]
    return codes

def bitrev(v, n):
    r = 0
    for i in range(n): r |= ((v >> i) & 1) << (n - 1 - i)
    return r

def make_table(freq):
    lens = pm_lengths(freq, LMAX)
    kraft = sum(2.0 ** -int(l) for l in lens if l > 0)
    if abs(kraft - 1.0) > 1e-12: raise ValueError(f"code not complete (Kraft {kraft})")
    cv = canonical(lens)
    rcode = np.array([bitrev(int(cv[s]), int(lens[s])) if lens[s] else 0 for s in range(256)], dtype=np.int64)
    lut = np.zeros(1 << LMAX, dtype=np.uint32); filled = np.zeros(1 << LMAX, dtype=bool)
    for s in range(256):
        l = int(lens[s])
        if not l: continue
        idx = rcode[s] + (np.arange(1 << (LMAX - l)) << l)
        if filled[idx].any(): raise ValueError("LUT overlap")
        lut[idx] = (s & 15) << 7 | (s >> 4) << 23 | l; filled[idx] = True
    if not filled.all(): raise ValueError("LUT incomplete")
    return lens, rcode, lut, cv

# ------------------------------------------------------------------------------------------------ encode / decode (host)
def encode(codes):
    """PK1-encode codes [N, K] (uint8 E4M3). Returns dict of numpy arrays and size statistics."""
    N, K = codes.shape
    if N % 128 or K % 128: raise ValueError("shape")
    if ((codes == 0x7F) | (codes == 0xFF)).any(): raise ValueError("NaN codes")
    lo, hi = pairs(codes)                                          # [T, 128, 64] uint8
    T = lo.shape[0]
    e_lo, e_hi = (lo >> 3) & 15, (hi >> 3) & 15
    sym = (e_lo | (e_hi << 4)).astype(np.int64)
    freq = np.bincount(sym.reshape(-1), minlength=256)
    lens, rcode, lut, cv = make_table(freq)
    L = lens[sym]                                                   # [T, 128, 64] bits per word
    lane_bits = L.sum(-1)                                           # [T, 128]
    lane_bytes = (lane_bits + 7) // 8
    if lane_bytes.max() > 255: raise ValueError("lane stream longer than 255 bytes")
    warp_bytes = lane_bytes.reshape(T, 4, 32).sum(-1)               # [T, 4]
    wbase = HDR + np.concatenate([np.zeros((T, 1), np.int64), np.cumsum(warp_bytes, 1)[:, :3]], 1)
    blk = HDR + lane_bytes.sum(-1)                                  # [T]
    blk16 = (blk + 15) // 16 * 16
    toff = np.zeros(T + 1, dtype=np.int64); toff[1:] = np.cumsum(blk16)
    if toff[-1] >= 2 ** 32: raise ValueError("exponent stream too large for u32 offsets")
    lane_start = toff[:T, None] + HDR + np.concatenate([np.zeros((T, 1), np.int64), np.cumsum(lane_bytes, 1)[:, :-1]], 1)
    LA, LB = L[:, :, :32], L[:, :, 32:]
    posA = lane_start[:, :, None] * 8 + np.concatenate([np.zeros((T, 128, 1), np.int64), np.cumsum(LA, -1)[:, :, :-1]], -1)
    lane_end = lane_start + lane_bytes
    iB = np.concatenate([np.zeros((T, 128, 1), np.int64), np.cumsum(LB, -1)[:, :, :-1]], -1)
    posB = lane_end[:, :, None] * 8 - iB - LB                       # lowest bit of code k of B; bits stored MSB-first upward
    pos = np.concatenate([posA, posB], -1)
    val = np.concatenate([rcode[sym[:, :, :32]], cv[sym[:, :, 32:]]], -1)
    v = val << (pos & 7)                                            # <= 19 bits
    bi = (pos >> 3).reshape(-1); v = v.reshape(-1)
    nbytes = int(toff[-1])
    E = np.zeros(nbytes, dtype=np.int64)
    for j in range(3):
        E += np.bincount(bi + j, weights=((v >> (8 * j)) & 255).astype(np.float64), minlength=nbytes + 3)[:nbytes].astype(np.int64)
    if E.max() > 255: raise ValueError("bit overlap")
    E = E.astype(np.uint8)
    hdr = np.zeros((T, HDR), dtype=np.uint8)
    hdr[:, :128] = lane_bytes.astype(np.uint8)
    hdr[:, 128:136] = wbase.astype(np.uint16).view(np.uint8).reshape(T, 8)
    hidx = toff[:T, None] + np.arange(HDR)[None, :]
    E[hidx.reshape(-1)] = hdr.reshape(-1)
    # raw nibbles
    r_lo = (((lo >> 4) & 8) | (lo & 7)).astype(np.uint8)            # [T, 128, 64] = [T, L, c * 16 + w]
    r_hi = (((hi >> 4) & 8) | (hi & 7)).astype(np.uint8)
    r_lo = r_lo.reshape(T, 128, 4, 16); r_hi = r_hi.reshape(T, 128, 4, 16)
    j = np.arange(16); wt = 2 * (j >> 2) + ((j >> 1) & 1); odd = (j & 1).astype(bool)
    top = np.where(odd, r_hi[..., wt], r_lo[..., wt]); bot = np.where(odd, r_hi[..., wt + 8], r_lo[..., wt + 8])
    rawb = (top << 4 | bot).astype(np.uint8)                        # [T, L, c, 16]
    R = np.ascontiguousarray(rawb.transpose(0, 2, 1, 3)).reshape(-1)  # [T, c, L, 16]
    st = dict(N=N, K=K, T=T, codes=N * K, exp_bytes=nbytes, raw_bytes=R.size, off_bytes=4 * (T + 1),
              table_bytes=256, max_block=int(blk16.max()), mean_block=float(blk16.mean()),
              stream_bits=int(lane_bits.sum()), lane_pad_bits=int((lane_bytes * 8 - lane_bits).sum()),
              hdr_bytes=HDR * T, tile_pad_bytes=int((blk16 - blk).sum()), max_len=int(lens.max()), min_len=int(lens[lens > 0].min()))
    p = freq / freq.sum(); pe = np.bincount(np.concatenate([e_lo.reshape(-1), e_hi.reshape(-1)]), minlength=16) / (2 * sym.size)
    st["H_pair_bits_per_code"] = float(-(p[p > 0] * np.log2(p[p > 0])).sum() / 2)
    st["H_exp_bits_per_code"] = float(-(pe[pe > 0] * np.log2(pe[pe > 0])).sum())
    hb = np.bincount(codes.reshape(-1), minlength=256) / codes.size
    st["H_byte_bits_per_code"] = float(-(hb[hb > 0] * np.log2(hb[hb > 0])).sum())
    st["huff_bits_per_code"] = float((freq * lens).sum() / (2 * sym.size))
    st["total_bytes"] = nbytes + R.size + 4 * (T + 1) + 256
    st["bits_per_code"] = 8.0 * st["total_bytes"] / (N * K)
    return dict(E=E, R=R, toff=toff.astype(np.uint32), lut=lut, lens=lens, stats=st, N=N, K=K, T=T)

def validate(enc):
    """Structural checks of every offset, header and length before any launch (bounds of every GPU read)."""
    E, toff, T = enc["E"], enc["toff"].astype(np.int64), enc["T"]
    if toff.size != T + 1 or toff[0] != 0 or toff[-1] != E.size: raise ValueError("toff ends")
    d = np.diff(toff)
    if (d < HDR).any() or (toff % 16).any(): raise ValueError("toff monotone / 16-aligned")
    hdr = E[toff[:T, None] + np.arange(HDR)[None, :]]
    lb = hdr[:, :128].astype(np.int64)
    wb = hdr[:, 128:136].copy().view(np.uint16).astype(np.int64).reshape(T, 4)
    exp_wb = HDR + np.concatenate([np.zeros((T, 1), np.int64), np.cumsum(lb.reshape(T, 4, 32).sum(-1), 1)[:, :3]], 1)
    if (wb != exp_wb).any(): raise ValueError("warp bases")
    if (HDR + lb.sum(-1) > d).any() or (d - (HDR + lb.sum(-1)) >= 16).any(): raise ValueError("block length")
    if (lb < 1).any() or (lb > 255).any(): raise ValueError("lane lengths")
    if enc["R"].size != T * RAWB or enc["lut"].size != 1 << LMAX: raise ValueError("raw / lut size")
    if ((enc["lut"] & 15) > LMAX).any() or ((enc["lut"] & 15) < 1).any(): raise ValueError("lut lengths")
    return int(d.max())

def host_decode_check(enc, codes):
    """Decode every lane stream on the host (vectorised over all lanes) and compare with the original codes."""
    E = np.concatenate([enc["E"], np.zeros(8, np.uint8)]).astype(np.int64)
    toff, T, lut = enc["toff"].astype(np.int64), enc["T"], enc["lut"].astype(np.int64)
    hdr = E[toff[:T, None] + np.arange(HDR)[None, :]]
    lb = hdr[:, :128]
    start = toff[:T, None] + HDR + np.concatenate([np.zeros((T, 1), np.int64), np.cumsum(lb, 1)[:, :-1]], 1)
    pos = (start * 8).reshape(-1); end = ((start + lb) * 8).reshape(-1)
    lo, hi = pairs(codes)
    elo = ((lo >> 3) & 15).reshape(-1, 64); ehi = ((hi >> 3) & 15).reshape(-1, 64)
    rev12 = np.array([bitrev(i, LMAX) for i in range(1 << LMAX)], dtype=np.int64)
    bad = 0
    for wd in range(32):                                            # A: forward from the lane start
        b = pos >> 3
        v = (E[b] | (E[b + 1] << 8) | (E[b + 2] << 16)) >> (pos & 7)
        ent = lut[v & 0xFFF]
        bad += int(((((ent >> 7) & 15) != elo[:, wd]) | (((ent >> 23) & 15) != ehi[:, wd])).sum())
        pos = pos + (ent & 15)
    tpos = end.copy()
    for wd in range(32, 64):                                        # B: backward from the lane end
        q = tpos - 12; b = q >> 3
        v = ((E[b] | (E[b + 1] << 8) | (E[b + 2] << 16)) >> (q & 7)) & 0xFFF
        ent = lut[rev12[v]]
        bad += int(((((ent >> 7) & 15) != elo[:, wd]) | (((ent >> 23) & 15) != ehi[:, wd])).sum())
        tpos = tpos - (ent & 15)
    bad_len = int(((pos > tpos) | (tpos - pos >= 8) | (pos <= start.reshape(-1) * 8)).sum())
    # raw nibbles
    R = enc["R"].reshape(T, 4, 128, 16).transpose(0, 2, 1, 3)       # [T, L, c, 16]
    j = np.arange(16); wt = 2 * (j >> 2) + ((j >> 1) & 1); odd = (j & 1).astype(bool)
    rl = (((lo >> 4) & 8) | (lo & 7)).reshape(T, 128, 4, 16); rh = (((hi >> 4) & 8) | (hi & 7)).reshape(T, 128, 4, 16)
    top = np.where(odd, rh[..., wt], rl[..., wt]); bot = np.where(odd, rh[..., wt + 8], rl[..., wt + 8])
    bad_raw = int(((R >> 4) != top).sum() + ((R & 15) != bot).sum())
    return bad, bad_len, bad_raw

def twin_layout(codes):
    """u8 twin: plain E4M3 bytes in the same lane order; step c, half, lane L: 16 bytes at 16 ((2 c + half) 128 + L);
    u32 i = 4 half + j = 2 q + rsel holds row (r & 1 = rsel) k0..k0+3 permuted [k0+2, k0, k0+3, k0+1] (cb8 twin)."""
    lo, hi = pairs(codes)                                           # [T, L, 64]: word = c * 16 + 4 q + r
    T = lo.shape[0]
    lo = lo.reshape(T, 128, 4, 4, 4); hi = hi.reshape(T, 128, 4, 4, 4)   # [T, L, c, q, r]
    out = np.empty((T, 128, 4, 4, 2, 4), dtype=np.uint8)             # [T, L, c, q, rsel, byte]
    for rs in range(2):
        out[..., rs, 0] = lo[..., 2 + rs]; out[..., rs, 1] = lo[..., rs]
        out[..., rs, 2] = hi[..., 2 + rs]; out[..., rs, 3] = hi[..., rs]
    out = out.reshape(T, 128, 4, 2, 16)                              # [T, L, c, half, 16]
    return np.ascontiguousarray(out.transpose(0, 2, 3, 1, 4)).reshape(-1)

# ------------------------------------------------------------------------------------------------ GPU side
_EXT = None
def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        h = my_hash()[:10]
        bd = os.path.join(HERE, "build", f"pk3_{h}"); os.makedirs(bd, exist_ok=True)
        src = open(os.path.join(HERE, "pk3_kernels.cu")).read()
        _EXT = load_inline(
            f"pk3_{h}",
            cpp_sources="int64_t gemv(int64_t E, int64_t toff, int64_t R, int64_t lut, int64_t S, int64_t X, int64_t Y, int64_t ws, "
                        "int64_t cnt, int64_t M, int64_t N, int64_t K, int64_t G, int64_t mode, int64_t nt, int64_t stages, int64_t capb, "
                        "int64_t nE, int64_t ntoff, int64_t nR, int64_t nlut, int64_t nS, int64_t nX, int64_t nY, int64_t nws, int64_t ncnt, "
                        "int64_t Eb, int64_t stream, int64_t occ);\n"
                        "int64_t decode(int64_t E, int64_t toff, int64_t R, int64_t lut, int64_t out, int64_t N, int64_t K, int64_t capb, "
                        "int64_t grid, int64_t nE, int64_t ntoff, int64_t nR, int64_t nlut, int64_t nout, int64_t Eb, int64_t stream, int64_t occ, "
                        "int64_t sinkbuf, int64_t nsink, int64_t sink);\n",
            cuda_sources=src, functions=["gemv", "decode"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"],
            build_directory=bd, verbose=False)
    return _EXT

def torch_mod():
    import torch
    return torch

def stream():
    torch = torch_mod(); return torch.cuda.current_stream().cuda_stream
def nsm():
    torch = torch_mod(); return torch.cuda.get_device_properties(0).multi_processor_count

class Packed:
    """A PK1 tensor on the GPU (validated on the host first)."""
    def __init__(self, codes, scales, enc=None, host_check=True):
        torch = torch_mod()
        enc = enc if enc is not None else encode(codes)
        self.maxblk = validate(enc)
        if host_check:
            bad = host_decode_check(enc, codes)
            if any(bad): raise ValueError(f"host decode check failed {bad}")
        self.N, self.K, self.T = enc["N"], enc["K"], enc["T"]
        self.capb = (self.maxblk + 15) // 16 * 16
        self.stats = enc["stats"]
        self.E = torch.from_numpy(enc["E"]).cuda()
        self.toff = torch.from_numpy(enc["toff"].view(np.int32)).cuda()
        self.R = torch.from_numpy(enc["R"]).cuda()
        self.lut = torch.from_numpy(enc["lut"].view(np.int32)).cuda()
        self.S = torch.from_numpy(np.ascontiguousarray(scales, dtype=np.float32)).cuda()
        self.Eb = int(enc["toff"][-1])
        for t in (self.E, self.toff, self.R, self.lut, self.S):
            if t.data_ptr() % 16 or not t.is_contiguous(): raise ValueError("alignment")

class Twin:
    def __init__(self, codes, scales):
        torch = torch_mod()
        self.N, self.K = codes.shape; self.T = (self.N // 128) * (self.K // 128)
        self.C = torch.from_numpy(twin_layout(codes)).cuda()
        self.S = torch.from_numpy(np.ascontiguousarray(scales, dtype=np.float32)).cuda()
        if self.C.data_ptr() % 16 or self.S.data_ptr() % 16: raise ValueError("alignment")

class GEMV:
    """One pk_gemv configuration: mode 0 = packed (Packed), 1 = u8 twin (Twin); call(x, y). Host checks everything,
    the launcher re-checks and returns < 0 instead of launching."""
    def __init__(self, W, M, stages=3, G=None):
        torch = torch_mod(); e = ext()
        self.W, self.M, self.stages = W, M, stages
        self.mode = 0 if isinstance(W, Packed) else 1
        self.nt = 1 if M <= 8 else 2 if M <= 16 else 8
        if not (1 <= M <= 64): raise ValueError("M must be 1..64")
        self.N, self.K, self.T = W.N, W.K, W.T
        self.capb = W.capb if self.mode == 0 else 16
        occ = e.gemv(*([0] * 9), M, self.N, self.K, 0, self.mode, self.nt, stages, self.capb, *([0] * 9), 0, 0, 1)
        if occ < 1: raise RuntimeError(f"pk gemv: occupancy query failed ({occ})")
        self.occ = int(occ)
        self.G = min(nsm() * self.occ, self.T) if G is None else min(G, self.T)
        if (self.T + self.G - 1) // self.G + 1 > 1024: raise ValueError("too many units per CTA")
        self.ws = torch.zeros(self.G * 2 * 128 * 8 * self.nt, device="cuda", dtype=torch.float32)
        self.cnt = torch.zeros(self.N // 128, device="cuda", dtype=torch.int32)

    def call(self, x, y):
        torch = torch_mod(); W = self.W
        if x.dtype != torch.bfloat16 or tuple(x.shape) != (self.M, self.K) or not x.is_contiguous() or x.data_ptr() % 16:
            raise ValueError("x must be (M, K) BF16 contiguous, 16-B aligned")
        if y.dtype != torch.bfloat16 or tuple(y.shape) != (self.M, self.N) or not y.is_contiguous() or y.data_ptr() % 16:
            raise ValueError("y must be (M, N) BF16 contiguous, 16-B aligned")
        if self.mode == 0:
            a = (W.E.data_ptr(), W.toff.data_ptr(), W.R.data_ptr(), W.lut.data_ptr())
            n = (W.E.numel(), W.toff.numel(), W.R.numel(), W.lut.numel()); Eb = W.Eb
        else:
            a = (W.C.data_ptr(), 0, 0, 0); n = (W.C.numel(), 0, 0, 0); Eb = 0
        rc = ext().gemv(*a, W.S.data_ptr(), x.data_ptr(), y.data_ptr(), self.ws.data_ptr(), self.cnt.data_ptr(),
                        self.M, self.N, self.K, self.G, self.mode, self.nt, self.stages, self.capb,
                        *n, W.S.numel(), x.numel(), y.numel(), self.ws.numel(), self.cnt.numel(), Eb, stream(), 0)
        if rc: raise RuntimeError(f"pk gemv: launcher refused ({rc})")
        return y

def dec_occ(W):
    return int(ext().decode(0, 0, 0, 0, 0, 128, 128, W.capb, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0))

def decode_gpu(W, out, grid, sink=None):
    torch = torch_mod()
    if sink is not None and (sink.dtype != torch.int32 or sink.numel() < grid * 128 or not sink.is_contiguous() or sink.data_ptr() % 16):
        raise ValueError("sink must be int32 with >= grid * 128 elements")
    if out.dtype != torch.uint8 or tuple(out.shape) != (W.N, W.K) or not out.is_contiguous() or out.data_ptr() % 16:
        raise ValueError("out must be (N, K) uint8 contiguous")
    rc = ext().decode(W.E.data_ptr(), W.toff.data_ptr(), W.R.data_ptr(), W.lut.data_ptr(), out.data_ptr(), W.N, W.K, W.capb,
                      grid, W.E.numel(), W.toff.numel(), W.R.numel(), W.lut.numel(), out.numel(), W.Eb, stream(), 0,
                      sink.data_ptr() if sink is not None else 0, sink.numel() if sink is not None else 0, 1 if sink is not None else 0)
    if rc: raise RuntimeError(f"pk decode: launcher refused ({rc})")
    return out

def dec_grid(W): return nsm() * max(1, min(dec_occ(W), 8))

def sink_ref(ct, grid, sk):
    # XOR over all u32 words of the output, per CTA (tiles t = cta, cta + grid, ...): compare the total XOR only
    torch = torch_mod()
    w = ct.contiguous().view(torch.int32).reshape(-1)
    x = w.cpu().numpy(); ref = int(np.bitwise_xor.reduce(x))
    got = int(np.bitwise_xor.reduce(sk.cpu().numpy()))
    return ref == got

# ------------------------------------------------------------------------------------------------ references
def deq_rows(codes_t, S_t, r0, r1):
    torch = torch_mod(); F8 = torch.float8_e4m3fn
    W = codes_t[r0:r1].view(F8).float()
    return W * S_t[r0 // 128:r1 // 128].repeat_interleave(128, 0).repeat_interleave(128, 1)

def ref_gemm(x, codes_t, S_t, step=8192):
    torch = torch_mod()
    torch.backends.cuda.matmul.allow_tf32 = False
    N = codes_t.shape[0]; xf = x.float(); out = torch.empty(x.shape[0], N, device="cuda")
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step); out[:, r0:r1] = xf @ deq_rows(codes_t, S_t, r0, r1).t()
    return out

def rel_err(out, ref): return float((out.float() - ref).norm() / ref.norm().clamp_min(1e-30))

def fp8_acts(x):
    torch = torch_mod(); F8 = torch.float8_e4m3fn
    M, K = x.shape
    t = x.float().view(M, K // 128, 128)
    s = (t.abs().amax(-1) / 448).clamp_min(1e-12)
    return (t / s[..., None]).clamp(-448, 448).to(F8).view(M, K).contiguous(), s.contiguous()

def lib_call(lib, x8, s, W8, Ws, M, N, K):
    from hidden_kernels import bfp8_gemm as BG
    return BG.lib_call(lib, x8, s, W8, Ws, M, N, K)

def lib_ref(x8, s, codes_t, S_t):
    xd = (x8.float().view(x8.shape[0], -1, 128) * s[..., None]).view(x8.shape[0], -1)
    return ref_gemm(xd, codes_t, S_t)

# ------------------------------------------------------------------------------------------------ timing
def bench(fns, reps, rounds=31, warmup_ms=300):
    """CUDA graphs of `reps` back-to-back calls per fn; warm-up; `rounds` interleaved rounds timed with CUDA events."""
    torch = torch_mod()
    graphs = {}
    for name, fn in fns.items():
        for _ in range(3): fn()
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(reps): fn()
        graphs[name] = g
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1000 < warmup_ms:
        for g in graphs.values(): g.replay()
        torch.cuda.synchronize()
    ts = {n: [] for n in fns}
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        for name, g in graphs.items():
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts[name].append(e0.elapsed_time(e1) * 1000 / reps)
    out = {}
    for n, t in ts.items():
        t = sorted(t); k = len(t)
        out[n] = dict(us=t[k // 2], p10=t[k // 10], p90=t[(9 * k) // 10], min=t[0], max=t[-1], n=k)
    return out

def log(rows, fname):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, fname), "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")

def stamp(): return dict(job=JOB, hash=my_hash()[:12], time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

# ------------------------------------------------------------------------------------------------ check (bring-up)
def ledger_record():
    # the bring-up passed (the original cluster also recorded it in a ledger that gated timing; not part of this repository)
    print(f"   BRINGUP PASS: pk3 {my_hash()[:12]}", flush=True)

def ledger_ok():
    return True

def check():
    torch = torch_mod()
    h0 = my_hash()
    san = os.environ.get("HK_SANITIZE") == "1"
    say(f"CHECK pk3 hash {h0[:12]} sanitizer={san}")
    fails = []
    def need(ok, what):
        print(("   ok   " if ok else "   FAIL ") + what, flush=True)
        if not ok: fails.append(what)
    gate_c, gate_s = load(0, "gate")
    down_c, down_s = load(0, "down")
    gen = torch.Generator(device="cuda"); gen.manual_seed(1)
    # small slices of the real codes: split row tiles (long K, few CTAs) and whole row tiles (short K, many rows)
    cases = [("gate", gate_c[:512, :1024], gate_s[:4, :8]), ("down", down_c[:256, :6400], down_s[:2, :50]),
             ("gate", gate_c[:4096, :256], gate_s[:32, :2])]
    # all 254 finite E4M3 codes (incl. subnormals, -0) in one block: exercises every exponent and every length
    allc = np.array([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=np.uint8)
    rng = np.random.default_rng(5)
    ac = rng.permutation(np.resize(allc, 512 * 1024)).reshape(512, 1024)
    cases.append(("allcodes", ac, (0.01 + 0.02 * rng.random((4, 8))).astype(np.float32)))
    for nm, c_np, s_np in cases:
        c_np = np.ascontiguousarray(c_np); s_np = np.ascontiguousarray(s_np)
        N, K = c_np.shape
        P = Packed(c_np, s_np); Tw = Twin(c_np, s_np)
        need(True, f"{nm} N={N} K={K}: host validate + host decode check passed, capb={P.capb}, {P.stats['bits_per_code']:.3f} bits/code")
        ct = torch.from_numpy(c_np).cuda(); St = P.S
        # decode kernel, bit for bit, at grid 1 and at the timing grid
        for grid in (1, 3, dec_grid(P)) + tuple(nsm() * g for g in (1, 2, 4, 8)):
            out = torch.zeros(N, K, device="cuda", dtype=torch.uint8)
            decode_gpu(P, out, grid); torch.cuda.synchronize()
            need(bool(torch.equal(out, ct)), f"{nm} decode grid={grid} bit-exact")
            sk = torch.zeros(grid * 128, device="cuda", dtype=torch.int32)
            decode_gpu(P, out, grid, sink=sk); torch.cuda.synchronize()
            need(sink_ref(ct, grid, sk), f"{nm} decode sink grid={grid} XOR matches")
        for M in (1, 5, 13, 16, 37, 64):
            x = torch.randn(M, K, generator=gen, device="cuda").to(torch.bfloat16)
            ref = ref_gemm(x, ct, St)
            for W in (P, Tw):
                for stages in (2, 3, 4):
                    T = W.T
                    for G in ((None, 3, T) if san else (None, 1, 3, max(1, T // 5), T)):
                        k = GEMV(W, M, stages=stages, G=G)
                        ok = True; errs = []
                        for rep in range(1 if san else 2):
                            y = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
                            k.call(x, y); torch.cuda.synchronize()
                            e = rel_err(y, ref); errs.append(e)
                            ok &= bool(torch.isfinite(y.float()).all()) and e < ERR_TOL
                        ok &= int(k.cnt.abs().sum()) == 0
                        need(ok, f"{nm} mode={k.mode} M={M} nt={k.nt} st={stages} G={k.G} occ={k.occ} err=" + ",".join(f"{e:.2e}" for e in errs))
        del P, Tw
    # FP8 libraries on a small real slice, through the wrappers the timing uses
    c_np = np.ascontiguousarray(gate_c[:1024, :1024]); s_np = np.ascontiguousarray(gate_s[:8, :8])
    ct = torch.from_numpy(c_np).cuda(); St = torch.from_numpy(s_np).cuda()
    for M in (1, 4, 16, 64, 2048):
        x = torch.randn(M, 1024, generator=gen, device="cuda").to(torch.bfloat16)
        x8, s = fp8_acts(x); ref = lib_ref(x8, s, ct, St)
        for lib in ("cutlass_sw128x16", "cutlass_sw128x32", "cutlass_ex67", "cutlass_128x128", "cublas_bw"):
            if lib.startswith("cutlass_sw") and M > 256: continue
            call, keep, M_run = lib_call(lib, x8, s, ct.view(torch.float8_e4m3fn), St, M, 1024, 1024)
            out = call(); torch.cuda.synchronize()
            e = rel_err(out[:M], ref)
            need(e < ERR_TOL, f"{lib} M={M} (M_run {M_run}) err={e:.2e}")
    if my_hash() != h0: need(False, "source changed during the check")
    if fails:
        print(f"CHECK FAILED ({len(fails)})", flush=True); raise SystemExit(1)
    say("CHECK PASSED")
    ledger_record()

def _xids():
    try:
        pci = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], capture_output=True, text=True).stdout
        pci = pci.strip().splitlines()[0].lower().split(":", 1)[1].split(".")[0]
    except Exception: pci = ""
    d = subprocess.run(["dmesg"], capture_output=True, text=True).stdout
    return sum(1 for l in d.splitlines() if "NVRM: Xid" in l and (not pci or f":{pci})" in l.lower()))

def bringup():
    # pass 1: `check` under compute-sanitizer memcheck ; pass 2 (only if clean and the source is
    # unchanged): `check` at full speed. Pattern of kernels/cb8f.py bringup().
    h0 = my_hash()
    say(f"PK3 BRINGUP hash {h0[:12]}: pass 1 (compute-sanitizer memcheck)")
    ext()                                                       # build outside the sanitizer
    x0 = _xids()
    env = dict(os.environ, HK_SANITIZE="1", PYTORCH_NO_CUDA_MEMORY_CACHING="1")
    cmd = [SAN_BIN, "--tool", "memcheck", "--check-tensor-ops", "yes", "--check-bulk-copy", "yes", "--check-warpgroup-mma", "yes",
           "--padding", "1024", "--report-api-errors", "no", "--require-cuda-init", "no", "--destroy-on-device-error", "context",
           "--error-exitcode", "97", "--print-limit", "50", "--target-processes", "all", sys.executable, os.path.abspath(__file__), "check"]
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout, flush=True)
    sums = re.findall(r"ERROR SUMMARY: (\d+) error", r.stdout)
    x1 = _xids()
    say(f"PK3 SANITIZE_END rc={r.returncode} summaries={len(sums)} nonzero={sum(1 for x in sums if x != '0')} xid {x0} -> {x1}")
    if r.returncode != 0 or not sums or any(x != "0" for x in sums) or x1 != x0:
        print("PK3 SANITIZE FAILED: pass 2 not run", flush=True); raise SystemExit(98)
    if my_hash() != h0: print("PK3 SANITIZE FAILED: source changed", flush=True); raise SystemExit(98)
    say("PK3 pass 2 (full speed)")
    os.environ["PK_SAN_OK"] = "1"
    check()

# ------------------------------------------------------------------------------------------------ measure
SHAPES = {"gu": (51200, 5120), "down": (5120, 25600)}

def gpu_tensors(layer, shape, need_twin=True):
    c, s = load(layer, shape)
    t0 = time.time(); enc = encode(c); t1 = time.time()
    P = Packed(c, s, enc=enc); t2 = time.time()
    say(f"  L{layer:03d} {shape}: encode {t1 - t0:.1f} s, host validate + decode check {t2 - t1:.1f} s, "
        f"{enc['stats']['bits_per_code']:.4f} bits/code, capb {P.capb}")
    Tw = Twin(c, s) if need_twin else None
    return c, s, enc, P, Tw

def measure_size(a):
    for layer in [int(l) for l in a.layers.split(",")]:
        for name in ("gate", "up", "down", "gu"):
            c, s = load(layer, name)
            t0 = time.time(); enc = encode(c); maxblk = validate(enc); bad = host_decode_check(enc, c)
            st = dict(enc["stats"]); st.update(part="size", layer=layer, name=name, host_bad=list(bad), max_block_checked=maxblk,
                                                lens=enc["lens"].tolist(), enc_s=time.time() - t0, tag=a.tag, **stamp())
            log([st], "size.jsonl")
            say(f"L{layer:03d} {name}: {st['bits_per_code']:.4f} bits/code (H byte {st['H_byte_bits_per_code']:.4f}, "
                f"H exp {st['H_exp_bits_per_code']:.4f}, Huffman {st['huff_bits_per_code']:.4f}), host check {bad}")

def measure_lossless(a):
    torch = torch_mod()
    for layer in [int(l) for l in a.layers.split(",")]:
        for name in ("gate", "up", "down", "gu"):
            c, s = load(layer, name)
            enc = encode(c); P = Packed(c, s, enc=enc)
            ct = torch.from_numpy(c).cuda()
            out = torch.zeros_like(ct); decode_gpu(P, out, dec_grid(P)); torch.cuda.synchronize()
            eq = bool(torch.equal(out, ct)); nd = int((out != ct).sum())
            log([dict(part="lossless", layer=layer, name=name, N=P.N, K=P.K, equal=eq, ndiff=nd, grid=dec_grid(P), tag=a.tag, **stamp())],
                "lossless.jsonl")
            say(f"L{layer:03d} {name}: GPU decode bit-exact {eq} (differing bytes {nd})")
            del P, ct, out; torch.cuda.empty_cache()

def measure_decode(a):
    torch = torch_mod()
    gpu = torch.cuda.get_device_name(0)
    for shape in a.shapes.split(","):
        c, s, enc, P, _ = gpu_tensors(a.layer, shape, need_twin=False)
        ct = torch.from_numpy(c).cuda(); out = torch.zeros_like(ct)
        occ = dec_occ(P); fns, info = {}, {}
        for gm in (1, 2, 4, 8):
            grid = nsm() * min(gm, occ)
            out.zero_(); decode_gpu(P, out, grid); torch.cuda.synchronize()
            ok = bool(torch.equal(out, ct))
            name = f"decode_g{grid}"
            info[name] = dict(ok=ok, grid=grid, occ=occ)
            if ok: fns[name] = (lambda grid=grid: decode_gpu(P, out, grid))
        for gm in (4, 8):
            grid = nsm() * min(gm, occ); sk = torch.zeros(grid * 128, device="cuda", dtype=torch.int32)
            decode_gpu(P, out, grid, sink=sk); torch.cuda.synchronize()
            name = f"sink_g{grid}"; info[name] = dict(ok=sink_ref(ct, grid, sk), grid=grid, occ=occ)
            if info[name]["ok"]: fns[name] = (lambda grid=grid, sk=sk: decode_gpu(P, out, grid, sink=sk))
        fns["copy_u8"] = lambda: out.copy_(ct)                     # context: a plain u8 copy of the same output
        info["copy_u8"] = dict(ok=True)
        res = bench(fns, reps=a.reps_dec, rounds=a.rounds)
        rows = []
        inb = P.Eb + P.R.numel() + P.toff.numel() * 4
        for name, t in res.items():
            rbytes = inb if name.startswith(("decode", "sink")) else P.N * P.K
            rows.append(dict(part="decode", layer=a.layer, shape=shape, N=P.N, K=P.K, kernel=name, **t, **info[name],
                             codes_per_s=P.N * P.K / t["us"] * 1e6, out_GBps=P.N * P.K / t["us"] / 1e3,
                             in_GBps=rbytes / t["us"] / 1e3,
                             total_GBps=(rbytes + (0 if name.startswith("sink") else P.N * P.K)) / t["us"] / 1e3,
                             gpu=gpu, tag=a.tag, **stamp()))
            say(f"  {shape} {name:14s} {t['us']:9.1f} us (p10 {t['p10']:.1f} p90 {t['p90']:.1f})  "
                f"{rows[-1]['codes_per_s'] / 1e9:.1f} G codes/s, out {rows[-1]['out_GBps']:.0f} GB/s, in+out {rows[-1]['total_GBps']:.0f} GB/s")
        log(rows, "decode.jsonl")
        del P, ct, out, fns; torch.cuda.empty_cache()

def measure_gemv(a):
    torch = torch_mod(); F8 = torch.float8_e4m3fn
    gpu = torch.cuda.get_device_name(0)
    for shape in a.shapes.split(","):
        c, s, enc, P, Tw = gpu_tensors(a.layer, shape)
        N, K = c.shape
        ct = torch.from_numpy(c).cuda(); St = P.S; W8 = ct.view(F8)
        gen = torch.Generator(device="cuda"); gen.manual_seed(103)
        for M in [int(m) for m in a.Ms.split(",")]:
            x = torch.randn(M, K, generator=gen, device="cuda").to(torch.bfloat16)
            ref = ref_gemm(x, ct, St)
            x8, sx = fp8_acts(x); rl = lib_ref(x8, sx, ct, St)
            fns, info, keep = {}, {}, []
            for W, wn in ((P, "packed"), (Tw, "twin")):
                for stages in (2, 3, 4):
                    try: k = GEMV(W, M, stages=stages)
                    except (ValueError, RuntimeError) as ex:
                        say(f"  {shape} M={M} {wn}_s{stages}: not run ({ex})"); continue
                    y = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
                    k.call(x, y); torch.cuda.synchronize(); e1 = rel_err(y, ref)
                    k.call(x, y); torch.cuda.synchronize(); e2 = rel_err(y, ref)
                    ok = e1 < ERR_TOL and e2 < ERR_TOL and int(k.cnt.abs().sum()) == 0
                    name = f"{wn}_s{stages}"
                    info[name] = dict(err=max(e1, e2), ok=ok, G=k.G, occ=k.occ, nt=k.nt, M_run=M)
                    say(f"  {shape} M={M} {name}: err {e1:.2e} {e2:.2e} G={k.G} occ={k.occ} ok={ok}")
                    if ok: fns[name] = (lambda k=k, x=x, y=y: k.call(x, y)); keep.append((k, y))
            for lib in ("cutlass_sw128x16", "cutlass_sw128x32", "cublas_bw", "cublas_pt"):
                call, kp, M_run = lib_call(lib, x8, sx, W8, St, M, N, K)
                out = call(); torch.cuda.synchronize()
                if lib == "cublas_pt":
                    refp = ref_gemm(x8.float(), ct, torch.ones_like(St)); e = rel_err(out[:M], refp)
                else: e = rel_err(out[:M], rl)
                ok = e < ERR_TOL; info[lib] = dict(err=e, ok=ok, M_run=M_run)
                say(f"  {shape} M={M} {lib}: err {e:.2e} M_run={M_run} ok={ok}")
                if ok: fns[lib] = call; keep.append(kp)
            res = bench(fns, reps=a.reps, rounds=a.rounds)
            rows = []
            for name, t in res.items():
                wbytes = (P.Eb + P.R.numel() + 4 * P.toff.numel() + 4 * St.numel()) if name.startswith("packed") else N * K + 4 * St.numel()
                rows.append(dict(part="gemv", layer=a.layer, shape=shape, N=N, K=K, M=M, kernel=name, **t, **info[name],
                                 weight_bytes=wbytes, weight_TBps=wbytes / t["us"] / 1e6, codes_TBps=N * K / t["us"] / 1e6,
                                 reps=a.reps, gpu=gpu, tag=a.tag, **stamp()))
                say(f"  {shape} M={M:3d} {name:18s} {t['us']:8.2f} us  (p10 {t['p10']:.2f} p90 {t['p90']:.2f})  "
                    f"{rows[-1]['weight_TBps']:.2f} TB/s bytes read, {rows[-1]['codes_TBps']:.2f} T codes/s")
            log(rows, "gemv.jsonl")
            del keep, fns; torch.cuda.empty_cache()
        del P, Tw, ct; torch.cuda.empty_cache()

def measure_prefill(a):
    torch = torch_mod(); F8 = torch.float8_e4m3fn
    gpu = torch.cuda.get_device_name(0)
    for shape in a.shapes.split(","):
        c, s, enc, P, _ = gpu_tensors(a.layer, shape, need_twin=False)
        N, K = c.shape
        ct = torch.from_numpy(c).cuda(); St = P.S
        dec = torch.zeros_like(ct); grid = dec_grid(P)
        decode_gpu(P, dec, grid); torch.cuda.synchronize()
        exact = bool(torch.equal(dec, ct)); say(f"  {shape}: decode bit-exact {exact}")
        if not exact: raise SystemExit("decode not exact")
        W8 = ct.view(F8); D8 = dec.view(F8)
        gen = torch.Generator(device="cuda"); gen.manual_seed(203)
        for M in [int(m) for m in a.Ms.split(",")]:
            x = torch.randn(M, K, generator=gen, device="cuda").to(torch.bfloat16)
            x8, sx = fp8_acts(x)
            cols = 4096
            xd = (x8.float().view(M, -1, 128) * sx[..., None]).view(M, -1)
            rl = xd @ deq_rows(ct, St, 0, cols).t()
            fns, info, keep = {}, {}, []
            fns["decode"] = lambda: decode_gpu(P, dec, grid); info["decode"] = dict(err=0.0, ok=True, grid=grid)
            for lib in ("cublas_bw", "cutlass_ex67", "cutlass_128x128"):
                call, kp, M_run = lib_call(lib, x8, sx, W8, St, M, N, K)
                out = call(); torch.cuda.synchronize(); e = rel_err(out[:M, :cols], rl)
                callp, kpp, _ = lib_call(lib, x8, sx, D8, St, M, N, K)       # the same GEMM on the decoded codes
                outp = callp(); torch.cuda.synchronize(); ep = rel_err(outp[:M, :cols], rl)
                same = bool(torch.equal(out, outp))
                ok = e < ERR_TOL and ep < ERR_TOL and same
                info[lib] = dict(err=e, ok=ok, M_run=M_run); info[f"decode+{lib}"] = dict(err=ep, ok=ok, M_run=M_run, same_as_plain=same)
                say(f"  {shape} M={M} {lib}: err {e:.2e}, on decoded codes {ep:.2e}, outputs identical {same}")
                if ok:
                    fns[lib] = call; fns[f"decode+{lib}"] = (lambda callp=callp: (decode_gpu(P, dec, grid), callp()))
                    keep += [kp, kpp]
            reps = 3 if M <= 2048 else 1
            res = bench(fns, reps=reps, rounds=a.rounds)
            rows = []
            for name, t in res.items():
                rows.append(dict(part="prefill", layer=a.layer, shape=shape, N=N, K=K, M=M, kernel=name, **t, **info[name],
                                 TFLOPS=(2.0 * M * N * K / t["us"] / 1e6 if name != "decode" else None),
                                 reps=reps, gpu=gpu, tag=a.tag, **stamp()))
                say(f"  {shape} M={M:5d} {name:24s} {t['us']:10.1f} us  (p10 {t['p10']:.1f} p90 {t['p90']:.1f})")
            log(rows, "prefill.jsonl")
            del keep, fns; torch.cuda.empty_cache()
        del P, ct, dec; torch.cuda.empty_cache()

def measure(a):
    if a.part != "size" and not ledger_ok():
        print(f"REFUSED: pk3 source {my_hash()[:12]} has no sanitized bring-up pass; run pk3.py bringup"); raise SystemExit(7)
    if a.part != "size":
        torch = torch_mod(); torch.backends.cuda.matmul.allow_tf32 = False
        say(f"MEASURE pk3 {my_hash()[:12]} part={a.part} tag={a.tag} gpu={torch.cuda.get_device_name(0)}")
    {"size": measure_size, "lossless": measure_lossless, "decode": measure_decode, "gemv": measure_gemv,
     "prefill": measure_prefill}[a.part](a)
    say("MEASURE done")

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "hosttest":
    t0 = time.time()
    c, s = load(int(sys.argv[2]) if len(sys.argv) > 2 else 0, sys.argv[3] if len(sys.argv) > 3 else "down")
    say("loaded", c.shape, f"{time.time() - t0:.1f}s")
    enc = encode(c); say("encoded", f"{time.time() - t0:.1f}s"); print(json.dumps(enc["stats"], indent=1))
    print("lens", enc["lens"].tolist())
    say("validate max block", validate(enc), f"{time.time() - t0:.1f}s")
    say("host decode check (bad sym, bad len, bad raw)", host_decode_check(enc, c), f"{time.time() - t0:.1f}s")
    raise SystemExit(0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "bringup", "measure"))
    ap.add_argument("--part", choices=("size", "lossless", "decode", "gemv", "prefill"), default="gemv")
    ap.add_argument("--shapes", default="gu,down")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--layers", default="0")
    ap.add_argument("--Ms", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--reps_dec", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=31)
    a = ap.parse_args()
    if a.Ms is None: a.Ms = "1,4,16,64" if a.part == "gemv" else "2048,8192"
    if a.mode == "check": check()
    elif a.mode == "bringup": bringup()
    else: measure(a)
