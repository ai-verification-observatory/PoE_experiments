# pk4 (2026-11-14 17:20 CET): format PK4 = lossless packed E4M3 codes for the
# PREFILL path only (one standalone decode pass per layer: packed -> plain E4M3 codes in an HBM scratch buffer, then the
# unchanged FP8 GEMM). Notes and numbers: README.md. Reuses pk3's data loader, Huffman construction
# (package-merge), timing harness and FP8 library wrappers (imported read-only; pk3 itself is unchanged).
#
# PK4 format (per tensor W [N, K] of E4M3 codes, N % 128 == K % 128 == 0; scales unchanged, one FP32 per 128 x 128 tile):
#   * One canonical Huffman code per tensor over the whole byte (254 finite E4M3 codes), code length capped at 14 bits
#     (package-merge), so one 14-bit table lookup decodes exactly one code. Decoder LUT: 16384 u16 = byte | length << 8.
#     Stored per tensor: the 256 code lengths (256 bytes); the LUT is rebuilt from them.
#   * Unit: one 128 x 128 tile, decoded by one warp. Chain of lane l (0..31): 512 codes, code i = 16 j + c (j = 0..31,
#     c = 0..15) is (row 4 j + (l >> 3), k = 16 (l & 7) + c) of the tile.
#   * Stream p = 0..15 holds the chains of lanes 2 p (written forward from the stream start, codes bit-reversed so that
#     the first code bit is the lowest: LSB-first) and 2 p + 1 (written backward from the stream end, code bits MSB-first
#     downward). Stream length in bytes = ceil((bits of both chains) / 8), raised to the tile's base if needed (below).
#   * Tile block: header (18 bytes: u16 base, then 16 u8 deltas; stream p has base + delta_p bytes; base = max(min
#     length, max length - 255), shorter streams are padded with zero bytes in the middle), then the 16 streams back to
#     back. No alignment: blocks start at any byte. Tile offsets: u32 per tile (+1), tile-major (row tile, k tile).
#   * Bits above the byte entropy: Huffman redundancy (capped), stream byte padding, base padding (rare), headers,
#     tile offsets, table.
# Kernel (pk4_kernels.cu): p4_decode (packed -> row-major E4M3 codes [N, K]; sink mode: XOR-reduce, no stores).
#
#   python memory_challenges/committed_formats/packed/pk4.py bringup     (compute-sanitizer pass, then full speed)
#   python memory_challenges/committed_formats/packed/pk4.py measure --part lossless|decode|prefill|overlap --tag T
#   python memory_challenges/committed_formats/packed/pk4.py measure --part size --layers 0,63,127 --tag T          (CPU only)
import os, sys, json, time, argparse, subprocess, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pk3                                                     # read-only reuse: load, pm_lengths, canonical, bitrev, bench, libs
from pk3 import say, load, tiles, pm_lengths, canonical, bitrev, bench, fp8_acts, lib_call, deq_rows, ref_gemm, rel_err, lib_ref

RESULTS = os.path.join(HERE, "results")
JOB = os.environ.get("SLURM_JOB_ID", "local")
SAN_BIN = pk3.SAN_BIN
LMAX = 14
LUTN = 1 << LMAX
HDR = 18
NS = 16                       # streams per tile
CH = 2000                     # tiles per encoder chunk (memory bound on the host)
EPAD = 64                     # zero bytes after the stream data in the E buffer (>= 32, launcher check)
THREADS = 256

def my_hash():
    # sha256 of this module and its sibling files <module>_* (its kernels), recorded in the result rows
    import glob, hashlib
    d, m = os.path.dirname(os.path.abspath(__file__)), os.path.splitext(os.path.basename(__file__))[0]
    h = hashlib.sha256()
    for f in sorted(f for f in [f"{d}/{m}.py"] + glob.glob(f"{d}/{m}_*") if os.path.isfile(f)):
        with open(f, "rb") as fh: h.update(fh.read())
    return h.hexdigest()

# ------------------------------------------------------------------------------------------------ chain order
def chain_index():
    # (32 lanes, 512 codes) -> index row * 128 + k inside a tile
    l = np.arange(32)[:, None]; i = np.arange(512)[None, :]
    j, c = i >> 4, i & 15
    return (4 * j + (l >> 3)) * 128 + 16 * (l & 7) + c

def chains(codes_tiles):
    # [T, 128, 128] -> [T, 32, 512] in chain order
    t = codes_tiles.reshape(-1, 128 * 128)
    return np.take(t, chain_index().reshape(-1), axis=1).reshape(-1, 32, 512)

# ------------------------------------------------------------------------------------------------ code construction
def make_table(freq):
    lens = pm_lengths(freq, LMAX)
    kraft = sum(2.0 ** -int(l) for l in lens if l > 0)
    if abs(kraft - 1.0) > 1e-12: raise ValueError(f"code not complete (Kraft {kraft})")
    cv = canonical(lens)
    rcode = np.array([bitrev(int(cv[s]), int(lens[s])) if lens[s] else 0 for s in range(256)], dtype=np.int64)
    lut = np.zeros(LUTN, dtype=np.uint16); filled = np.zeros(LUTN, dtype=bool)
    for s in range(256):
        l = int(lens[s])
        if not l: continue
        idx = rcode[s] + (np.arange(1 << (LMAX - l)) << l)
        if filled[idx].any(): raise ValueError("LUT overlap")
        lut[idx] = s | (l << 8); filled[idx] = True
    if not filled.all(): raise ValueError("LUT incomplete")
    return lens, rcode, lut, cv

# ------------------------------------------------------------------------------------------------ encode (host)
def encode(codes):
    """PK4-encode codes [N, K] (uint8 E4M3). Returns dict of numpy arrays and size statistics."""
    N, K = codes.shape
    if N % 128 or K % 128: raise ValueError("shape")
    if ((codes == 0x7F) | (codes == 0xFF)).any(): raise ValueError("NaN codes")
    freq = np.bincount(codes.reshape(-1), minlength=256).astype(np.int64)
    lens, rcode, lut, cv = make_table(freq)
    lens16 = lens.astype(np.int16)
    tl = tiles(codes)                                               # view [T, 128, 128]
    T = tl.shape[0]
    blocks, sizes = [], np.zeros(T, np.int64)
    st = dict(stream_bits=0, lane_pad_bits=0, base_pad_bits=0)
    for c0 in range(0, T, CH):
        ch = chains(np.ascontiguousarray(tl[c0:c0 + CH]))           # [Tc, 32, 512] uint8
        Tc = ch.shape[0]
        L = lens16[ch]                                               # [Tc, 32, 512] bits per code
        LF, LB = L[:, 0::2].astype(np.int64), L[:, 1::2].astype(np.int64)   # [Tc, 16, 512]
        bits = LF.sum(-1) + LB.sum(-1)                               # [Tc, 16]
        slen = (bits + 7) // 8
        base = np.maximum(slen.min(1), slen.max(1) - 255)            # [Tc]
        if (base > 65535).any(): raise ValueError("stream too long for a u16 base")
        slen2 = np.maximum(slen, base[:, None]); d = slen2 - base[:, None]
        st["stream_bits"] += int(bits.sum()); st["lane_pad_bits"] += int((slen * 8 - bits).sum())
        st["base_pad_bits"] += int(((slen2 - slen) * 8).sum())
        blk = HDR + slen2.sum(1)                                     # [Tc]
        bstart = np.concatenate([[0], np.cumsum(blk)[:-1]])          # chunk-relative block starts
        sstart = bstart[:, None] + HDR + np.concatenate([np.zeros((Tc, 1), np.int64), np.cumsum(slen2, 1)[:, :-1]], 1)
        send = sstart + slen2
        nb = int(blk.sum())
        posF = sstart[:, :, None] * 8 + np.concatenate([np.zeros((Tc, 16, 1), np.int64), np.cumsum(LF, -1)[:, :, :-1]], -1)
        posB = send[:, :, None] * 8 - np.concatenate([np.zeros((Tc, 16, 1), np.int64), np.cumsum(LB, -1)[:, :, :-1]], -1) - LB
        del LF, LB, L
        chi = ch.astype(np.int64)
        valF = rcode[chi[:, 0::2]]; valB = cv[chi[:, 1::2]]
        E = np.zeros(nb + 3, dtype=np.int64)
        for pos, val in ((posF, valF), (posB, valB)):
            v = (val << (pos & 7)).reshape(-1); bi = (pos >> 3).reshape(-1)
            for j in range(3):
                E += np.bincount(bi + j, weights=((v >> (8 * j)) & 255).astype(np.float64), minlength=nb + 3)[:nb + 3].astype(np.int64)
        del posF, posB, valF, valB, chi
        if E.max() > 255 or E[nb:].any(): raise ValueError("bit overlap / overflow")
        E = E[:nb].astype(np.uint8)
        hdr = np.zeros((Tc, HDR), dtype=np.uint8)
        hdr[:, 0] = base & 255; hdr[:, 1] = base >> 8; hdr[:, 2:] = d.astype(np.uint8)
        E[(bstart[:, None] + np.arange(HDR)[None, :]).reshape(-1)] = hdr.reshape(-1)
        blocks.append(E); sizes[c0:c0 + Tc] = blk
    Eb = int(sizes.sum())
    if Eb >= 2 ** 32: raise ValueError("stream data too large for u32 offsets")
    toff = np.zeros(T + 1, dtype=np.int64); toff[1:] = np.cumsum(sizes)
    nE = (Eb + EPAD + 15) // 16 * 16
    Ebuf = np.zeros(nE, dtype=np.uint8); Ebuf[:Eb] = np.concatenate(blocks)
    hb = freq / freq.sum()
    st.update(N=N, K=K, T=T, codes=N * K, exp_bytes=Eb, off_bytes=4 * (T + 1), table_bytes=256, hdr_bytes=HDR * T,
              max_len=int(lens.max()), min_len=int(lens[lens > 0].min()), max_block=int(sizes.max()))
    st["H_byte_bits_per_code"] = float(-(hb[hb > 0] * np.log2(hb[hb > 0])).sum())
    st["huff_bits_per_code"] = float((freq * lens).sum() / (N * K))
    st["total_bytes"] = Eb + 4 * (T + 1) + 256
    st["bits_per_code"] = 8.0 * st["total_bytes"] / (N * K)
    return dict(E=Ebuf, Eb=Eb, toff=toff.astype(np.uint32), lut=lut, lens=lens, stats=st, N=N, K=K, T=T)

def validate(enc):
    """Structural checks of every offset and header before any launch."""
    E, Eb, toff, T = enc["E"], enc["Eb"], enc["toff"].astype(np.int64), enc["T"]
    if toff.size != T + 1 or toff[0] != 0 or toff[-1] != Eb: raise ValueError("toff ends")
    if E.size % 16 or E.size < Eb + 32 or E[Eb:].any(): raise ValueError("E padding")
    d = np.diff(toff)
    if (d < HDR).any(): raise ValueError("toff monotone")
    h = E[toff[:T, None] + np.arange(HDR)[None, :]].astype(np.int64)
    base = h[:, 0] | (h[:, 1] << 8); sl = base[:, None] + h[:, 2:]
    if (HDR + sl.sum(1) != d).any(): raise ValueError("block lengths")
    if (sl < 1).any(): raise ValueError("stream lengths")
    lut = enc["lut"].astype(np.int64)
    if lut.size != LUTN or ((lut >> 8) < 1).any() or ((lut >> 8) > LMAX).any(): raise ValueError("lut")
    return int(d.max())

def host_decode_check(enc, codes):
    """Decode every chain on the host exactly as the kernel reads it and compare with the original codes.
    Returns (wrong codes, bad stream ends)."""
    E = np.concatenate([enc["E"], np.zeros(8, np.uint8)]).astype(np.int64)
    toff, T, lut = enc["toff"].astype(np.int64), enc["T"], enc["lut"].astype(np.int64)
    rev = np.array([bitrev(i, LMAX) for i in range(LUTN)], dtype=np.int64)
    tl = tiles(codes)
    bad = bad_end = 0
    for c0 in range(0, T, CH):
        ch = chains(np.ascontiguousarray(tl[c0:c0 + CH])); Tc = ch.shape[0]
        b0 = toff[c0:c0 + Tc]
        h = E[b0[:, None] + np.arange(HDR)[None, :]]
        base = h[:, 0] | (h[:, 1] << 8); sl = base[:, None] + h[:, 2:]
        ss = b0[:, None] + HDR + np.concatenate([np.zeros((Tc, 1), np.int64), np.cumsum(sl, 1)[:, :-1]], 1)
        se = ss + sl
        pos = (ss * 8).reshape(-1); tpos = (se * 8).reshape(-1)
        cf = ch[:, 0::2].reshape(-1, 512); cb = ch[:, 1::2].reshape(-1, 512)
        for i in range(512):
            b = pos >> 3
            v = ((E[b] | (E[b + 1] << 8) | (E[b + 2] << 16)) >> (pos & 7)) & (LUTN - 1)
            ent = lut[v]
            bad += int(((ent & 255) != cf[:, i]).sum()); pos = pos + (ent >> 8)
            q = tpos - LMAX; b = q >> 3
            v = ((E[b] | (E[b + 1] << 8) | (E[b + 2] << 16)) >> (q & 7)) & (LUTN - 1)
            ent = lut[rev[v]]
            bad += int(((ent & 255) != cb[:, i]).sum()); tpos = tpos - (ent >> 8)
        bad_end += int(((pos > tpos) | (pos < (ss * 8).reshape(-1)) | (tpos > (se * 8).reshape(-1))).sum())
    return bad, bad_end

# ------------------------------------------------------------------------------------------------ GPU side
_EXT = None
def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        h = my_hash()[:10]
        bd = os.path.join(HERE, "build", f"pk4_{h}"); os.makedirs(bd, exist_ok=True)
        src = open(os.path.join(HERE, "pk4_kernels.cu")).read()
        _EXT = load_inline(
            f"pk4_{h}",
            cpp_sources="int64_t decode(int64_t E, int64_t nE, int64_t toff, int64_t ntoff, int64_t lut, int64_t nlut, int64_t out, "
                        "int64_t nout, int64_t N, int64_t K, int64_t Eb, int64_t grid, int64_t stream, int64_t occ, int64_t sinkbuf, "
                        "int64_t nsink, int64_t sink);\n",
            cuda_sources=src, functions=["decode"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"],
            build_directory=bd, verbose=False)
    return _EXT

def torch_mod():
    import torch
    return torch
def stream():
    return torch_mod().cuda.current_stream().cuda_stream
def nsm():
    return torch_mod().cuda.get_device_properties(0).multi_processor_count

class P4:
    """A PK4 tensor on the GPU (validated and host-decoded first)."""
    def __init__(self, codes, scales, enc=None, host_check=True):
        torch = torch_mod()
        enc = enc if enc is not None else encode(codes)
        self.maxblk = validate(enc)
        if host_check:
            bad = host_decode_check(enc, codes)
            if any(bad): raise ValueError(f"host decode check failed {bad}")
        self.N, self.K, self.T, self.Eb = enc["N"], enc["K"], enc["T"], enc["Eb"]
        self.stats = enc["stats"]
        self.E = torch.from_numpy(enc["E"]).cuda()
        self.toff = torch.from_numpy(enc["toff"].view(np.int32)).cuda()
        self.lut = torch.from_numpy(enc["lut"].view(np.int16)).cuda()
        self.S = torch.from_numpy(np.ascontiguousarray(scales, dtype=np.float32)).cuda()
        for t in (self.E, self.toff, self.lut, self.S):
            if t.data_ptr() % 16 or not t.is_contiguous(): raise ValueError("alignment")
        self.in_bytes = self.Eb + 4 * (self.T + 1) + 2 * LUTN

def dec_occ():
    return int(ext().decode(*([0] * 13), 1, 0, 0, 0))

def decode_gpu(W, out, grid, sink=None, strm=None):
    torch = torch_mod()
    if sink is not None and (sink.dtype != torch.int32 or sink.numel() < grid * THREADS or not sink.is_contiguous() or sink.data_ptr() % 16):
        raise ValueError("sink must be int32 with >= grid * 256 elements")
    if out.dtype != torch.uint8 or tuple(out.shape) != (W.N, W.K) or not out.is_contiguous() or out.data_ptr() % 16:
        raise ValueError("out must be (N, K) uint8 contiguous")
    rc = ext().decode(W.E.data_ptr(), W.E.numel(), W.toff.data_ptr(), W.toff.numel(), W.lut.data_ptr(), W.lut.numel(),
                      out.data_ptr(), out.numel(), W.N, W.K, W.Eb, grid, strm if strm is not None else stream(), 0,
                      sink.data_ptr() if sink is not None else 0, sink.numel() if sink is not None else 0, 1 if sink is not None else 0)
    if rc: raise RuntimeError(f"pk4 decode: launcher refused ({rc})")
    return out

def grids():
    # CTAs per SM 1..occupancy (8 warps each)
    occ = dec_occ()
    return [nsm() * g for g in range(1, occ + 1)]

def sink_ok(ct, sk):
    torch = torch_mod()
    ref = int(np.bitwise_xor.reduce(ct.contiguous().view(torch.int32).reshape(-1).cpu().numpy()))
    return ref == int(np.bitwise_xor.reduce(sk.cpu().numpy()))

# ------------------------------------------------------------------------------------------------ check (bring-up)
def ledger_record():
    # the bring-up passed (the original cluster also recorded it in a ledger that gated timing; not part of this repository)
    print(f"   BRINGUP PASS: pk4 {my_hash()[:12]}", flush=True)

def ledger_ok():
    return True

def check():
    torch = torch_mod()
    h0 = my_hash()
    san = os.environ.get("HK_SANITIZE") == "1"
    say(f"CHECK pk4 hash {h0[:12]} sanitizer={san}")
    fails = []
    def need(ok, what):
        print(("   ok   " if ok else "   FAIL ") + what, flush=True)
        if not ok: fails.append(what)
    gate_c, gate_s = load(0, "gate")
    down_c, down_s = load(0, "down")
    allc = np.array([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=np.uint8)
    rng = np.random.default_rng(5)
    ac = rng.permutation(np.resize(allc, 512 * 1024)).reshape(512, 1024)
    cases = [("gate", gate_c[:512, :1024], gate_s[:4, :8]), ("down", down_c[:256, :6400], down_s[:2, :50]),
             ("gate", gate_c[:4096, :256], gate_s[:32, :2]), ("one tile", gate_c[:128, :128], gate_s[:1, :1]),
             ("allcodes", ac, (0.01 + 0.02 * rng.random((4, 8))).astype(np.float32)),
             ("down L0 full", down_c, down_s), ("gu L0 full", None, None)]
    gl = grids()
    say(f"occupancy {dec_occ()} CTAs/SM; timing grids {gl}")
    for nm, c_np, s_np in cases:
        if nm == "gu L0 full": c_np, s_np = load(0, "gu")
        c_np = np.ascontiguousarray(c_np); s_np = np.ascontiguousarray(s_np)
        N, K = c_np.shape
        P = P4(c_np, s_np)
        need(True, f"{nm} N={N} K={K}: host validate + host decode check passed, {P.stats['bits_per_code']:.4f} bits/code")
        ct = torch.from_numpy(c_np).cuda()
        gs = sorted(set([1, 3] + gl)) if N * K <= 1 << 24 else sorted(set([gl[0], gl[-1]] + ([] if san else gl)))
        for grid in gs:
            out = torch.zeros(N, K, device="cuda", dtype=torch.uint8)
            decode_gpu(P, out, grid); torch.cuda.synchronize()
            need(bool(torch.equal(out, ct)), f"{nm} decode grid={grid} bit-exact")
            sk = torch.zeros(grid * THREADS, device="cuda", dtype=torch.int32)
            decode_gpu(P, out, grid, sink=sk); torch.cuda.synchronize()
            need(sink_ok(ct, sk), f"{nm} decode sink grid={grid} XOR matches")
            del out, sk
        # side-stream decode (overlap path), concurrent with a copy on the main stream
        s2 = torch.cuda.Stream()
        out = torch.zeros(N, K, device="cuda", dtype=torch.uint8); junk = torch.empty_like(ct)
        s2.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s2): decode_gpu(P, out, gl[-1])
        junk.copy_(ct); torch.cuda.current_stream().wait_stream(s2); torch.cuda.synchronize()
        need(bool(torch.equal(out, ct)), f"{nm} decode on a second stream bit-exact")
        del P, ct, out, junk; torch.cuda.empty_cache()
    # FP8 libraries on a small real slice, through the wrappers the prefill timing uses
    gen = torch.Generator(device="cuda"); gen.manual_seed(1)
    c_np = np.ascontiguousarray(gate_c[:1024, :1024]); s_np = np.ascontiguousarray(gate_s[:8, :8])
    ct = torch.from_numpy(c_np).cuda(); St = torch.from_numpy(s_np).cuda()
    for M in (2048, 8192):
        x = torch.randn(M, 1024, generator=gen, device="cuda").to(torch.bfloat16)
        x8, s = fp8_acts(x); ref = lib_ref(x8, s, ct, St)
        for lib in ("cutlass_ex67", "cutlass_128x128", "cublas_bw"):
            call, keep, M_run = lib_call(lib, x8, s, ct.view(torch.float8_e4m3fn), St, M, 1024, 1024)
            out = call(); torch.cuda.synchronize()
            e = rel_err(out[:M], ref)
            need(e < pk3.ERR_TOL, f"{lib} M={M} (M_run {M_run}) err={e:.2e}")
    if my_hash() != h0: need(False, "source changed during the check")
    if fails:
        print(f"CHECK FAILED ({len(fails)})", flush=True); raise SystemExit(1)
    say("CHECK PASSED")
    ledger_record()

def bringup():
    # pass 1: `check` under compute-sanitizer memcheck (pk3's flags); pass 2 (only if clean and the source is unchanged):
    # `check` at full speed.
    h0 = my_hash()
    say(f"PK4 BRINGUP hash {h0[:12]}: pass 1 (compute-sanitizer memcheck)")
    ext()                                                       # build outside the sanitizer
    x0 = pk3._xids()
    env = dict(os.environ, HK_SANITIZE="1", PYTORCH_NO_CUDA_MEMORY_CACHING="1")
    cmd = [SAN_BIN, "--tool", "memcheck", "--check-tensor-ops", "yes", "--check-bulk-copy", "yes", "--check-warpgroup-mma", "yes",
           "--padding", "1024", "--report-api-errors", "no", "--require-cuda-init", "no", "--destroy-on-device-error", "context",
           "--error-exitcode", "97", "--print-limit", "50", "--target-processes", "all", sys.executable, os.path.abspath(__file__), "check"]
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout, flush=True)
    sums = re.findall(r"ERROR SUMMARY: (\d+) error", r.stdout)
    x1 = pk3._xids()
    say(f"PK4 SANITIZE_END rc={r.returncode} summaries={len(sums)} nonzero={sum(1 for x in sums if x != '0')} xid {x0} -> {x1}")
    if r.returncode != 0 or not sums or any(x != "0" for x in sums) or x1 != x0:
        print("PK4 SANITIZE FAILED: pass 2 not run", flush=True); raise SystemExit(98)
    if my_hash() != h0: print("PK4 SANITIZE FAILED: source changed", flush=True); raise SystemExit(98)
    say("PK4 pass 2 (full speed)")
    os.environ["PK_SAN_OK"] = "1"
    check()

# ------------------------------------------------------------------------------------------------ measure
def log(rows, fname):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, fname), "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")

def stamp(): return dict(job=JOB, hash=my_hash()[:12], time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

def gpu_tensor(layer, shape):
    c, s = load(layer, shape)
    t0 = time.time(); enc = encode(c); t1 = time.time()
    P = P4(c, s, enc=enc); t2 = time.time()
    say(f"  L{layer:03d} {shape}: encode {t1 - t0:.1f} s, host validate + decode check {t2 - t1:.1f} s, "
        f"{enc['stats']['bits_per_code']:.4f} bits/code")
    return c, s, P

def measure_size(a):
    for layer in [int(l) for l in a.layers.split(",")]:
        for name in ("gate", "up", "down", "gu"):
            c, s = load(layer, name)
            t0 = time.time(); enc = encode(c); maxblk = validate(enc); bad = host_decode_check(enc, c)
            st = dict(enc["stats"]); st.update(part="size", layer=layer, name=name, host_bad=list(bad), max_block_checked=maxblk,
                                                lens=enc["lens"].tolist(), enc_s=time.time() - t0, tag=a.tag, **stamp())
            log([st], "pk4_size.jsonl")
            say(f"L{layer:03d} {name}: {st['bits_per_code']:.4f} bits/code (H byte {st['H_byte_bits_per_code']:.4f}, "
                f"Huffman {st['huff_bits_per_code']:.4f}), host check {bad}")

def measure_lossless(a):
    torch = torch_mod()
    for layer in [int(l) for l in a.layers.split(",")]:
        for name in ("gate", "up", "down", "gu"):
            c, s, P = gpu_tensor(layer, name)
            ct = torch.from_numpy(c).cuda(); grid = grids()[-1] if a.grid is None else a.grid
            out = torch.zeros_like(ct); decode_gpu(P, out, grid); torch.cuda.synchronize()
            eq = bool(torch.equal(out, ct)); nd = int((out != ct).sum())
            log([dict(part="lossless", layer=layer, name=name, N=P.N, K=P.K, equal=eq, ndiff=nd, grid=grid, tag=a.tag, **stamp())],
                "pk4_lossless.jsonl")
            say(f"L{layer:03d} {name}: GPU decode bit-exact {eq} (differing bytes {nd})")
            del P, ct, out; torch.cuda.empty_cache()

def measure_decode(a):
    torch = torch_mod()
    gpu = torch.cuda.get_device_name(0)
    for shape in a.shapes.split(","):
        c, s, P = gpu_tensor(a.layer, shape)
        ct = torch.from_numpy(c).cuda(); out = torch.zeros_like(ct)
        fns, info = {}, {}
        for grid in grids():
            out.zero_(); decode_gpu(P, out, grid); torch.cuda.synchronize()
            ok = bool(torch.equal(out, ct)); name = f"decode_g{grid}"; info[name] = dict(ok=ok, grid=grid)
            if ok: fns[name] = (lambda grid=grid: decode_gpu(P, out, grid))
            sk = torch.zeros(grid * THREADS, device="cuda", dtype=torch.int32)
            decode_gpu(P, out, grid, sink=sk); torch.cuda.synchronize()
            name = f"sink_g{grid}"; info[name] = dict(ok=sink_ok(ct, sk), grid=grid)
            if info[name]["ok"]: fns[name] = (lambda grid=grid, sk=sk: decode_gpu(P, out, grid, sink=sk))
        fns["copy_u8"] = lambda: out.copy_(ct); info["copy_u8"] = dict(ok=True)
        res = bench(fns, reps=a.reps_dec, rounds=a.rounds)
        rows = []
        for name, t in res.items():
            rbytes = P.in_bytes if name.startswith(("decode", "sink")) else P.N * P.K
            rows.append(dict(part="decode", layer=a.layer, shape=shape, N=P.N, K=P.K, kernel=name, **t, **info[name],
                             codes_per_s=P.N * P.K / t["us"] * 1e6, in_GBps=rbytes / t["us"] / 1e3,
                             total_GBps=(rbytes + (0 if name.startswith("sink") else P.N * P.K)) / t["us"] / 1e3,
                             bits_per_code=P.stats["bits_per_code"], gpu=gpu, tag=a.tag, **stamp()))
            say(f"  {shape} {name:14s} {t['us']:9.1f} us (p10 {t['p10']:.1f} p90 {t['p90']:.1f})  "
                f"{rows[-1]['codes_per_s'] / 1e9:.0f} G codes/s, in+out {rows[-1]['total_GBps']:.0f} GB/s")
        log(rows, "pk4_decode.jsonl")
        del P, ct, out, fns; torch.cuda.empty_cache()

def measure_prefill(a):
    # pk3.measure_prefill with the PK4 decoder (same libraries, same M, same graph reps, same correctness gates)
    torch = torch_mod(); F8 = torch.float8_e4m3fn
    gpu = torch.cuda.get_device_name(0)
    for shape in a.shapes.split(","):
        c, s, P = gpu_tensor(a.layer, shape)
        N, K = c.shape
        ct = torch.from_numpy(c).cuda(); St = P.S
        dec = torch.zeros_like(ct); grid = a.grid if a.grid else grids()[-1]
        decode_gpu(P, dec, grid); torch.cuda.synchronize()
        exact = bool(torch.equal(dec, ct)); say(f"  {shape}: decode bit-exact {exact} (grid {grid})")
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
                callp, kpp, _ = lib_call(lib, x8, sx, D8, St, M, N, K)
                outp = callp(); torch.cuda.synchronize(); ep = rel_err(outp[:M, :cols], rl)
                same = bool(torch.equal(out, outp))
                ok = e < pk3.ERR_TOL and ep < pk3.ERR_TOL and same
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
            log(rows, "pk4_prefill.jsonl")
            del keep, fns; torch.cuda.empty_cache()
        del P, ct, dec; torch.cuda.empty_cache()

def measure_overlap(a):
    # One layer's MLP GEMMs (gate|up, then down; best library per shape from the same job) with the decode pass of the
    # NEXT layer's weights (gate|up and down, here: layer a.layer + 1) on a second stream, forked at the start of the
    # layer and joined at its end; against the GEMMs alone and against decode-then-GEMMs on one stream.
    torch = torch_mod(); F8 = torch.float8_e4m3fn
    gpu = torch.cuda.get_device_name(0)
    T = {}
    for shape in ("gu", "down"):
        c, s = load(a.layer, shape); ct = torch.from_numpy(c).cuda()
        cn, sn, Pn = gpu_tensor(a.layer + 1, shape)
        dn = torch.zeros(Pn.N, Pn.K, device="cuda", dtype=torch.uint8)
        T[shape] = dict(ct=ct, S=torch.from_numpy(np.ascontiguousarray(s)).cuda(), P=Pn, dec=dn, cn=torch.from_numpy(cn).cuda())
    grid = a.grid if a.grid else grids()[-1]
    s2 = torch.cuda.Stream()
    for shape in ("gu", "down"):
        d = T[shape]; decode_gpu(d["P"], d["dec"], grid); torch.cuda.synchronize()
        if not torch.equal(d["dec"], d["cn"]): raise SystemExit("decode not exact")
        d["dec"].zero_()
    gen = torch.Generator(device="cuda"); gen.manual_seed(303)
    for M in [int(m) for m in a.Ms.split(",")]:
        keep, calls, info = [], {}, {}
        for shape in ("gu", "down"):
            d = T[shape]; N, K = d["ct"].shape
            x = torch.randn(M, K, generator=gen, device="cuda").to(torch.bfloat16); x8, sx = fp8_acts(x)
            best = None
            cand = {}
            for lib in ("cublas_bw", "cutlass_ex67", "cutlass_128x128"):
                call, kp, M_run = lib_call(lib, x8, sx, d["ct"].view(F8), d["S"], M, N, K)
                call(); torch.cuda.synchronize(); cand[lib] = call; keep.append(kp)
            r = bench(cand, reps=1, rounds=11)
            lib = min(r, key=lambda k: r[k]["us"]); calls[shape] = cand[lib]; info[shape] = lib
        def gemms():
            calls["gu"](); calls["down"]()
        def dec_side():
            s2.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s2):
                decode_gpu(T["gu"]["P"], T["gu"]["dec"], grid, strm=s2.cuda_stream)
                decode_gpu(T["down"]["P"], T["down"]["dec"], grid, strm=s2.cuda_stream)
            gemms()
            torch.cuda.current_stream().wait_stream(s2)
        def dec_serial():
            decode_gpu(T["gu"]["P"], T["gu"]["dec"], grid); decode_gpu(T["down"]["P"], T["down"]["dec"], grid); gemms()
        def dec_only():
            decode_gpu(T["gu"]["P"], T["gu"]["dec"], grid); decode_gpu(T["down"]["P"], T["down"]["dec"], grid)
        fns = dict(gemms=gemms, decode_only=dec_only, decode_then_gemms=dec_serial, decode_overlapped=dec_side)
        res = bench(fns, reps=1, rounds=a.rounds)
        okd = all(bool(torch.equal(T[sh]["dec"], T[sh]["cn"])) for sh in ("gu", "down"))
        rows = []
        for name, t in res.items():
            rows.append(dict(part="overlap", layer=a.layer, M=M, kernel=name, **t, libs=info, grid=grid, decode_exact_after=okd,
                             gpu=gpu, tag=a.tag, **stamp()))
            say(f"  M={M:5d} {name:20s} {t['us']:10.1f} us  (p10 {t['p10']:.1f} p90 {t['p90']:.1f})  libs {info}")
        g = res["gemms"]["us"]
        say(f"  M={M}: visible decode overlapped {res['decode_overlapped']['us'] - g:+.1f} us ({res['decode_overlapped']['us'] / g:.3f}), "
            f"serial {res['decode_then_gemms']['us'] - g:+.1f} us ({res['decode_then_gemms']['us'] / g:.3f}); decoded codes exact {okd}")
        log(rows, "pk4_overlap.jsonl")
        del keep, calls; torch.cuda.empty_cache()

def measure(a):
    if a.part != "size" and not ledger_ok():
        print(f"REFUSED: pk4 source {my_hash()[:12]} has no sanitized bring-up pass; run pk4.py bringup"); raise SystemExit(7)
    if a.part != "size":
        torch = torch_mod(); torch.backends.cuda.matmul.allow_tf32 = False
        say(f"MEASURE pk4 {my_hash()[:12]} part={a.part} tag={a.tag} gpu={torch.cuda.get_device_name(0)}")
    {"size": measure_size, "lossless": measure_lossless, "decode": measure_decode, "prefill": measure_prefill,
     "overlap": measure_overlap}[a.part](a)
    say("MEASURE done")

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "hosttest":
    t0 = time.time()
    c, s = load(int(sys.argv[2]) if len(sys.argv) > 2 else 0, sys.argv[3] if len(sys.argv) > 3 else "down")
    if len(sys.argv) > 4: c = np.ascontiguousarray(c[:int(sys.argv[4])])
    say("loaded", c.shape, f"{time.time() - t0:.1f}s")
    enc = encode(c); say("encoded", f"{time.time() - t0:.1f}s"); print(json.dumps(enc["stats"], indent=1))
    print("lens", enc["lens"].tolist())
    say("validate max block", validate(enc), f"{time.time() - t0:.1f}s")
    say("host decode check (bad codes, bad ends)", host_decode_check(enc, c), f"{time.time() - t0:.1f}s")
    raise SystemExit(0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "bringup", "measure"))
    ap.add_argument("--part", choices=("size", "lossless", "decode", "prefill", "overlap"), default="decode")
    ap.add_argument("--shapes", default="gu,down")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--layers", default="0")
    ap.add_argument("--Ms", default="2048,8192")
    ap.add_argument("--grid", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--reps_dec", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=31)
    a = ap.parse_args()
    if a.mode == "check": check()
    elif a.mode == "bringup": bringup()
    else: measure(a)
