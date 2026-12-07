# Slow CPU reference of v1_sparse (the challenge's specification, README.md), written from the design alone, and its
# property tests. CPU only, no kernels, nothing compiled. Run from the repository root:
#   OMP_NUM_THREADS=2 python memory_challenges/tile_challenge/reference.py [--quick]
# Writes reference.json next to this file. Where the design left a choice open, the resolution is marked "AMBIG-n" in
# the code (README.md lists them).
#
# Two independent folds:
#   ref_np    numpy uint64 (wrap-around arithmetic), flat byte offsets 5120 s + 128 u into each tensor's row-major bytes,
#             key table from one vectorised call of the BLAKE3 compression function
#   ref_torch torch int64, explicit (row, col) indexing of each 2-D tensor (down: row = s // 5, col = 5120 (s % 5) + 128 u),
#             words assembled from single bytes, the 32 x 32 -> 64-bit product split into 16-bit limbs so that nothing
#             overflows, segment hashes in Python integers, key table from 161 separate blake3_keyed calls
# Small shapes (AMBIG-1): every tensor keeps the design's 5,120-byte segments, 40 units of 128 B, 640 word positions,
# 25,600-byte down rows (5 segments per row), 128 layers and 16 groups of 8 layers; only the number of segments per
# tensor, NS, shrinks (full scale NS = 25600): gate/up NS x 5120, down NS/5 x 25600, G = 3 NS l + NS j + s.
import json, os, sys, time
import numpy as np
import torch

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
VECTORS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "common", "blake3_test_vectors.json")   # the official BLAKE3 test vectors

# ------------------------------------------------------------------------------------------- BLAKE3 reference
# Copied verbatim from read_physics/core_b3.py's numpy reference; not imported, so that no kernel-loading module is
# imported.
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
CHUNK_START, CHUNK_END, PARENT, ROOT, KEYED = 1, 2, 4, 8, 16
IV = np.array([0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19], np.uint32)
PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]

def words_hex(w):
    return b"".join(int(x).to_bytes(4, "little") for x in w).hex()      # BLAKE3 output bytes are little-endian words

def _rot(x, n):
    return (x >> np.uint32(n)) | (x << np.uint32(32 - n))

def _g(v, a, b, c, d, mx, my):
    v[a] = v[a] + v[b] + mx; v[d] = _rot(v[d] ^ v[a], 16); v[c] = v[c] + v[d]; v[b] = _rot(v[b] ^ v[c], 12)
    v[a] = v[a] + v[b] + my; v[d] = _rot(v[d] ^ v[a], 8); v[c] = v[c] + v[d]; v[b] = _rot(v[b] ^ v[c], 7)

def compress_np(cv, m, counter, block_len, flags):
    # BLAKE3 compression (spec 2.2), vectorised over n columns: cv [8, n], m [16, n] uint32; counter, block_len and flags
    # scalars or [n]; returns the 8-word chaining value [8, n]
    n = m.shape[1]
    counter = np.broadcast_to(np.asarray(counter, dtype=np.uint64), (n,))
    v = [cv[i].astype(np.uint32).copy() for i in range(8)] + [np.full(n, IV[i], np.uint32) for i in range(4)]
    v += [(counter & np.uint64(M32)).astype(np.uint32), (counter >> np.uint64(32)).astype(np.uint32),
          np.broadcast_to(np.asarray(block_len, np.uint32), (n,)).copy(), np.broadcast_to(np.asarray(flags, np.uint32), (n,)).copy()]
    mm = [m[i].astype(np.uint32) for i in range(16)]
    with np.errstate(over="ignore"):
        for r in range(7):
            _g(v, 0, 4, 8, 12, mm[0], mm[1]); _g(v, 1, 5, 9, 13, mm[2], mm[3])
            _g(v, 2, 6, 10, 14, mm[4], mm[5]); _g(v, 3, 7, 11, 15, mm[6], mm[7])
            _g(v, 0, 5, 10, 15, mm[8], mm[9]); _g(v, 1, 6, 11, 12, mm[10], mm[11])
            _g(v, 2, 7, 8, 13, mm[12], mm[13]); _g(v, 3, 4, 9, 14, mm[14], mm[15])
            if r < 6: mm = [mm[p] for p in PERM]
    return np.stack([v[i] ^ v[i + 8] for i in range(8)])

def blake3_keyed(kw, msg, batch=1 << 20):
    # standard BLAKE3 keyed hash (first 32 output bytes, hex) of the byte string msg (numpy uint8), with key words kw
    # (8 x uint32): 1024-byte chunks (chunk counter = chunk index), then the tree of parent nodes (adjacent pairs merge
    # level by level, an odd last value is carried up = BLAKE3's left-balanced tree)
    L = int(msg.size); nch = max(1, -(-L // 1024))
    cvs = []
    for c0 in range(0, nch, batch):
        c1 = min(nch, c0 + batch); n = c1 - c0
        buf = np.zeros(n * 1024, np.uint8); seg = msg[c0 * 1024: min(L, c1 * 1024)]; buf[:seg.size] = seg
        Wd = buf.view("<u4").astype(np.uint32).reshape(n, 256)
        clen = np.minimum(1024, L - np.arange(c0, c1, dtype=np.int64) * 1024).astype(np.int64)
        nb = np.maximum(1, -(-clen // 64))
        cv = np.repeat(kw[:, None], n, axis=1)
        for j in range(16):
            act = j < nb
            if not act.any(): break
            idx = np.nonzero(act)[0]
            bl = np.clip(clen[idx] - 64 * j, 0, 64).astype(np.uint32)
            fl = np.full(idx.size, KEYED, np.uint32)
            if j == 0: fl |= CHUNK_START
            last = (nb[idx] - 1) == j
            fl[last] |= CHUNK_END | (ROOT if nch == 1 else 0)
            cv[:, idx] = compress_np(cv[:, idx], Wd[idx, 16 * j: 16 * j + 16].T, np.arange(c0, c1, dtype=np.uint64)[idx], bl, fl)
        cvs.append(cv)
    lvl = np.concatenate(cvs, axis=1)
    while lvl.shape[1] > 1:
        n = lvl.shape[1]; half = n // 2
        root = (n + 1) // 2 == 1
        m = np.concatenate([lvl[:, 0:2 * half:2], lvl[:, 1:2 * half:2]], axis=0)
        par = compress_np(np.repeat(kw[:, None], half, axis=1), m, 0, 64, KEYED | PARENT | (ROOT if root else 0))
        lvl = np.concatenate([par, lvl[:, n - 1:n]], axis=1) if n % 2 else par
    return words_hex(lvl[:, 0])

def test_vectors():
    d = json.load(open(VECTORS)); key = np.frombuffer(d["key"].encode(), dtype="<u4").astype(np.uint32)
    n = bad = 0
    for c in d["cases"]:
        msg = (np.arange(c["input_len"]) % 251).astype(np.uint8)
        got, want = blake3_keyed(key, msg), c["keyed_hash"][:64]
        n += 1
        if got != want: bad += 1; print(f"TEST VECTOR FAIL len={c['input_len']}: {got} vs {want}")
    print(f"BLAKE3 test vectors (keyed_hash, every case, up to {max(c['input_len'] for c in d['cases'])} bytes): "
          f"{n} cases, {bad} failures", flush=True)
    return bad == 0 and n > 0
# ------------------------------------------------------------------------------------------- end of verbatim copy

def kw_of(K):                                     # AMBIG-6: key words = the 32 key bytes as 8 little-endian u32
    return np.frombuffer(K, dtype="<u4").astype(np.uint32)

def b3(K, msg):                                   # B3(K, m): standard keyed BLAKE3, first 32 bytes
    return bytes.fromhex(blake3_keyed(kw_of(K), np.frombuffer(msg, np.uint8)))

def b3_short_many(kws, msgs):
    # keyed BLAKE3 of many messages of <= 64 bytes in one vectorised call: single chunk, single block, counter 0,
    # flags KEYED | CHUNK_START | CHUNK_END | ROOT, exactly the path blake3_keyed takes for such a message.
    # kws [8, n] key words, msgs: list of n byte strings. Returns uint32 [8, n] output words. Checked against
    # blake3_keyed in test_hash().
    n = len(msgs); buf = np.zeros((n, 64), np.uint8); bl = np.zeros(n, np.uint32)
    for c, m in enumerate(msgs):
        assert len(m) <= 64; buf[c, :len(m)] = np.frombuffer(m, np.uint8); bl[c] = len(m)
    W = buf.view("<u4").astype(np.uint32).T                                         # [16, n]
    return compress_np(kws, W, 0, bl, KEYED | CHUNK_START | CHUNK_END | ROOT)

# ------------------------------------------------------------------------------------------- design constants
GOLD = 0x9E3779B97F4A7C15            # read_physics/core.py
PICK = 0xD6E8FEB86659FD93            # read_physics/core.py
SEG, UNIT = 5120, 128
UPS, WPU, NPOS = SEG // UNIT, UNIT // 8, SEG // 8        # 40 units per segment, 16 words per unit, 640 word positions
DROW = 25600                          # down row length in bytes (= n)
DSEG = DROW // SEG                    # 5 segments per down row
LAYERS, LPG, NGROUPS = 128, 8, 16
NS_FULL = 25600
TAB_MSGS = [b"RTv1-tab" + i.to_bytes(4, "little") for i in range(160)]   # AMBIG-2: ASCII tag, i as 4 LE bytes
SEG_MSG = b"RTv1-seg"

def mix64_np(x):                     # read_physics/core.py _mix64_np (murmur3 fmix64)
    with np.errstate(over="ignore"):
        x = x ^ (x >> np.uint64(33)); x = x * np.uint64(0xff51afd7ed558ccd)
        x = x ^ (x >> np.uint64(33)); x = x * np.uint64(0xc4ceb9fe1a85ec53)
        return x ^ (x >> np.uint64(33))

def mix64_py(x):
    x ^= x >> 33; x = (x * 0xff51afd7ed558ccd) & M64
    x ^= x >> 33; x = (x * 0xc4ceb9fe1a85ec53) & M64
    return x ^ (x >> 33)

# ------------------------------------------------------------------------------------------- key schedule
def schedule_np(K):
    # vectorised: T = the 160 outputs concatenated (AMBIG-3: T[q] = little-endian u32 word q of the 5,120 bytes)
    kws = np.repeat(kw_of(K)[:, None], 161, axis=1)
    out = b3_short_many(kws, TAB_MSGS + [SEG_MSG])                                  # [8, 161]
    T = out[:, :160].T.reshape(-1)                                                   # word q = 8 i + w
    A, B = T[0::2].astype(np.uint64), T[1::2].astype(np.uint64)
    k0 = int(out[0, 160]) | (int(out[1, 160]) << 32)                                # AMBIG-4: first 8 bytes, LE u64
    return A, B, k0

def schedule_py(K):
    # independent: 161 separate calls of the verbatim blake3_keyed, byte strings, Python integers
    T = b"".join(b3(K, m) for m in TAB_MSGS)
    assert len(T) == 5120
    Tw = [int.from_bytes(T[4 * q:4 * q + 4], "little") for q in range(1280)]
    return Tw[0::2], Tw[1::2], int.from_bytes(b3(K, SEG_MSG)[:8], "little")

def seg_params_np(k0, G):
    with np.errstate(over="ignore"):
        h = mix64_np(np.uint64(k0) ^ (G.astype(np.uint64) * np.uint64(GOLD)))
    u = (h >> np.uint64(32)) % np.uint64(UPS)
    h2 = mix64_np(h ^ np.uint64(PICK))
    return u, h2 & np.uint64(M32), h2 >> np.uint64(32)

def seg_params_py(k0, G):
    h = mix64_py(k0 ^ ((G * GOLD) & M64))
    h2 = mix64_py(h ^ PICK)
    return (h >> 32) % UPS, h2 & M32, h2 >> 32

# ------------------------------------------------------------------------------------------- table (small shapes)
def shapes(NS):
    assert NS % DSEG == 0
    return [(NS, SEG), (NS, SEG), (NS // DSEG, DROW)]          # gate, up, down

def make_table(NS, seed, kind="uniform"):
    g = torch.Generator().manual_seed(seed); ts = []
    for l in range(LAYERS):
        for j, sh in enumerate(shapes(NS)):
            if kind == "uniform":
                ts.append(torch.randint(0, 256, sh, generator=g, dtype=torch.uint8))
            else:                                   # E4M3 codes of Gaussian values (low byte entropy, many repeats)
                x = torch.randn(sh, generator=g) * 64
                ts.append(x.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8))
    return ts

def G_of(NS, l, j, s):
    return 3 * NS * l + NS * j + s

# ------------------------------------------------------------------------------------------- reference 1 (numpy)
def flat_table(ts):
    flat = np.concatenate([t.reshape(-1).numpy() for t in ts]); base = np.cumsum([0] + [t.numel() for t in ts])[:-1]
    return flat, base.astype(np.int64)

def fold_np(flat, base, NS, A, B, k0, Gs, bulk=False):
    # group sums (Python ints mod 2^64) over the segments Gs (any subset, any order)
    Gs = np.asarray(Gs, dtype=np.int64)
    if Gs.size == 0: return [0] * NGROUPS
    l, r = Gs // (3 * NS), Gs % (3 * NS); j, s = r // NS, r % NS
    t = 3 * l + j
    u, al, be = seg_params_np(k0, Gs)
    units = np.arange(UPS, dtype=np.uint64)[None, :] if bulk else u[:, None]        # [n, 1] or [n, 40]
    off = base[t][:, None, None] + SEG * s[:, None, None] + UNIT * units.astype(np.int64)[:, :, None] \
        + 8 * np.arange(WPU, dtype=np.int64)[None, None, :]                          # [n, k, 16] byte offsets
    W = np.zeros(off.shape, np.uint64)
    for b in range(8):                                                               # little-endian u64 word
        W |= flat[off + b].astype(np.uint64) << np.uint64(8 * b)
    x, y = W & np.uint64(M32), W >> np.uint64(32)
    p = (units[:, :, None] * np.uint64(WPU) + np.arange(WPU, dtype=np.uint64)[None, None, :]).astype(np.int64)
    m32 = np.uint64(M32)
    with np.errstate(over="ignore"):
        a = (A[p] + al[:, None, None]) & m32
        b_ = (B[p] + be[:, None, None]) & m32
        term = ((x + a) & m32) * ((y + b_) & m32)                                    # exact: both factors < 2^32
        per_seg = term.reshape(len(Gs), -1).sum(axis=1, dtype=np.uint64)             # wraps mod 2^64
    S = [0] * NGROUPS
    k = l // LPG
    for kk in np.unique(k):
        S[int(kk)] = int(per_seg[k == kk].sum(dtype=np.uint64))
    return S

def add_groups(S1, S2):
    return [(a + b) & M64 for a, b in zip(S1, S2)]

def response(K, S):
    pre = b"".join(int(v).to_bytes(8, "little") for v in S)                         # AMBIG-5: S_0 first, LE u64
    assert len(pre) == 128
    return b3(K, pre), pre

def ref_np(ts, NS, K, chunks=None, bulk=False, flatbase=None):
    flat, base = flatbase if flatbase is not None else flat_table(ts)
    A, B, k0 = schedule_np(K)
    N = LAYERS * 3 * NS
    S = [0] * NGROUPS
    for Gs in (chunks if chunks is not None else [np.arange(N)]):
        S = add_groups(S, fold_np(flat, base, NS, A, B, k0, Gs, bulk))
    return response(K, S) + (S,)

# ------------------------------------------------------------------------------------------- reference 2 (torch)
def ref_torch(ts, NS, K):
    A, B, k0 = schedule_py(K)
    At, Bt = torch.tensor(A, dtype=torch.int64), torch.tensor(B, dtype=torch.int64)
    acc = [[0, 0, 0] for _ in range(NGROUPS)]                    # sums of hi*hi, cross, lo*lo limbs (exact int64)
    sh = shapes(NS)
    for l in range(LAYERS):
        for j in range(3):
            t = ts[3 * l + j]; assert tuple(t.shape) == sh[j]
            prm = [seg_params_py(k0, G_of(NS, l, j, s)) for s in range(NS)]
            u = torch.tensor([q[0] for q in prm], dtype=torch.int64)
            al = torch.tensor([q[1] for q in prm], dtype=torch.int64)
            be = torch.tensor([q[2] for q in prm], dtype=torch.int64)
            s = torch.arange(NS)
            if j < 2: row, col0 = s, UNIT * u
            else: row, col0 = s // DSEG, SEG * (s % DSEG) + UNIT * u
            assert int(col0.max()) + UNIT <= t.shape[1] and bool(((col0 % UNIT) == 0).all())
            by = t[row[:, None], col0[:, None] + torch.arange(UNIT)[None, :]].to(torch.int64).view(NS, WPU, 8)
            sh8 = (8 * torch.arange(4)).view(1, 1, 4)
            x = (by[:, :, 0:4] << sh8).sum(-1); y = (by[:, :, 4:8] << sh8).sum(-1)      # [NS, 16], < 2^32
            p = WPU * u[:, None] + torch.arange(WPU)[None, :]
            X = (x + ((At[p] + al[:, None]) % (1 << 32))) % (1 << 32)
            Y = (y + ((Bt[p] + be[:, None]) % (1 << 32))) % (1 << 32)
            Xh, Xl, Yh, Yl = X >> 16, X & 0xFFFF, Y >> 16, Y & 0xFFFF
            k = l // LPG
            acc[k][0] += int((Xh * Yh).sum()); acc[k][1] += int((Xh * Yl + Xl * Yh).sum()); acc[k][2] += int((Xl * Yl).sum())
    S = [((a << 32) + (b << 16) + c) & M64 for a, b, c in acc]
    return response(K, S) + (S,)

# ------------------------------------------------------------------------------------------- unit-level term
def unit_term(words, A, B, u, al, be):
    # sum of the 16 terms of one unit (uint64 words [..., 16]) -> uint64 mod 2^64; vectorised over leading dims
    m32 = np.uint64(M32); p = (u * WPU + np.arange(WPU)).astype(np.int64)
    with np.errstate(over="ignore"):
        x, y = words & m32, words >> np.uint64(32)
        t = ((x + ((A[..., p] + al) & m32)) & m32) * ((y + ((B[..., p] + be) & m32)) & m32)
        return t.sum(axis=-1, dtype=np.uint64)

# =========================================================================================== tests
import hashlib
from scipy.stats import chi2 as _chi2

def key_of(tag, i):
    return hashlib.sha256(f"v1_reference {tag} {i}".encode()).digest()

def say(*a):
    print(*a, flush=True)

def test_hash():
    ok_vec = test_vectors()
    bad = 0
    for i in range(3):                                   # vectorised short-message path == verbatim blake3_keyed
        K = key_of("hash", i); A, B, k0 = schedule_np(K); A2, B2, k02 = schedule_py(K)
        bad += int(not (np.array_equal(A, np.array(A2, np.uint64)) and np.array_equal(B, np.array(B2, np.uint64)) and k0 == k02))
    calls = []                                           # compressions in the 128-byte response hash
    global compress_np
    orig = compress_np
    def counting(cv, m, *a):
        calls.append(m.shape[1]); return orig(cv, m, *a)
    compress_np = counting
    try: b3(key_of("hash", 9), bytes(128))
    finally: compress_np = orig
    r = dict(test_vectors_pass=ok_vec, schedule_np_vs_py_mismatches=bad, response_compressions=sum(calls),
             table_compressions=160, seg_seed_compressions=1)
    say("hash:", r); return r

def test_determinism(ts, NS, ts_e4m3):
    fb = flat_table(ts); N = LAYERS * 3 * NS; rng = np.random.default_rng(1)
    out = []
    for i in range(3):
        K = key_of("det", i)
        R1, pre1, S1 = ref_np(ts, NS, K, flatbase=fb)
        perm = rng.permutation(N); cuts = np.sort(rng.choice(np.arange(1, N), 37, replace=False))
        R2, _, S2 = ref_np(ts, NS, K, chunks=np.split(perm, cuts), flatbase=fb)       # shuffled order, 38 chunks
        R3, _, S3 = ref_np(ts, NS, K, chunks=[np.arange(g, min(N, g + 7)) for g in range(0, N, 7)], flatbase=fb)
        R4, _, S4 = ref_torch(ts, NS, K)
        R5, _, _ = ref_np(ts, NS, K, flatbase=fb)                                        # same key and data again
        out.append(dict(key=i, R=R1.hex(), np_shuffled=R2 == R1, np_chunk7=R3 == R1, torch=R4 == R1, repeat=R5 == R1,
                        S_equal_all=S1 == S2 == S3 == S4))
    Rb1 = ref_np(ts, NS, key_of("det", 0), bulk=True, flatbase=fb)[0]
    Rb2 = ref_np(ts, NS, key_of("det", 0), bulk=True, flatbase=fb, chunks=np.split(rng.permutation(N), [3000, 6000]))[0]
    Ke = key_of("det", 7)
    e1 = ref_np(ts_e4m3, NS, Ke)[0]; e2 = ref_torch(ts_e4m3, NS, Ke)[0]
    r = dict(per_key=out, distinct_R_over_keys=len({o["R"] for o in out}), bulk_chunk_invariant=Rb1 == Rb2,
             bulk_differs_from_sparse=Rb1.hex() != out[0]["R"], e4m3_table_np_eq_torch=e1 == e2)
    say("determinism:", r); return r

def test_mapping_full():
    G = np.arange(LAYERS * 3 * NS_FULL, dtype=np.int64)
    l, r = G // (3 * NS_FULL), G % (3 * NS_FULL); j, s = r // NS_FULL, r % NS_FULL
    bij = bool(np.array_equal(76800 * l + 25600 * j + s, G)) and G.size == 9830400
    u = seg_params_np(int.from_bytes(key_of("map", 0)[:8], "little"), G)[0].astype(np.int64)
    off = SEG * s + UNIT * u
    row = np.where(j < 2, s, s // DSEG); col = np.where(j < 2, UNIT * u, SEG * (s % DSEG) + UNIT * u)
    rl = np.where(j < 2, SEG, DROW); nrows = np.where(j < 2, NS_FULL, NS_FULL // DSEG)
    r = dict(G_count=int(G.size), bijection=bij,
             in_bounds=bool(((row < nrows) & (col + UNIT <= rl)).all()),
             aligned_128=bool((col % UNIT == 0).all()),
             one_tile=bool((col // 128 == (col + UNIT - 1) // 128).all()),
             down_view_same_bytes=bool((row * rl + col == off).all()),
             segments_partition_each_tensor=bool(NS_FULL * SEG == 25600 * 5120 == 5120 * 25600),
             group_is_layer_div_8=bool(np.array_equal(G // 614400, l // 8)),
             units_read=int(G.size), bytes_read=int(G.size) * UNIT)
    say("mapping (full scale):", r); return r

def test_coverage(nkeys, per_kind=1000):
    rng = np.random.default_rng(2)
    keys = [key_of("cov", i) for i in range(nkeys)]
    kws = np.stack([kw_of(K) for K in keys], axis=1)
    out = b3_short_many(kws, [SEG_MSG] * nkeys)
    k0s = out[0].astype(np.uint64) | (out[1].astype(np.uint64) << np.uint64(32))
    spot = all(int(k0s[i]) == schedule_py(keys[i])[2] for i in (0, nkeys - 1))
    kinds = {"gate": (0, None), "up": (1, None)} | {f"down_pos{q}": (2, q) for q in range(DSEG)}
    res, Gk = {}, {}
    for name, (j, q) in kinds.items():
        l = rng.integers(0, LAYERS, per_kind); s = rng.integers(0, NS_FULL, per_kind)
        if q is not None: s = DSEG * rng.integers(0, NS_FULL // DSEG, per_kind) + q
        Gk[name] = (76800 * l + 25600 * j + s, l, s)
    U = {}
    for name, (G, _, _) in Gk.items():
        u = np.empty((nkeys, per_kind), np.int64)
        for c0 in range(0, nkeys, 1000):
            c1 = min(nkeys, c0 + 1000)
            with np.errstate(over="ignore"):
                h = mix64_np(k0s[c0:c1, None] ^ (G[None, :].astype(np.uint64) * np.uint64(GOLD)))
            u[c0:c1] = ((h >> np.uint64(32)) % np.uint64(UPS)).astype(np.int64)
        U[name] = u
        cnt = np.bincount(u.reshape(-1), minlength=UPS); exp = u.size / UPS
        x2 = float(((cnt - exp) ** 2 / exp).sum())
        per_unit = np.stack([(u == k).sum(axis=0) for k in range(UPS)])          # [40, per_kind]: keys hitting unit
        res[name] = dict(samples=int(u.size), share_min=float(cnt.min() / u.size), share_max=float(cnt.max() / u.size),
                         chi2_df39=x2, p=float(_chi2.sf(x2, UPS - 1)),
                         per_unit_hit_rate_min=float(per_unit.min() / nkeys), per_unit_hit_rate_max=float(per_unit.max() / nkeys))
    # same neuron's gate and up segment (same l, s), and adjacent down segments of one row: offsets independent?
    G_g, l_, s_ = Gk["gate"]
    ug = U["gate"]
    with np.errstate(over="ignore"):
        uu = ((mix64_np(k0s[:, None] ^ ((G_g + 25600)[None, :].astype(np.uint64) * np.uint64(GOLD))) >> np.uint64(32)) % np.uint64(UPS)).astype(np.int64)
    G_d0 = Gk["down_pos0"][0]; ud0 = U["down_pos0"]
    with np.errstate(over="ignore"):
        ud1 = ((mix64_np(k0s[:, None] ^ ((G_d0 + 1)[None, :].astype(np.uint64) * np.uint64(GOLD))) >> np.uint64(32)) % np.uint64(UPS)).astype(np.int64)
    res["P(u_gate == u_up, same neuron)"] = float((ug == uu).mean())
    res["P(u_down_pos0 == u_down_pos1, same row)"] = float((ud0 == ud1).mean())
    res["expected_equal_rate"] = 1 / UPS
    res["k0_vectorised_spotcheck"] = spot
    res["mod40_bias_relative"] = float((2**32 % 40) and 1 / (2**32 // 40))           # residues 0..15 one extra count
    say("coverage:", json.dumps(res, indent=1)); return res

def small_coverage(NS):
    # exact share of challenged bytes per tensor kind for one key on the small table
    G = np.arange(LAYERS * 3 * NS); j = (G % (3 * NS)) // NS
    return {k: float((j == q).sum() * UNIT / (LAYERS * NS * SEG)) for q, k in enumerate(["gate", "up", "down"])}

def test_sensitivity_full(ts, NS, trials):
    flat, base = flat_table(ts); rng = np.random.default_rng(3)
    res = {}
    for j, name in enumerate(["gate", "up", "down"]):
        changed = group_only = unch_same = 0
        for t in range(trials):
            K = key_of(f"sens-{name}", t); A, B, k0 = schedule_np(K)
            R0, _, S0 = ref_np(ts, NS, K, flatbase=(flat, base))
            l, s = int(rng.integers(LAYERS)), int(rng.integers(NS)); G = G_of(NS, l, j, s)
            u = int(seg_params_py(k0, G)[0])
            pos = base[3 * l + j] + SEG * s + UNIT * u + int(rng.integers(UNIT)); bit = np.uint8(1 << int(rng.integers(8)))
            flat[pos] ^= bit; R1, _, S1 = ref_np(ts, NS, K, flatbase=(flat, base)); flat[pos] ^= bit
            changed += R1 != R0
            group_only += all((S1[k] != S0[k]) == (k == l // LPG) for k in range(NGROUPS))
            u2 = (u + 1 + int(rng.integers(UPS - 1))) % UPS
            pos2 = base[3 * l + j] + SEG * s + UNIT * u2 + int(rng.integers(UNIT))
            flat[pos2] ^= bit; R2, _, _ = ref_np(ts, NS, K, flatbase=(flat, base)); flat[pos2] ^= bit
            unch_same += R2 == R0
        res[name] = dict(trials=trials, challenged_flip_changes_R=changed, only_its_group_changes=group_only,
                         unchallenged_flip_leaves_R=unch_same)
    say("sensitivity (end to end):", res); return res

def test_sensitivity_unit(nkeys):
    rng = np.random.default_rng(4); flips = np.zeros((1024, WPU), np.uint64)
    for b in range(1024): flips[b, b // 64] = np.uint64(1) << np.uint64(b % 64)
    pairs = [(a, b) for a in range(WPU) for b in range(a + 1, WPU)]
    e4 = (torch.randn(nkeys, UNIT, generator=torch.Generator().manual_seed(6)) * 64).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    datas = {"uniform": rng.integers(0, 256, (nkeys, UNIT), dtype=np.uint8), "zeros": np.zeros((nkeys, UNIT), np.uint8),
             "e4m3_gauss": e4}
    res = {d: dict(bitflip_tests=0, bitflip_unchanged=0, swap_tests=0, swap_unchanged=0) for d in datas}
    for i in range(nkeys):
        K = key_of("unit", i); A, B, k0 = schedule_np(K)
        for j in range(3):
            G = int(76800 * rng.integers(LAYERS) + 25600 * j + rng.integers(NS_FULL))
            u, al, be = (np.uint64(v) for v in seg_params_py(k0, G)); u = int(u)
            for d, D in datas.items():
                w = D[i].view("<u8").astype(np.uint64)
                t0 = unit_term(w, A, B, u, al, be)
                tf = unit_term(w[None, :] ^ flips, A, B, u, al, be)
                res[d]["bitflip_tests"] += 1024; res[d]["bitflip_unchanged"] += int((tf == t0).sum())
                sw = np.repeat(w[None, :], len(pairs), axis=0)
                for c, (a, b) in enumerate(pairs): sw[c, a], sw[c, b] = w[b], w[a]
                diff = np.array([w[a] != w[b] for a, b in pairs])
                ts_ = unit_term(sw, A, B, u, al, be)
                res[d]["swap_tests"] += int(diff.sum()); res[d]["swap_unchanged"] += int(((ts_ == t0) & diff).sum())
    res["keys"] = nkeys; res["expected_unchanged_rate"] = "2^-32 per test"
    say("sensitivity (unit level, all 1024 bits, all word swaps):", res); return res

def test_keys(nkeys):
    As = np.stack([schedule_np(key_of("keys", i))[0] for i in range(nkeys)])        # [nkeys, 640]
    dup = sum(NPOS - len(np.unique(a)) for a in As)
    pq = [(0, 1), (0, 16), (5, 600), (17, 33), (100, 116)]
    dist = {f"A[{p}]-A[{q}]": int(len(np.unique((As[:, p] - As[:, q]) & np.uint64(M32)))) for p, q in pq}
    top = np.bincount((As >> np.uint64(24)).astype(np.int64).reshape(-1), minlength=256); e = As.size / 256
    x2 = float(((top - e) ** 2 / e).sum())
    r = dict(keys=nkeys, duplicate_positions_total=int(dup), expected_duplicates=nkeys * NPOS * (NPOS - 1) / 2 / 2**32,
             distinct_differences_over_keys=dist, top_byte_chi2_df255=x2, p=float(_chi2.sf(x2, 255)))
    say("keys:", r); return r

def test_preimage(ts, NS, bits=24):
    # counting: a verifier that knows every challenged byte except `bits` bits, each in a different challenged unit of
    # group 0: how many distinct S_0 values (hence preimages) remain? Injective = 2^bits.
    flat, base = flat_table(ts); K = key_of("pre", 0); A, B, k0 = schedule_np(K); rng = np.random.default_rng(5)
    segs = rng.choice(LPG * 3 * NS, bits, replace=False)                               # group 0 = layers 0..7
    deltas = []
    for G in segs:
        G = int(G); l, r = divmod(G, 3 * NS); j, s = divmod(r, NS)
        u, al, be = (np.uint64(v) for v in seg_params_py(k0, G)); u = int(u)
        o = base[3 * l + j] + SEG * s + UNIT * u
        w = flat[o:o + UNIT].view("<u8").astype(np.uint64)
        b = int(rng.integers(1024)); w2 = w.copy(); w2[b // 64] ^= np.uint64(1) << np.uint64(b % 64)
        with np.errstate(over="ignore"):
            deltas.append(unit_term(w2, A, B, u, al, be) - unit_term(w, A, B, u, al, be))
    sums = np.zeros(1, np.uint64)
    with np.errstate(over="ignore"):
        for d in deltas: sums = np.concatenate([sums, sums + d])
    # one unknown 16-bit field inside one word (the bits interact through the product): distinct terms?
    G = 3; l, r = divmod(G, 3 * NS); j, s = divmod(r, NS)
    u, al, be = (np.uint64(v) for v in seg_params_py(k0, G)); u = int(u)
    o = base[3 * l + j] + SEG * s + UNIT * u
    w = flat[o:o + UNIT].view("<u8").astype(np.uint64); W = np.repeat(w[None, :], 1 << 16, axis=0)
    W[:, 3] = (W[:, 3] & ~np.uint64(0xFFFF)) | np.arange(1 << 16, dtype=np.uint64)
    r = dict(unknown_bits_across_units=bits, distinct_S0=int(len(np.unique(sums))), of=1 << bits,
             unknown_16bit_field_in_one_word_distinct_terms=int(len(np.unique(unit_term(W, A, B, u, al, be)))),
             preimage_bytes=128, preimage_bits=1024, groups=NGROUPS,
             challenged_units_per_group_full=614400, challenged_bits_per_group_full=614400 * 1024)
    say("preimage counting:", r); return r

def byte_entropy(ts):
    c = np.bincount(np.concatenate([t.reshape(-1).numpy() for t in ts[:24]]), minlength=256).astype(float)
    p = c[c > 0] / c.sum(); return float(-(p * np.log2(p)).sum())

def main():
    quick = "--quick" in sys.argv
    t0 = time.time(); NS = 20
    say(f"v1_reference: NS={NS} (gate/up {NS}x5120, down {NS // 5}x25600, 128 layers, "
        f"{LAYERS * 3 * NS * SEG / 1e6:.1f} MB), quick={quick}")
    ts = make_table(NS, 11); ts_e = make_table(NS, 12, kind="e4m3")
    R = dict(NS=NS, table_MB=LAYERS * 3 * NS * SEG / 1e6, quick=quick)
    R["hash"] = test_hash()
    R["determinism"] = test_determinism(ts, NS, ts_e)
    R["mapping_full_scale"] = test_mapping_full()
    R["coverage"] = test_coverage(1000 if quick else 10000)
    R["coverage_small_table_one_key_exact"] = small_coverage(NS)
    R["sensitivity_end_to_end"] = test_sensitivity_full(ts, NS, 10 if quick else 120)
    R["sensitivity_unit"] = test_sensitivity_unit(50 if quick else 1000)
    R["keys"] = test_keys(100 if quick else 1000)
    R["preimage"] = test_preimage(ts, NS, 16 if quick else 24)
    R["preimage"]["e4m3_gauss_table_byte_entropy_bits"] = byte_entropy(ts_e)
    R["seconds"] = time.time() - t0
    if not quick:
        json.dump(R, open(os.path.join(HERE, "reference.json"), "w"), indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else int(o))
    say(f"done in {R['seconds']:.0f} s")

if __name__ == "__main__":
    main()
