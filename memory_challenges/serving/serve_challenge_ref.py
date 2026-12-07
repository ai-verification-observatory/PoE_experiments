# serve_challenge_ref (cr_serve_ref in the result rows): host reference of the mode-15 challenge, copied VERBATIM from the
# lane chain's cr_chain.py (frozen, sha256 a7bf2dd20c34...; public as memory_challenges/lane_chain/lane_chain.py) on
# 2026-12-06 (lines 47-64 constants, 327-366 mix64/umulhi/keys, 367-395 blake3_many, 455-464 response_ref and
# sample_lanes, 493-629 e4m3 tables, fp16/mix keys, stream_compressions, replay_top and TOP_TOL). Nothing below the
# marker line is edited; only this header and the imports are new.
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "read_physics"))   # core_b3
import numpy as np
import torch
import core_b3                       # numpy BLAKE3 (checked against the official vectors), used read-only
# ----------------------------------------------------------------- verbatim from cr_chain.py below this line
BLK = 128
KiB, MiB, GiB = 2 ** 10, 2 ** 20, 2 ** 30
REGION = 48000 * MiB
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
MODES = {0: "counter", 1: "chain", 2: "digest", 3: "digaddr", 4: "blake3", 5: "digest_tc", 6: "prefetch",
         7: "digest_f", 8: "digest_tc_f", 9: "top_i", 10: "top_ii", 11: "top_op", 12: "digest_tc_pc", 13: "mix_i",
         14: "mix_ii", 15: "nomix_ii"}
TOP_MODES = (9, 10, 11, 13, 14, 15)  # task 5: FP16 tensor op + BLAKE3 per round; rule (i) fold / (ii) hash addresses;
                                     # 11 = the op of 9 without the hash (diagnostic); 13/14 = request 6 (fmix32 + fold);
                                     # 15 = request 7 (no mixer, one 64-bit fold row over the raw FP32 bits, rule ii)
C_MK, C_MM = 0x4CF5AD432745937F, 0x9E6C63D0676A9A99
C_FK = 0xF1357AEA2E62A9C5
C_TM2 = 0x2127599BF4325C37
FUSED = {7: 2, 8: 5}                 # fused-response modes and the mode whose kernel they extend (follow-up 3)
GOLD, C_LANE, C_STEP, C_KA = 0x9E3779B97F4A7C15, 0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB
C_NH, C_DK, C_DM, C_P, KEYC = 0x8EBC6AF09C88C6E3, 0x589965CC75374CC3, 0x1D8E4E27C47D124F, 0xC2B2AE3D27D4EB4F, 0x2545F4914F6CDD1D
C_TK, C_TM, C_TR = 0x9FB21C651E98DF25, 0x7C15F39CC0605CED, 0xD1B54A32D192ED03
STK = 16

U64 = np.uint64
def mix64_int(x):
    x &= M64; x ^= x >> 33; x = (x * 0xff51afd7ed558ccd) & M64; x ^= x >> 33; x = (x * 0xc4ceb9fe1a85ec53) & M64
    return x ^ (x >> 33)

def mix64_np(x):
    x = np.array(x, dtype=np.uint64, copy=True)
    x ^= x >> U64(33); x *= U64(0xff51afd7ed558ccd); x ^= x >> U64(33); x *= U64(0xc4ceb9fe1a85ec53); x ^= x >> U64(33)
    return x

def umulhi_np(h, n):
    # (h * n) >> 64 for uint64 h and n < 2^32, exactly
    n = U64(n); hi = h >> U64(32); lo = h & U64(M32)
    return (hi * n + ((lo * n) >> U64(32))) >> U64(32)

def keys(nonce):
    key = mix64_int((nonce + GOLD) & M64)
    nh = np.zeros((32, 4), np.uint64)
    for t in range(32):
        a = mix64_int(key ^ (((2 * t + 1) * C_NH) & M64)); b = mix64_int(key ^ (((2 * t + 2) * C_NH) & M64))
        nh[t] = [a & M32, a >> 32, b & M32, b >> 32]
    w = []
    for i in range(256):
        v = mix64_int(key ^ (((i + 1) * C_DK) & M64)); w += [v & M32, v >> 32]
    K = np.array(w, dtype=np.uint64).reshape(4, 32, 4)               # K[r][t][c] = word r*128 + t*4 + c
    kw = []
    for j in range(4):
        v = mix64_int(key ^ (((j + 1) * KEYC) & M64)); kw += [v & M32, v >> 32]
    TK = np.zeros((4, 32, 8), np.int64)                               # tensor-core key matrices B_j (k x n), s8
    for j in range(4):
        for t in range(32):
            v = mix64_int(key ^ (((1 + j * 32 + t) * C_TK) & M64)); gid, tig = t >> 2, t & 3
            for b in range(4):
                TK[j, 4 * tig + b, gid] = np.int8(np.uint8((v >> (8 * b)) & 0xFF))
                TK[j, 16 + 4 * tig + b, gid] = np.int8(np.uint8((v >> (32 + 8 * b)) & 0xFF))
    R = np.array([(mix64_int(key ^ (((m + 1) * C_TR) & M64)) & M32) | 1 for m in range(16)], np.uint64)
    return dict(key=key, kA=mix64_int(key ^ C_KA), nh=nh, K=K, M=mix64_int(key ^ C_DM) | 1, TK=TK, R=R,
                Mt=(mix64_int(key ^ C_TM) & M32) | 1,
                P=[1] + [mix64_int(key ^ ((r * C_P) & M64)) | 1 for r in (1, 2, 3)], kw=np.array(kw, dtype=np.uint32))


def blake3_many(kw, msgs):
    # standard keyed BLAKE3 (first 32 bytes, as 8 little-endian words) of each row of msgs (n x L uint8), vectorised
    # over messages and chunks with core_b3.compress_np; equal to core_b3.blake3_keyed row by row (checked in check())
    n, L = msgs.shape
    nch = max(1, -(-L // 1024))
    buf = np.zeros((n, nch * 1024), np.uint8); buf[:, :L] = msgs
    Wf = buf.view("<u4").astype(np.uint32).reshape(n * nch, 256)
    clen = np.minimum(1024, L - np.arange(nch, dtype=np.int64) * 1024)
    nb = np.maximum(1, -(-clen // 64))
    cidx, nbc, clc = np.tile(np.arange(nch, dtype=np.uint64), n), np.tile(nb, n), np.tile(clen, n)
    cv = np.repeat(kw.astype(np.uint32)[:, None], n * nch, axis=1)
    for j in range(16):
        act = np.nonzero(nbc > j)[0]
        if act.size == 0: break
        bl = np.clip(clc[act] - 64 * j, 0, 64).astype(np.uint32)
        fl = np.full(act.size, core_b3.KEYED, np.uint32)
        if j == 0: fl |= core_b3.CHUNK_START
        last = (nbc[act] - 1) == j
        fl[last] |= core_b3.CHUNK_END | (core_b3.ROOT if nch == 1 else 0)
        cv[:, act] = core_b3.compress_np(cv[:, act], Wf[act, 16 * j: 16 * j + 16].T, cidx[act], bl, fl)
    lvl = cv.reshape(8, n, nch)
    while lvl.shape[2] > 1:
        k = lvl.shape[2]; half = k // 2; root = (k + 1) // 2 == 1
        m = np.concatenate([lvl[:, :, 0:2 * half:2], lvl[:, :, 1:2 * half:2]], axis=0).reshape(16, n * half)
        par = core_b3.compress_np(np.repeat(kw.astype(np.uint32)[:, None], n * half, axis=1), m, 0, 64,
                                  core_b3.KEYED | core_b3.PARENT | (core_b3.ROOT if root else 0)).reshape(8, n, half)
        lvl = np.concatenate([par, lvl[:, :, k - 1:k]], axis=2) if k % 2 else par
    return lvl[:, :, 0].T.copy()


def response_ref(nonce, dig):
    # Stage 2 response: standard keyed BLAKE3 of the lane digests concatenated in lane order
    msg = np.ascontiguousarray(dig).view(np.uint8).reshape(-1)
    return core_b3.blake3_keyed(keys(nonce)["kw"], msg)

def sample_lanes(lanes, n_even=8, n_rand=4, seed=0):
    ev = np.unique(np.round(np.linspace(0, lanes - 1, min(n_even, lanes))).astype(np.int64))
    rnd = np.random.default_rng(seed).integers(0, lanes, n_rand)
    return np.unique(np.concatenate([ev, rnd]))


def e4m3_values():
    v = np.zeros(256)
    for b in range(256):
        sg = -1.0 if b & 0x80 else 1.0; e = (b >> 3) & 15; m = b & 7
        v[b] = np.nan if (e == 15 and m == 7) else sg * ((m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
    return v
E4M3 = e4m3_values()
E4M3_I = np.nan_to_num(E4M3 * 512.0).astype(np.int64)                  # exact integers: every finite E4M3 is k * 2^-9
def fmix32_np(h):
    h = h.astype(np.uint32).copy()
    h ^= h >> np.uint32(16); h *= np.uint32(0x85EBCA6B); h ^= h >> np.uint32(13); h *= np.uint32(0xC2B2AE35); h ^= h >> np.uint32(16)
    return h
def mix_keys(key, WPS):
    w = []
    for i in range(2 * 32 * WPS):
        v = mix64_int(key ^ (((i + 1) * C_MK) & M64)); w += [v & M32, v >> 32]
    return np.array(w, dtype=np.uint64).reshape(4, 32, WPS)       # (r, t, i)
EXB = list(range(-14, 17))                                             # binades of |exact| for the split
# m16n8k16 fragments: A element (h, row, k) <- thread t, word w (of its 4 per slot), byte b; C (row, col) <- (t, i)
FA_T, FA_W, FA_B = (np.zeros((2, 16, 16), np.int64) for _ in range(3))
for _h in range(2):
    for _t in range(32):
        _g, _q = _t >> 2, _t & 3
        for _w, _r, _k0 in ((2 * _h, 0, 0), (2 * _h + 1, 0, 8)):
            for _b in range(4):
                _row = _g + (8 if _b >= 2 else 0) + _r; _k = _k0 + 2 * _q + (_b & 1)
                FA_T[_h, _row, _k] = _t; FA_W[_h, _row, _k] = _w; FA_B[_h, _row, _k] = _b
FC_T, FC_I = np.zeros((16, 8), np.int64), np.zeros((16, 8), np.int64)
for _t in range(32):
    for _i in range(4):
        FC_T[(_t >> 2) + 8 * (_i >> 1), 2 * (_t & 3) + (_i & 1)] = _t; FC_I[(_t >> 2) + 8 * (_i >> 1), 2 * (_t & 3) + (_i & 1)] = _i

def fp16_keys(key, J, NT):
    # K[j, h, q] (16 x 8): thread t = 4 gid + tig of table entry ((j*2+h)*NT + q)*32 + t holds halves c = 0..3 at
    # (k, n) = (2tig, gid), (2tig+1, gid), (8+2tig, gid), (9+2tig, gid); value (11 bits of v - 1024) / 1024
    K = np.zeros((J, 2, NT, 16, 8))
    for j in range(J):
        for h in range(2):
            for q in range(NT):
                for t in range(32):
                    v = mix64_int(key ^ ((((((j * 2 + h) * NT + q) * 32 + t) + 1) * C_FK) & M64)); g_, tg = t >> 2, t & 3
                    for c, kk in enumerate((2 * tg, 2 * tg + 1, 8 + 2 * tg, 9 + 2 * tg)):
                        K[j, h, q, kk, g_] = (((v >> (16 * c)) & 2047) - 1024) / 1024.0
    return K

def stream_compressions(kw, words):
    # every compression output of standard keyed BLAKE3 over each row of words (n x nw uint32, nw % 16 == 0),
    # in order (n x NB x 8): rule (ii)'s per-round hash outputs
    n, nw = words.shape; NB = nw // 16; NC = -(-NB // 16)
    outs = np.zeros((n, NB, 8), np.uint32); cv = None
    for m in range(NB):
        if m % 16 == 0: cv = np.repeat(kw.astype(np.uint32)[:, None], n, axis=1)
        fl = core_b3.KEYED | (core_b3.CHUNK_START if m % 16 == 0 else 0)
        if m % 16 == 15 or m == NB - 1: fl |= core_b3.CHUNK_END
        if m == NB - 1 and NC == 1: fl |= core_b3.ROOT
        cv = core_b3.compress_np(cv, words[:, 16 * m: 16 * m + 16].T, m >> 4, 64, fl)
        outs[:, m] = cv.T
    return outs

def replay_top(region2d, nblk, lanes, mode, B, S, TN, nonce, optr):
    # task 5, host: addresses (rule i from the NH fold of the data, rule ii from the hash outputs of the traced op
    # outputs), thread hashes from the traced op outputs (exact), and the op itself in float64 against the trace
    # (optr: (nl, S, NT, 32, 4) uint32 = f32 bits). Returns addrs, out, dig, max |y32 - y64| / sum |a k|
    k = keys(nonce); J, NT, WPS = B // 4, TN // 8, TN // 2
    lanes = np.asarray(lanes, dtype=np.uint64); nl = lanes.size
    lanemix = U64(k["kA"]) + lanes * U64(C_LANE); bvec = np.arange(1, B + 1, dtype=np.uint64) * U64(GOLD)
    nh = k["nh"]; K = fp16_keys(k["key"], J, NT)
    words = np.ascontiguousarray(optr.transpose(0, 3, 1, 2, 4)).reshape(nl * 32, S * WPS)   # thread streams
    if mode == 10:
        hs = stream_compressions(k["kw"], words).reshape(nl, 32, S * WPS // 16, 8)
        last = (np.arange(1, S + 1) * WPS // 16) - 1                   # each round's last compression
        hv = hs[:, :, last, :2].astype(np.uint64)                       # (nl, 32, S, 2)
        E = (hv[..., 0] | (hv[..., 1] << U64(32))).sum(axis=1, dtype=np.uint64)                # (nl, S)
    x = mix64_np(lanemix); addrs = np.zeros((nl, S, B), np.uint32); worst = 0.0; dev = region2d.device
    Kint = np.rint(K * 1024).astype(np.int64)                         # keys are i/1024: exact integers
    ex = dict(n=0, diff_exact=0, diff_rne=0, zero=0, bins={})          # request 6: GPU f32 vs exact sum
    if mode in (13, 14):
        MK = mix_keys(k["key"], WPS); MMr = np.array([mix64_int(k["key"] ^ (((r + 1) * C_MM) & M64)) | 1 for r in range(4)], np.uint64)
        D = np.zeros((nl, 4), np.uint64); P = [U64(p) for p in k["P"]]
    if mode == 15:                                                    # request 7: row 0 of mode 14's keys, M_0
        MK1 = mix_keys(k["key"], WPS)[0]; M1 = U64(mix64_int(k["key"] ^ C_MM) | 1); D1 = np.zeros(nl, np.uint64)
    for s in range(S):
        idx = umulhi_np(mix64_np(x[:, None] + bvec[None, :]), nblk); addrs[:, s] = idx
        data = region2d[torch.from_numpy(idx.astype(np.int64)).to(dev)].cpu().numpy().view(np.uint32)
        W = data.reshape(nl, J, 4, 8, 4).reshape(nl, J, 32, 4)
        Wb = W.view(np.uint8).reshape(nl, J, 32, 16)
        A = E4M3[Wb[:, :, FA_T, 4 * FA_W + FA_B]]                       # (nl, J, 2, 16, 16) float64
        Y = np.einsum("ljhrk,jhqkn->lqrn", A, K); Ya = np.einsum("ljhrk,jhqkn->lqrn", np.abs(A), np.abs(K))
        Y32 = optr[:, s].view(np.float32).astype(np.float64)[:, :, FC_T, FC_I]                  # (nl, NT, 16, 8)
        e = float(np.max(np.abs(Y32 - Y) / (Ya + 1e-30)))
        worst = max(worst, e if np.isfinite(e) else float("inf"))       # a NaN or inf output fails the check
        Yi = np.einsum("ljhrk,jhqkn->lqrn", E4M3_I[Wb[:, :, FA_T, 4 * FA_W + FA_B]], Kint)   # exact sum * 2^19, int64
        g64 = Y32 * 524288.0                                           # GPU value * 2^19, exact in float64
        rne = (Yi.astype(np.float64) / 524288.0).astype(np.float32)    # exact sum rounded once to FP32 (RNE)
        d_ex = g64 != Yi.astype(np.float64); d_rn = rne.view(np.uint32) != optr[:, s].view(np.uint32)[:, :, FC_T, FC_I]
        ex["n"] += Yi.size; ex["diff_exact"] += int(d_ex.sum()); ex["diff_rne"] += int(d_rn.sum()); ex["zero"] += int((Yi == 0).sum())
        nzm = Yi != 0
        cl = np.clip(np.floor(np.log2(np.abs(Yi[nzm]).astype(np.float64) / 524288.0)).astype(np.int64), EXB[0], EXB[-1])
        dex, drn = d_ex[nzm], d_rn[nzm]
        for b_ in np.unique(cl):
            m_ = cl == b_
            t_ = ex["bins"].setdefault(int(b_), [0, 0, 0])
            t_[0] += int(m_.sum()); t_[1] += int(dex[m_].sum()); t_[2] += int(drn[m_].sum())
        if mode in (13, 14):                                          # fmix32 per word, keyed fold, Horner per round
            mw = fmix32_np(optr[:, s].reshape(nl, NT, 32, 4)).astype(np.uint64)           # (l, q, t, c)
            mwt = mw.transpose(0, 2, 1, 3).reshape(nl, 32, WPS)                           # word i = 4q + c
            Y6 = (mwt[:, None] * MK[None]).sum(axis=(2, 3), dtype=np.uint64)              # (l, r)
            D = D * MMr[None, :] + Y6
        if mode == 15:                                                # raw f32 bits, one keyed row, Horner per round
            wt = optr[:, s].reshape(nl, NT, 32, 4).transpose(0, 2, 1, 3).reshape(nl, 32, WPS).astype(np.uint64)
            D1 = D1 * M1 + (wt * MK1[None]).sum(axis=(1, 2), dtype=np.uint64)
        sn = U64(((s + 1) * C_STEP) & M64)
        if mode in (9, 11, 13):
            a = (W.astype(np.uint64) + nh[None, None]) & U64(M32)
            F = (a[..., 0] * a[..., 1] + a[..., 2] * a[..., 3]).sum(axis=(1, 2), dtype=np.uint64)
            x = mix64_np(F + lanemix + sn)
        elif mode == 14:
            x = mix64_np(D[:, 0] + P[1] * D[:, 1] + P[2] * D[:, 2] + P[3] * D[:, 3] + lanemix + sn)
        elif mode == 15:
            x = mix64_np(D1 + lanemix + sn)
        else:
            x = mix64_np(E[:, s] + lanemix + sn)
    if mode in (13, 14):
        dig = np.concatenate([D, x[:, None], np.zeros((nl, 1), np.uint64)], axis=1)
        return dict(addrs=addrs, out=x, dig=dig, fp_err=worst, exact=ex)
    if mode == 15:
        return dict(addrs=addrs, out=x, dig=np.stack([D1, x], axis=1), fp_err=worst, exact=ex)
    if mode == 11:                                                    # rotate-xor fold of each thread's words
        f = np.zeros(nl * 32, np.uint64)
        for i in range(words.shape[1]):
            f = (((f << U64(1)) | (f >> U64(31))) & U64(M32)) ^ words[:, i].astype(np.uint64)
        dig = f.astype(np.uint32).reshape(nl, 32)
    else:
        dig = blake3_many(k["kw"], words.view(np.uint8).reshape(nl * 32, -1)).reshape(nl, 256)
    return dict(addrs=addrs, out=x, dig=dig, fp_err=worst, exact=ex)

TOP_TOL = 2.0 ** -14                 # |y32 - y64| <= tol * sum |a k| (f32 accumulation of <= 128 exact products)

