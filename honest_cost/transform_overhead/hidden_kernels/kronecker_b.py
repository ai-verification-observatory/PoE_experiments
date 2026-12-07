# Kronecker transform (U = A1 (x) B1, V = A2 (x) B2, Haar factors), fused U -> SiLU * up -> V -> FP8 in CUDA C++ (wgmma).
# Per token the n-vector is an R x C matrix X (8B: 96 x 128, 32B: 160 x 160); G = A1^T X B1, Y = A2^T H B2.
# SiLU (KB_SILU, every path): 0 = FP32 g / (1 + exp(-g)) with ex2.approx + 3 Newton steps for the reciprocal (default
# since the 2026-10-28 23:40 FP32-SiLU rule); 1 = tanh.approx (old, not allowed for results).
import os, torch
from hidden_kernels import common as C
from hidden_kernels import kronecker_b_cuda as KC
from hidden_kernels import kronecker_b_k32n as KN

VARIANTS = ["kron"]
DIMS = {"8B": (96, 128), "32B": (160, 160)}
_ext = None
_extn = None


def _get_ext():
    global _ext
    if _ext is None: _ext = KC.build(verbose=os.environ.get("KB_VERBOSE") == "1")
    return _ext


def _get_extn():
    global _extn
    if _extn is None: _extn = KN.build(verbose=os.environ.get("KB_VERBOSE") == "1")
    return _extn


def _pad_rows(m, rows):
    out = torch.zeros(rows, m.shape[1], dtype=m.dtype, device=m.device); out[:m.shape[0]] = m
    return out


def _bits(m):
    # bf16 matrix -> int32 tensor of its 16-bit patterns (zero-extended)
    return m.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def sw128_image(mat):
    # rows x K bf16 matrix -> bytes of its 128B-swizzled K-major smem image: K split in 64-wide blocks (zero padded),
    # block kb = rows x 128 B, 16-byte chunk j of row i stored at chunk j ^ (i % 8)
    rows, K = mat.shape; nb = (K + 63) // 64
    padded = torch.zeros(rows, nb * 64, dtype=torch.bfloat16, device=mat.device); padded[:, :K] = mat
    blocks = padded.reshape(rows, nb, 64).permute(1, 0, 2)                       # nb x rows x 64
    i = torch.arange(rows, device=mat.device)[:, None]; k = torch.arange(64, device=mat.device)[None, :]
    pos = (((k // 8) ^ (i % 8)) * 8 + (k % 8)).expand(nb, rows, 64)
    img = torch.zeros_like(blocks).scatter_(2, pos, blocks)
    return img.contiguous().reshape(-1).view(torch.uint8)


def afrag(mat):
    # rows x K bf16 matrix (rows % 64 == 0, K % 16 == 0) -> wgmma A-operand register fragments, int32
    # [rows/64][4 warps][K/16][32 lanes][4 regs]; reg = (lo = M[r][k], hi = M[r][k+1])
    rows, K = mat.shape; dev = mat.device; b = _bits(mat)
    w = torch.arange(rows // 64, device=dev)[:, None, None, None]; wi = torch.arange(4, device=dev)[None, :, None, None]
    kk = torch.arange(K // 16, device=dev)[None, None, :, None]; ln = torch.arange(32, device=dev)[None, None, None, :]
    r0 = 64 * w + 16 * wi + ln // 4; r1 = r0 + 8; kc = 16 * kk + 2 * (ln % 4)
    pair = lambda r, c: b[r, c] | (b[r, c + 1] << 16)
    return torch.stack([pair(r0, kc), pair(r1, kc), pair(r0, kc + 8), pair(r1, kc + 8)], -1).contiguous().reshape(-1)


def sw_image(mat, blocks):
    # rows x K bf16 matrix -> bytes of its K-major smem image, K split in blocks [(mode, width)], mode 1 = SW128
    # (128-byte rows, chunk j of row i at j ^ (i % 8)), 2 = SW64 (64-byte rows, chunk j at j ^ ((i >> 1) % 4))
    rows = mat.shape[0]; dev = mat.device; parts = []; k0 = 0
    i = torch.arange(rows, device=dev)[:, None]
    for mode, kw in blocks:
        k = torch.arange(kw, device=dev)[None, :]
        sh = (i % 8) if mode == 1 else ((i >> 1) & 3)
        pos = (((k // 8) ^ sh) * 8 + k % 8).expand(rows, kw)
        parts.append(torch.zeros(rows, kw, dtype=mat.dtype, device=dev).scatter_(1, pos, mat[:, k0:k0 + kw].contiguous()).reshape(-1))
        k0 += kw
    return torch.cat(parts).contiguous().view(torch.uint8)


K160 = [(1, 64), (1, 64), (2, 32)]


def kperm160():
    # logical K index of the register A fragments -> physical index (16-byte loads: thread p of a k-block of 32 holds
    # elements 8p..8p+7; k-step 2kb+j uses elements 4j..4j+3 of each)
    out = []
    for kap in range(160):
        st, kl = kap // 16, kap % 16; kb, j = st // 2, st % 2
        pp, e = (kl // 2, kl % 2) if kl < 8 else ((kl - 8) // 2, (kl - 8) % 2)
        out.append(32 * kb + 8 * pp + 4 * j + (0 if kl < 8 else 2) + e)
    return torch.tensor(out)


def nperm160():
    # accumulator column n = 8jb + 2p + e -> physical column 40p + 2jb + e (each thread's 40 columns contiguous)
    n = torch.arange(160); jb, p, e = n // 8, (n % 8) // 2, n % 2
    return 40 * p + 2 * jb + e


def epi_perm(rows):
    # row m of the S4 A operand (B2^T) holds c3 = perm[m]: in each 16-row group, rows q and q + 8 -> 2q and 2q + 1
    m = torch.arange(rows); g, r = m // 16, m % 16
    return 16 * g + 2 * (r % 8) + r // 8


def setup(key, variant):
    R, Cc = DIMS[key]
    A1, B1, A2, B2 = C.haar(R, 1), C.haar(Cc, 2), C.haar(R, 3), C.haar(Cc, 4)
    st = dict(U=("kron", [A1, B1]), V=("kron", [A2, B2]), per_token=True, key=key, n=R * Cc,
              debug=os.environ.get("KB_DEBUG") == "1",             # bounds-checked kernel variants (bring-up only)
              noerr=torch.empty(0, dtype=torch.int32, device=C.DEV))
    bf = lambda m: m.to(torch.bfloat16).contiguous()
    if key == "8B":
        impl = os.environ.get("KB_IMPL8", "pp")         # "pp": ping-pong warpgroups (k8p), "v3": lock-step (k8)
        K96 = [(1, 64), (2, 32)]
        st.update(ext=_get_ext(), impl=impl, b1frag=afrag(bf(B1.T)),
                  a1img=sw128_image(bf(A1.T)) if impl == "v3" else sw_image(bf(A1.T), K96),
                  a2img=sw128_image(bf(A2.T)) if impl == "v3" else sw_image(bf(A2.T), K96),
                  b2img=sw128_image(bf(B2.T)[epi_perm(Cc).to(C.DEV)]), grid=torch.cuda.get_device_properties(0).multi_processor_count,
                  noprof=torch.empty(0, dtype=torch.int64, device=C.DEV),
                  single_max=int(os.environ.get("KB_SINGLE_MAX", "0")))   # one token per CTA up to max(grid, this)
    else:
        P, S = kperm160().to(C.DEV), nperm160().to(C.DEV)
        img = lambda m: sw_image(bf(m), K160)
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        impl = os.environ.get("KB_IMPL32", "rs")       # "n": chained k32n; "rs": role split k32; "c": clusters (k32c)
        if impl == "n":
            # k32n (kronecker_b_k32n.py): U role S1 A = B1^T (192-row image), S2 B = A1^T rows; V role S3 A = A2^T
            # register fragments (K in the physical H column order), S4 B = B2 columns permuted to the store order
            pinv = torch.argsort(S)
            nu = int(os.environ.get("KB_NU", "0")) or nsm * 2 // 3
            st.update(extn=_get_extn(), impl=impl, nu=nu, nv=nsm - nu,
                      b1t=sw_image(_pad_rows(bf(B1.T), 192), K160), a1img=sw_image(bf(A1.T), K160),
                      a2frag=afrag(_pad_rows(bf(A2.T[:, pinv]), 192)), b2img=sw_image(bf(B2[:, S].T), K160),
                      err=torch.zeros(1, dtype=torch.int32, device=C.DEV), noprof=torch.empty(0, dtype=torch.int64, device=C.DEV),
                      flags=torch.zeros(8192, dtype=torch.int32, device=C.DEV))
            return st
        st.update(ext=_get_ext(), impl=impl,
                  uimg0=img(B1[P, :].T),          # S1: rows c', K = permuted c        (Q = X B1)
                  uimg1=img(A1[:, S].T),          # S2: rows -> r' = S[n], K = r      (G^T = Q^T A1)
                  vimg0=img(A2[P, :].T),          # S3: rows r'', K = permuted r'      (D3 = H^T A2)
                  vimg1=img(B2[:, S].T),          # S4: rows -> c3 = S[n], K = c'     (Y = D3^T B2)
                  err=torch.zeros(1, dtype=torch.int32, device=C.DEV),
                  noprof=torch.empty(0, dtype=torch.int64, device=C.DEV))
        if impl == "c":
            nc = int(os.environ.get("KB_NC", "0")) or st["ext"].k32c_max_clusters()
            st.update(nc=nc, hring=torch.empty(nc * 2 * 2 * 51200, dtype=torch.uint8, device=C.DEV))   # NSLOT = 2
        else:
            nu = int(os.environ.get("KB_NU", "0")) or nsm * 2 // 3          # U-role CTAs (S1, S2); the rest are V-role
            st.update(nu=nu, nv=nsm - nu, flags=torch.zeros(8192, dtype=torch.int32, device=C.DEV))
    return st


def _run_torch(st, gu, h8, s):
    M = gu.shape[0]; R, Cc = st["R"], st["Cc"]
    x = gu.view(M, 2, R, Cc)
    g = torch.matmul(torch.matmul(st["A1T"], x), st["B1"])                      # A1^T X B1 for gate and up
    h = (torch.nn.functional.silu(g[:, 0].float()) * g[:, 1].float()).to(torch.bfloat16)
    y = torch.matmul(torch.matmul(st["A2T"], h), st["B2"].float().to(torch.bfloat16)).float()
    h8.copy_((y.view(M, R * Cc) / s).clamp(-448., 448.).to(C.F8))


def _check_err(st, err):
    if st["debug"]:
        torch.cuda.synchronize()
        if err.item(): raise RuntimeError(f"kronecker_b: device error flag {err.item():#x} (bounds check or wait timeout)")


def _host_checks(st, gu, h8, s):
    # everything the kernels assume, checked before any launch (a bad pointer must raise here, not fault on the GPU)
    n = st["n"]
    if not (gu.is_cuda and h8.is_cuda and s.is_cuda): raise ValueError("kronecker_b: tensors must be on the GPU")
    if gu.dtype != torch.bfloat16 or gu.dim() != 2 or gu.shape[1] != 2 * n or not gu.is_contiguous():
        raise ValueError(f"kronecker_b: gu must be a contiguous M x {2 * n} bf16 tensor, got {tuple(gu.shape)} {gu.dtype}")
    M = gu.shape[0]
    if M < 1: raise ValueError("kronecker_b: M must be >= 1")
    if h8.dtype != C.F8 or h8.dim() != 2 or tuple(h8.shape) != (M, n) or not h8.is_contiguous():
        raise ValueError(f"kronecker_b: h8 must be a contiguous {M} x {n} float8_e4m3fn tensor")
    if s.dtype != torch.float32 or s.numel() != 1: raise ValueError("kronecker_b: s must be a 1-element float32 tensor")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16 or s.data_ptr() % 4:
        raise ValueError("kronecker_b: gu / h8 must be 16-byte aligned")
    if gu.device != h8.device or gu.device != s.device: raise ValueError("kronecker_b: tensors on different devices")


def run(st, gu, h8, s):
    _host_checks(st, gu, h8, s)
    if st["key"] == "8B":
        if st["impl"] == "v3":
            st["ext"].k8_run(gu, h8, s, st["b1frag"], st["a1img"], st["a2img"], st["b2img"], st["grid"], st["noprof"])
        else:
            err = torch.zeros(1, dtype=torch.int32, device=C.DEV) if st["debug"] else st["noerr"]
            st["ext"].k8p_run(gu, h8, s, st["b1frag"], st["a1img"], st["a2img"], st["b2img"], st["grid"], st["noprof"],
                              st["single_max"], err)
            _check_err(st, err)
    elif st["impl"] == "n":
        M = gu.shape[0]
        if st["flags"].numel() < M:                     # per-token ready counters (the kernel resets them after use)
            st["flags"] = torch.zeros(M, dtype=torch.int32, device=C.DEV)
        if st.get("hbuf") is None or st["hbuf"].numel() < M * 51200:   # H^T images (bf16 160 x 160 per token)
            st["hbuf"] = torch.empty(M * 51200, dtype=torch.uint8, device=C.DEV)
        if st["debug"]: st["err"].zero_()
        st["extn"].k32n_run(gu, h8, s, st["hbuf"], st["flags"], st["b1t"], st["a1img"], st["a2frag"], st["b2img"],
                            st["nu"], st["nv"], st["err"], st["debug"], st.get("prof32", st["noprof"]))
        _check_err(st, st["err"])
    elif st["impl"] == "c":
        if st["debug"]: st["err"].zero_()
        st["ext"].k32c_run(gu, h8, s, st["hring"], st["uimg0"], st["uimg1"], st["vimg0"], st["vimg1"], st["nc"], st["err"],
                           st["debug"])
        _check_err(st, st["err"])
    else:
        M = gu.shape[0]
        if st["flags"].numel() < M:                     # per-token ready flags (the kernel resets them after use)
            st["flags"] = torch.zeros(M, dtype=torch.int32, device=C.DEV)
        if st.get("hbuf") is None or st["hbuf"].numel() < M * 51200:   # H^T scratch (bf16 160 x 160 per token)
            st["hbuf"] = torch.empty(M * 51200, dtype=torch.uint8, device=C.DEV)
        if st["debug"]: st["err"].zero_()
        st["ext"].k32_run(gu, h8, s, st["hbuf"], st["flags"], st["uimg0"], st["uimg1"], st["vimg0"], st["vimg1"], st["nu"], st["nv"],
                          st["err"], st.get("prof32", st["noprof"]), st["debug"])
        _check_err(st, st["err"])
