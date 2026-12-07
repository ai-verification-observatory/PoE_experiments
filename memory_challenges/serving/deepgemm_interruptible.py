# deepgemm_interruptible (cr_pause_dg in the result rows): cooperative (interruptible) DeepGEMM sm90_fp8_gemm_1d2d for
# the pause study (README.md, "Interruptible DeepGEMM"). The patched kernel / scheduler are
# deepgemm_interruptible_1d2d.cuh / deepgemm_interruptible_sched.cuh (patch r5, part of pause_bench.module_hash); the
# rest of DeepGEMM's headers are read from the vLLM venv <POE_VLLM_VENV> (read-only). The venv is never modified.
# From the repository root (PYTHONPATH=.):
#   CPU:  <POE_VLLM_VENV>/bin/python memory_challenges/serving/deepgemm_interruptible.py build   (patched cubins, parallel)
#   GPU:  <POE_VLLM_VENV>/bin/python memory_challenges/serving/pause_bench.py dg                  (the suite; = check --suite dg)
#   Every GPU process pins the patch first (freeze(): per-process snapshot of the two headers, cubins compiled from
#   it); the CPU build is only a compile check.
# Standalone suite (Qwen3-32B-FP8 GEMMs, every DeepGEMM instance chosen for M = 32..8192):
#   1 no pause: patched vs unpatched bit-identical, float64 reference, kernel time ratio
#   2 pauses (early / mid / late / random / repeated) with the armwait challenge: outputs identical, every tile once,
#     responses correct, no bounded wait timed out
#   3 PDL chains, 4 CUDA graphs (oversubscribed grid as a graph node), 5 determinism, 6 pause latency vs unpatched
import os, sys, json, time, glob, re, hashlib, subprocess, argparse, gc
HERE = os.path.dirname(os.path.abspath(__file__))
def _placeholder(name, what):
    # a machine-specific location (README.md, "Placeholders"): an environment variable with no default
    v = os.environ.get(name)
    if not v: raise SystemExit(f"{name} is not set. It must point to {what}; see 'Placeholders' in README.md.")
    return v

VENV = _placeholder("POE_VLLM_VENV", "the root of a Python 3.12 venv with vllm==0.34.0 (torch 2.14.0+cu130)")
DG_ROOT = f"{VENV}/lib/python3.12/site-packages/vllm/third_party/deep_gemm"
TOOLKIT = f"{HERE}/build/serve/cuda_home"                       # serve_challenge's overlay (nvcc 13.5), as vLLM's JIT uses
BUILD = f"{HERE}/build/pause/dg"
OVERLAY = f"{BUILD}/overlay"
CUBINS = f"{BUILD}/cubins"
OUT = f"{HERE}/results/pause"
# vLLM's DeepGEMM JIT cache (unpatched kernels): vLLM's default location, VLLM_CACHE_ROOT (default ~/.cache/vllm)/deep_gemm
DG_CACHE = os.path.join(os.environ.get("VLLM_CACHE_ROOT") or os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "vllm"), "deep_gemm")
SHAPES = [(10240, 5120, "qkv"), (5120, 8192, "o"), (51200, 5120, "gate_up"), (5120, 25600, "down")]
NVCC_FLAGS = ["--cubin", "--gpu-architecture=sm_90a", "-O3", "--compiler-options=-O3",
              "--ptxas-options=--register-usage-level=10", "-std=c++20", "--compiler-options=-fPIC",
              "--compiler-options=-fconcepts", "--expt-relaxed-constexpr", "--expt-extended-lambda",
              "--diag-suppress=39,161,174,177,186,940", "--compiler-options=-Wno-deprecated-declarations,-Wno-abi"]
JOB = os.environ.get("SLURM_JOB_ID", "local")
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# ------------------------------------------------------------------------------------------------------- build
HEADERS = (("deepgemm_interruptible_1d2d.cuh", "deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh"),
           ("deepgemm_interruptible_sched.cuh", "deep_gemm/scheduler/gemm.cuh"))
FROZEN = None          # per-process pin: every cubin a GPU process loads is compiled from its own snapshot

def _src_bytes(): return {s: open(f"{HERE}/{s}", "rb").read() for s, _ in HEADERS}

def _ohash(srcs):
    h = hashlib.sha256()
    for s, _ in HEADERS: h.update(srcs[s])
    h.update(" ".join(NVCC_FLAGS).encode())
    return h.hexdigest()[:12]

def overlay_hash(): return FROZEN["overlay_hash"] if FROZEN else _ohash(_src_bytes())

def freeze(CP, insts=None):
    """Pin the patch for this process (per-process snapshot). Reads the two patched headers once (twice around the module
    hash, which must not change in between), copies them into build/pause/dg/jobs/<job>_<pid>/overlay, compiles every
    instance from that snapshot only (DeepGEMM's own headers come from the read-only venv) and points cubin_path() there
    for the rest of the process; the shared build/pause/dg/overlay and cubins/ are never read by a GPU process. Refuses
    (exit 3) on any mismatch."""
    global FROZEN
    if FROZEN: return FROZEN
    s1 = _src_bytes(); mh = CP.module_hash(); s2 = _src_bytes()
    if s1 != s2:
        log(f"DG PIN REFUSED: module hash at start {mh[:12]}, headers stable {s1 == s2}")
        sys.exit(3)
    d = f"{BUILD}/jobs/{JOB}_{os.getpid()}"
    for s, dst in HEADERS:
        p = f"{d}/overlay/{dst}"; os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh: fh.write(s1[s])
    snap = {s: open(f"{d}/overlay/{dst}", "rb").read() for s, dst in HEADERS}
    if snap != s1: log("DG PIN REFUSED: snapshot differs from the headers read"); sys.exit(3)
    FROZEN = dict(dir=d, overlay=f"{d}/overlay", cubins=f"{d}/cubins", overlay_hash=_ohash(s1), module_hash=mh)
    os.makedirs(FROZEN["cubins"], exist_ok=True)
    insts = parse_cache_instances() if insts is None else insts
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time(); nj = max(1, len(os.sched_getaffinity(0)))
    with ThreadPoolExecutor(max_workers=nj) as ex: out = list(ex.map(compile_one, insts))
    fails = [args_key(t) for t, (p, _, _) in zip(insts, out) if p is None]
    FROZEN.update(compiled=len(insts) - len(fails), failed=fails, compile_s=round(time.time() - t0, 1))
    log(f"DG pinned: module {mh[:12]}, overlay {FROZEN['overlay_hash']}, snapshot {d}; "
        f"compiled {FROZEN['compiled']} / {len(insts)} instances from it in {FROZEN['compile_s']} s ({nj} workers)")
    return FROZEN

def make_overlay():
    # include dir placed before DeepGEMM's: the two patched headers under their upstream names (copied, hash-checked)
    for src, dst in (("deepgemm_interruptible_1d2d.cuh", "deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh"),
                     ("deepgemm_interruptible_sched.cuh", "deep_gemm/scheduler/gemm.cuh")):
        p = f"{OVERLAY}/{dst}"; os.makedirs(os.path.dirname(p), exist_ok=True)
        data = open(f"{HERE}/{src}", "rb").read()
        if not os.path.exists(p) or open(p, "rb").read() != data:
            tmp = p + f".tmp{os.getpid()}"; open(tmp, "wb").write(data); os.replace(tmp, p)

def args_key(t): return "_".join(str(x) for x in t)

def kernel_src(t):
    # t: (major, sm, sn, sk, groups, bm, bn, bk, swa, swb, swd, stages, tma_thr, math_thr, mc, mc_on_a, nsm, gemm_type)
    major = "cute::UMMA::Major::K" if t[0] == "K" else "cute::UMMA::Major::MN"
    vals = ", ".join(str(x) for x in t[1:14]) + f", {t[14]}, {'true' if t[15] else 'false'}, {t[16]}, GemmType::{t[17]}"
    return ("#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>\n\nusing namespace deep_gemm;\n\n"
            "static void __instantiate_kernel() {\n    auto ptr = reinterpret_cast<void*>(&sm90_fp8_gemm_1d2d_impl<\n"
            f"        {major},\n        {vals},\n        cutlass::bfloat16_t\n    >);\n}};\n")

def cubin_path(t):
    if FROZEN: return f"{FROZEN['cubins']}/{args_key(t)}.cubin"
    return f"{CUBINS}/{overlay_hash()}/{args_key(t)}.cubin"     # CPU build only

def compile_one(t):
    out = cubin_path(t)
    if os.path.exists(out): return out, 0.0, ""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d = f"{BUILD}/tmp/{args_key(t)}.{os.getpid()}"; os.makedirs(d, exist_ok=True)
    open(f"{d}/kernel.cu", "w").write(kernel_src(t))
    cmd = [f"{TOOLKIT}/bin/nvcc", f"{d}/kernel.cu", "--output-file", f"{d}/kernel.cubin"] + NVCC_FLAGS + \
          ["--include-path", FROZEN["overlay"] if FROZEN else OVERLAY, "--include-path", f"{DG_ROOT}/include"]
    t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0: return None, time.time() - t0, r.stderr[-3000:]
    os.replace(f"{d}/kernel.cubin", out)
    return out, time.time() - t0, ""

def parse_cache_instances():
    out = set()
    for d in glob.glob(f"{DG_CACHE}/cache/sm90_fp8_gemm_1d2d.*"):
        s = " ".join(open(f"{d}/kernel.cu").read().split())
        m = re.search(r"sm90_fp8_gemm_1d2d_impl< (.*?) >\);", s)
        if not m: continue
        t = parse_args_text(m.group(1))
        if t and (t[2], t[3]) in [(n, k) for n, k, _ in SHAPES]: out.add(t)
    return sorted(out)

def parse_args_text(txt):
    parts = [p.strip() for p in txt.replace("cutlass::bfloat16_t", "").strip().rstrip(",").split(",")]
    parts = [p for p in parts if p]
    if len(parts) != 18: return None
    major = "K" if parts[0].endswith("K") or parts[0].endswith(")0") else "MN"
    nums = [int(re.sub(r"[^0-9]", "", p)) for p in parts[1:14]]
    mc = int(re.sub(r"[^0-9]", "", parts[14])); mca = parts[15] in ("true", "1")
    nsm = int(re.sub(r"[^0-9]", "", parts[16])); gt = parts[17].split("::")[-1]
    gt = {"0": "Normal", "(deep_gemm::GemmType)0": "Normal"}.get(gt, gt)
    return (major, *nums, mc, mca, nsm, gt)

def demangled_args(name):
    r = subprocess.run(["c++filt"], input=name, capture_output=True, text=True).stdout.strip()
    m = re.search(r"sm90_fp8_gemm_1d2d_impl<(.*)>\(", r)
    if not m: return None, r
    txt = m.group(1).replace("(cute::UMMA::Major)0", "K").replace("(cute::UMMA::Major)1", "MN")
    txt = re.sub(r"\(deep_gemm::GemmType\)0", "Normal", txt)
    return parse_args_text(txt), r

def build(a):
    from concurrent.futures import ThreadPoolExecutor
    make_overlay()
    inst = parse_cache_instances()
    log(f"overlay {overlay_hash()}; {len(inst)} instances from vLLM's DeepGEMM cache for the Qwen3-32B shapes")
    t0 = time.time(); fails = []
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for t, (p, dt, err) in zip(inst, ex.map(compile_one, inst)):
            if p is None: fails.append((t, err)); log(f"FAILED {args_key(t)}: {err[-800:]}")
    log(f"built {len(inst) - len(fails)} / {len(inst)} patched cubins in {time.time() - t0:.0f} s -> {CUBINS}/{overlay_hash()}")
    json.dump([list(t) for t in inst], open(f"{BUILD}/instances.json", "w"))
    sys.exit(1 if fails else 0)

# ------------------------------------------------------------------------------------------------------- suite
def suite(a, CP):
    import numpy as np, torch
    san = os.environ.get("HK_SANITIZE") == "1"
    e = CP.ext()                                          # pause_bench's extension first (keeps its own CUDA_HOME build)
    os.environ["CUDA_HOME"] = TOOLKIT; os.environ["PATH"] = f"{VENV}/bin:{TOOLKIT}/bin:" + os.environ.get("PATH", "")
    os.environ["DG_JIT_CACHE_DIR"] = DG_CACHE
    import vllm.third_party.deep_gemm as dg
    from vllm.third_party.deep_gemm.utils.math import per_token_cast_to_fp8, per_block_cast_to_fp8
    fz = freeze(CP); oh = fz["overlay_hash"]
    log(f"dg suite (sanitizer pass {san}); module {CP.module_hash()[:12]}; overlay {oh}; DeepGEMM {DG_ROOT}; "
        f"num_sms {dg.get_num_sms()}; pdl {dg.get_pdl() if hasattr(dg, 'get_pdl') else None}")
    dev = "cuda"; res = dict(job=JOB, cmd="dg", sanitizer=san, module_hash=CP.module_hash(), overlay=oh, instances=[], fails=[],
                             pin={k: v for k, v in fz.items() if k != "failed"}, pin_failed=fz["failed"])
    if fz["failed"]: res["fails"].append(f"{len(fz['failed'])} instances failed to compile from the snapshot")
    print_rows = []
    e.set_carveout(100)
    region = CP.make_region((256 if san else 4096) * 2 ** 20)
    pz = CP.Pauser(region, B=8, mech="armwait", signal_pause=True)
    pzchk = CP.Pauser(region, B=8, mech="plain")
    gstream = torch.cuda.Stream(priority=0)
    # bounded waits: 50 ms at full speed; 1 s under memcheck (the challenge alone takes ~65-110 ms there), so the
    # cluster mailbox bound (4 x timeout + 100 ms) stays far above one sanitized tile
    NSM = 132; P_EXTRA = 3; TO_NS = 1_000_000_000 if san else 50_000_000
    nonce = [97_000_000]
    def sync_stream(s, to=120.0):
        t0 = time.time()
        while not s.query():
            if time.time() - t0 > to: return False
            time.sleep(0.0005)
        return True
    def pad_like(t, pad_bytes=1 << 16):
        # same shape / strides in a larger allocation (scale buffers: keeps TMA over-reads inside our own memory)
        need = (max((sz - 1) * st for sz, st in zip(t.shape, t.stride())) + 1) if t.numel() else 1
        buf = torch.zeros(need + pad_bytes // t.element_size(), dtype=t.dtype, device=t.device)
        v = buf.as_strided(t.shape, t.stride()); v.copy_(t); return v, buf
    def capture(A, sfa, B, sfb, D):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        # relaxed: under memcheck the uncached allocator may cudaMalloc during capture; this graph is never replayed,
        # only its single kernel node's launch parameters are read
        with torch.cuda.graph(g, capture_error_mode="relaxed"):
            dg.fp8_gemm_nt((A, sfa), (B, sfb), D, disable_ue8m0_cast=True)
        info = e.dg_extract(g.raw_cuda_graph())
        return info, g
    def challenge_ok(nonces_resps):
        bad = 0
        for nn, rr in nonces_resps:
            pzchk.trigger(nn); pzchk.wait(60_000); bad += pzchk.resp_hex()[0] != rr
        return bad
    def run_seq(hs, which, grid, ctl, stats_l, hits_l, trig_fracs, t_seq_ns, pdl=0, cnt=True):
        """enqueue len(hs) launches on gstream, trigger the armed challenge at the given fractions of t_seq_ns after
        the enqueue (each trigger waits for its response before the next is armed); returns trigger rows."""
        rows = []
        for st in stats_l: st.zero_()
        for hh in hits_l: hh.zero_()
        torch.cuda.synchronize()
        cal0 = pz.calibrate(500)
        if trig_fracs: pz.arm()
        t_enq = time.monotonic_ns()
        with torch.cuda.stream(gstream):
            for j, h in enumerate(hs):
                e.dg_launch(h, which, grid, ctl.data_ptr(), stats_l[j].data_ptr(), hits_l[j].data_ptr(),
                            pz.cnt.data_ptr() if (cnt and which == 1) else 0, pz.grid, NSM, TO_NS, pdl,
                            gstream.cuda_stream)
        for k, fr in enumerate(trig_fracs):
            if k > 0: pz.arm()
            tt = t_enq + int(fr * t_seq_ns)
            while time.monotonic_ns() < tt: pass
            nn = nonce[0]; nonce[0] += 1
            t0, t1, seq = pz.trigger(nn); w = pz.wait(60_000)
            ts, tend = pz.stamps()
            rows.append(dict(nonce=nn, t_trig=t0, wait_ok=w[0] > 0, err=int(w[2]), resp=pz.resp_hex()[0], _ts=ts, _tend=tend))
        ok = sync_stream(gstream)
        if not ok:
            if trig_fracs: pz.disarm()
            sync_stream(gstream, 120.0)
        torch.cuda.synchronize()
        cal1 = pz.calibrate(500)
        for r in rows:
            o = CP.off_interp(cal0, cal1, r["t_trig"]); r.update(CP.analyse(r.pop("_ts"), r.pop("_tend"), r["t_trig"] + o))
        return ok, rows

    for (N, K, nm) in SHAPES:
        if N % 8 or K % 128:                              # replaces the device-side check removed from the copy
            res["fails"].append(f"{nm}: N % 8 or K % 128 nonzero"); break
        g = torch.Generator(device=dev).manual_seed(N * 7 + K)
        Mmax = 8192
        x = (torch.randn(Mmax, K, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        w = (torch.randn(N, K, device=dev, generator=g) * 0.05).to(torch.bfloat16)
        A, sfa = per_token_cast_to_fp8(x, use_ue8m0=True); B, sfb0 = per_block_cast_to_fp8(w, use_ue8m0=True)
        del x, w
        sfb, _sfb_buf = pad_like(sfb0.contiguous())
        A2 = A.clone(); B2 = B.clone(); sfb2, _sfb2_buf = pad_like(sfb)          # retarget check: same values, other addresses
        Dfull = torch.empty(Mmax, N, dtype=torch.bfloat16, device=dev)
        # ---- discovery: which instance DeepGEMM's heuristic picks for every M (capture only, nothing executed)
        Ms = sorted(set(range(32, Mmax + 1, a.mstep)) | {32, 48, 64, 96, 128, Mmax})
        sfa_al = {}; inst_of = {}; names = {}
        t0 = time.time()
        for M in Ms:
            sa, sbuf = pad_like(dg.get_mn_major_tma_aligned_tensor(sfa[:M].contiguous()))
            sfa_al[M] = (sa, sbuf)
            info, gr = capture(A[:M], sa, B, sfb, Dfull[:M])
            if info[7] != 1: res["fails"].append(f"{nm} M={M}: {info[7]} kernel nodes in DeepGEMM's capture"); continue
            name = e.dg_name(info[0]); t, dem = demangled_args(name) if name not in names else (names[name], None)
            names[name] = t; inst_of.setdefault(t, []).append(M)
            del gr
        log(f"{nm} N={N} K={K}: {len(inst_of)} instances over M = 32..{Mmax} (step {a.mstep}; {time.time() - t0:.0f} s)")
        for t, mlist in sorted(inst_of.items(), key=lambda kv: kv[1][0]):
            bm, bn, stages, mc, mca = t[5], t[6], t[11], t[14], t[15]
            label = f"{nm} BM{bm} BN{bn} st{stages} mc{mc}{'A' if mca else ''}"
            cub = cubin_path(t)
            rec = dict(shape=nm, N=N, K=K, args=list(t), label=label, M_range=[mlist[0], mlist[-1]], n_M=len(mlist), tests=[])
            if not os.path.exists(cub):
                p_, dt_, err_ = compile_one(t)
                if p_ is None: res["fails"].append(f"{label}: patched compile failed"); rec["error"] = err_[-500:]; res["instances"].append(rec); continue
            test_Ms = [mlist[0]] if san else sorted({mlist[0], mlist[-1]} | ({m for m in mlist if m % bm} and {min(m for m in mlist if m % bm)}))
            for M in test_Ms:
                tr = dict(M=M); fails = []
                sa = sfa_al[M][0]
                nblk = -(-M // bm) * -(-N // bn)
                # per-launch output buffers: one DeepGEMM capture each (its TMA descriptors point at that buffer)
                t_un = None
                L = 2 if san else 6
                Ds = [torch.empty(M, N, dtype=torch.bfloat16, device=dev) for _ in range(L)]
                infos = [capture(A[:M], sa, B, sfb, D)[0] for D in Ds]
                hs = [i[0] for i in infos]
                regs = [e.dg_load_patched(h, cub) for h in hs][0]
                grid0, cl = infos[0][1], infos[0][4]
                gridP = NSM * (1 + P_EXTRA)
                tr.update(grid=grid0, cluster=cl, smem=infos[0][3], block=infos[0][2], tiles=nblk, regs_patched=regs[0],
                          regs_unpatched=regs[3], static_smem_patched=regs[1], static_smem_unpatched=regs[4],
                          local_bytes_patched=regs[2], local_bytes_unpatched=regs[5])
                # local memory (ptxas spills): upstream's BN192 instances already spill (224-248 B stack at the 168
                # register cap); a failure is spilling where upstream does not, or > 64 B more than upstream
                if (regs[5] == 0 and regs[2] > 0) or regs[2] > regs[5] + 64:
                    fails.append(f"patched kernel uses {regs[2]} B local memory (unpatched {regs[5]} B)")
                ctl = torch.zeros(8, dtype=torch.int32, device=dev)   # cp_ctl u32[8] (r5)
                stats_l = [torch.zeros(8, dtype=torch.int32, device=dev) for _ in range(L)]
                hits_l = [torch.zeros(nblk, dtype=torch.int32, device=dev) for _ in range(L)]
                # 1. reference (unpatched, DeepGEMM's own kernel and launch parameters)
                with torch.cuda.stream(gstream):
                    for h in hs: e.dg_launch(h, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, gstream.cuda_stream)
                sync_stream(gstream); torch.cuda.synchronize()
                ref = Ds[0].clone()
                same_un = all(torch.equal(D.view(torch.int16), ref.view(torch.int16)) for D in Ds)
                if not same_un: fails.append("unpatched runs differ")
                def check_outputs(tag, n_launch=L):
                    ok = all(torch.equal(Ds[j].view(torch.int16), ref.view(torch.int16)) for j in range(n_launch))
                    hit_ok = all(bool((hits_l[j] == 1).all()) for j in range(n_launch))
                    st = torch.stack(stats_l[:n_launch]).cpu().numpy()
                    tiles_ok = bool((st[:, 0] == nblk).all())
                    to = int(st[:, 3].sum()); mto = int(st[:, 4].sum()); exits = st[:, 1].tolist()
                    if not ok: fails.append(f"{tag}: output differs from the uninterrupted result")
                    if not hit_ok: fails.append(f"{tag}: tile hit counts not all 1")
                    if not tiles_ok: fails.append(f"{tag}: tile count {st[:, 0].tolist()} != {nblk}")
                    if mto: fails.append(f"{tag}: {mto} mailbox timeouts")
                    if to and not san: fails.append(f"{tag}: {to} pause-wait timeouts")
                    return dict(identical=ok, tiles_once=hit_ok, exits=exits, waits=st[:, 2].tolist(), wait_timeouts=to, mailbox_timeouts=mto)
                def clear_D():
                    for D in Ds: D.fill_(0)
                # 2. no pause (flag never set): bit identity, exactly-once tiles, determinism (3 rounds), ctl reset
                for rnd in range(1 if san else 3):
                    clear_D()
                    ok, _ = run_seq(hs, 1, gridP, ctl, stats_l, hits_l, [], 1, cnt=True)
                    tr[f"nopause_{rnd}"] = check_outputs(f"no pause round {rnd}")
                    if not ok: fails.append("no pause: GEMM stream did not finish in 120 s")
                if int(ctl.abs().sum().item()) != 0: fails.append(f"control words not reset: {ctl.tolist()}")
                # float64 reference (first M of an instance; full pass)
                if not san and M == test_Ms[0]:
                    af = (A[:M].float() * sfa[:M].repeat_interleave(128, dim=1)[:, :K]).double()
                    bf = (B.float() * sfb0.repeat_interleave(128, dim=0)[:N].repeat_interleave(128, dim=1)[:, :K]).double()
                    r64 = af @ bf.t(); dd = ref.double()
                    rms = float(r64.pow(2).mean().sqrt()); err = float(((dd - r64).abs() / (r64.abs() + rms)).max())
                    tr["fp64_max_rel_err"] = err
                    if err > 0.02: fails.append(f"float64 reference: max relative error {err:.3g}")
                    del af, bf, r64, dd
                # kernel time: unpatched vs patched (flag polled, never set), 20 back-to-back launches each
                if not san:
                    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                    reps = 20
                    with torch.cuda.stream(gstream):
                        for which, gr_ in ((0, 0), (1, gridP), (0, 0), (1, NSM * 2)):
                            pass
                    def timeit(which, grid_):
                        st_ = torch.cuda.Event(enable_timing=True); en_ = torch.cuda.Event(enable_timing=True)
                        with torch.cuda.stream(gstream):
                            e.dg_launch(hs[0], which, grid_, ctl.data_ptr(), 0, 0, pz.cnt.data_ptr() if which else 0, pz.grid, NSM, TO_NS, 0, gstream.cuda_stream)
                            st_.record(gstream)
                            for _ in range(reps):
                                e.dg_launch(hs[0], which, grid_, ctl.data_ptr(), 0, 0, pz.cnt.data_ptr() if which else 0, pz.grid, NSM, TO_NS, 0, gstream.cuda_stream)
                            en_.record(gstream)
                        sync_stream(gstream); return st_.elapsed_time(en_) * 1e3 / reps
                    t_un = timeit(0, 0); t_p = timeit(1, gridP); t_p1 = timeit(1, NSM * 2); t_un2 = timeit(0, 0)
                    tr.update(t_unpatched_us=(t_un + t_un2) / 2, t_patched_us=t_p, t_patched_grid2x_us=t_p1,
                              time_ratio=t_p / ((t_un + t_un2) / 2), time_ratio_grid2x=t_p1 / ((t_un + t_un2) / 2))
                    t_k = (t_un + t_un2) / 2 * 1e3
                else:
                    t0_ = time.time()
                    with torch.cuda.stream(gstream): e.dg_launch(hs[0], 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, gstream.cuda_stream)
                    sync_stream(gstream); t_k = (time.time() - t0_) * 1e9
                # 2. pauses: early / mid / late / random / repeated (outputs, tiles once, responses, timeouts)
                nr = []
                modes = {"early": [0.0], "mid": [0.5], "late": [0.92], "random": [float(np.random.default_rng(M).uniform(0, 1))],
                         "repeated": [0.15, 0.45, 0.75]}
                if san: modes = {"mid": [0.5], "repeated": [0.1, 0.6]}
                for mode, frs in modes.items():
                    clear_D()
                    ok, rows = run_seq(hs, 1, gridP, ctl, stats_l, hits_l, frs, L * t_k)
                    c = check_outputs(f"pause {mode}"); c["last_sm_us"] = [r["last_sm_us"] for r in rows]
                    c["main_us"] = [r["main_us"] for r in rows]; c["wait_ok"] = all(r["wait_ok"] and r["err"] == 0 for r in rows)
                    if not ok: fails.append(f"pause {mode}: GEMM stream did not finish")
                    if not c["wait_ok"]: fails.append(f"pause {mode}: challenge wait / error")
                    nr += [(r["nonce"], r["resp"]) for r in rows]
                    tr[f"pause_{mode}"] = c
                # 3. PDL chain (programmatic dependent launch between consecutive patched GEMMs), paused mid-chain
                clear_D()
                ok, rows = run_seq(hs, 1, gridP, ctl, stats_l, hits_l, [0.5], L * t_k, pdl=1)
                tr["pdl_chain"] = check_outputs("PDL chain"); nr += [(r["nonce"], r["resp"]) for r in rows]
                if not ok: fails.append("PDL chain: did not finish (deadlock?)")
                # 4. CUDA graph: hit-counter resets + L patched launches captured; replayed without and with a pause
                gg = torch.cuda.CUDAGraph(); cs = torch.cuda.Stream()
                gc.collect(); gc_on = gc.isenabled(); gc.disable()     # release fix: no garbage collection inside the
                try:                                                   # capture (see pause_bench.Workload)
                    with torch.cuda.graph(gg, stream=cs):
                        for j in range(L): stats_l[j].zero_(); hits_l[j].zero_()
                        for j, h in enumerate(hs):
                            e.dg_launch(h, 1, gridP, ctl.data_ptr(), stats_l[j].data_ptr(), hits_l[j].data_ptr(), pz.cnt.data_ptr(),
                                        pz.grid, NSM, TO_NS, 0, torch.cuda.current_stream().cuda_stream)
                finally:
                    if gc_on: gc.enable()
                for rep in range(2):
                    clear_D(); torch.cuda.synchronize()
                    trig = rep == 1
                    if trig: pz.arm()
                    t_enq = time.monotonic_ns()
                    with torch.cuda.stream(gstream): gg.replay()
                    rows = []
                    if trig:
                        while time.monotonic_ns() < t_enq + int(0.5 * L * t_k): pass
                        nn = nonce[0]; nonce[0] += 1; pz.trigger(nn); w = pz.wait(60_000)
                        rows.append((nn, pz.resp_hex()[0])); nr += rows
                    ok = sync_stream(gstream); torch.cuda.synchronize()
                    tr[f"graph_replay_{rep}"] = check_outputs(f"graph replay {rep}")
                    if not ok: fails.append(f"graph replay {rep}: did not finish")
                del gg
                # 7. retargeting (the vLLM path, dg_launch_v): the template captured for Ds[0] pointed at a second input set
                # and Ds[1]; its parameter bytes must equal DeepGEMM's own capture for those buffers before it is launched
                sa2, _sa2_buf = pad_like(sa)
                info2, _g2 = capture(A2[:M], sa2, B2, sfb2, Ds[1])
                h_rt = e.dg_retarget(hs[0], A2[:M].data_ptr(), sa2.data_ptr(), B2.data_ptr(), sfb2.data_ptr(), Ds[1].data_ptr(), M)
                nd = e.dg_blob_cmp(h_rt, info2[0]); tr["retarget_blob_diff_bytes"] = nd
                if nd != 0: fails.append(f"retarget: parameters differ from DeepGEMM's own capture ({nd} bytes)")
                else:
                    clear_D(); torch.cuda.synchronize()
                    with torch.cuda.stream(gstream):
                        e.dg_launch_v(hs[0], A2[:M].data_ptr(), sa2.data_ptr(), B2.data_ptr(), sfb2.data_ptr(), Ds[1].data_ptr(), M,
                                      gridP, ctl.data_ptr(), pz.cnt.data_ptr(), pz.grid, NSM, TO_NS, gstream.cuda_stream)
                    okr = sync_stream(gstream); torch.cuda.synchronize()
                    tr["retarget_identical"] = bool(okr and torch.equal(Ds[1].view(torch.int16), ref.view(torch.int16)))
                    if not tr["retarget_identical"]: fails.append("retarget: launch output differs from the reference")
                    if int(ctl.abs().sum().item()) != 0: fails.append(f"retarget: control words not reset: {ctl.tolist()}")
                e.dg_free(h_rt); del _g2, sa2, _sa2_buf
                # 6. pause latency: patched vs unpatched, random triggers (full pass)
                if not san:
                    lat = {}
                    for which in (1, 0):
                        ls_, mn_ = [], []
                        for k in range(a.ntrig):
                            fr = float(np.random.default_rng(1000 * k + M + which).uniform(0.05, 0.95))
                            clear_D()
                            ok, rows = run_seq(hs, which, gridP if which else 0, ctl, stats_l, hits_l, [fr], L * t_k)
                            ls_ += [r["last_sm_us"] for r in rows]; mn_ += [r["main_us"] for r in rows]
                            nr += [(r["nonce"], r["resp"]) for r in rows]
                            if which == 1: check_outputs(f"latency trial {k}")
                        lat["patched" if which else "unpatched"] = dict(last_sm=CP.dist(ls_), main=CP.dist(mn_))
                    tr["latency"] = lat
                bad = challenge_ok(nr); tr["responses"] = len(nr); tr["responses_bad"] = bad
                if bad: fails.append(f"{bad} of {len(nr)} challenge responses wrong")
                tr["fails"] = fails; rec["tests"].append(tr)
                for f_ in fails: res["fails"].append(f"{label} M={M}: {f_}")
                lt = tr.get("latency", {})
                log(f"{label:34s} M={M:5d} tiles {nblk:5d} grid {grid0}x{cl} -> {gridP}: "
                    f"{'PASS' if not fails else 'FAIL ' + '; '.join(fails)} | t {tr.get('t_unpatched_us', 0):.1f} -> "
                    f"{tr.get('t_patched_us', 0):.1f} us ({tr.get('time_ratio', 0):.3f}) | last SM med "
                    f"{(lt.get('patched', {}).get('last_sm') or {}).get('median', float('nan')):.1f} vs "
                    f"{(lt.get('unpatched', {}).get('last_sm') or {}).get('median', float('nan')):.1f} us | regs {regs[0]}/{regs[3]}")
                del Ds, hs, infos, hits_l, stats_l
                torch.cuda.empty_cache()
                if res["fails"] and a.stop_on_fail: break
            res["instances"].append(rec)
            if res["fails"] and a.stop_on_fail: break
        del A, B, sfa, sfb, Dfull, sfa_al, A2, B2, sfb2, _sfb2_buf
        torch.cuda.empty_cache()
        if res["fails"] and a.stop_on_fail: break
    p = CP.write_json(f"{JOB}_dg_suite{'_san' if san else ''}.json", res)
    n_t = sum(len(r["tests"]) for r in res["instances"])
    log(f"wrote {p}; {len(res['instances'])} instances, {n_t} instance-M tests, {len(res['fails'])} failures")
    if res["fails"]:
        for f_ in res["fails"][:40]: log(f"  FAIL {f_}")
        log("DG SUITE FAILED"); sys.exit(1)
    log("DG SUITE PASSED")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build"]); ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args(); build(a)
