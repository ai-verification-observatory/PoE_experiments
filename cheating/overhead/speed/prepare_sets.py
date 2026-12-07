# Data of the inference red team (README.md, "The rules"): Qwen3-8B down_proj shapes, 36 layers, four sets.
#   lowrank_kron     arm A: down_l = A_l B_l (rank 8), declared under the Kronecker neuron transform
#   sparse_resid     arm B: every neuron 8-sparse in one shared Haar basis; neuron side P only (c = 0)
#   sparse_hadamard  arm B, Hadamard H12 (x) H4 (x) H16 (x) H16 with random signs (c = 48)
#   sparse_kron      arm B, Kronecker Haar 96 x 128 (c = 224)
# Protocol steps as memory_challenges/declared_table/pipeline.py (its quantise, mask and transform functions), at 8B
# shapes: exact float64 originals, down' = Q^T down P V in float64 (neuron_quality.draw: the transform_overhead
# factorisations), block FP8 by RTN, then the GPTQ stand-in mask (memory_challenges/declared_table/mask.json). Writes raw
# files plus manifest.json per set to <POE_SCRATCH>/infer_rt/<set>/ (README.md).
# Usage (from the repository root, PYTHONPATH=.):
#   CPU test, small shapes:  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python cheating/overhead/speed/prepare_sets.py test
#   full (torch only, one GPU, 128 GB RAM, about 30 s on an H100; 7.8 GB written):
#                            POE_SCRATCH=<POE_SCRATCH> python cheating/overhead/speed/prepare_sets.py run [set ...]
import os, sys, json, math, time, hashlib, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (REPO, os.path.join(REPO, "memory_challenges", "declared_table")):
    if p not in sys.path: sys.path.insert(0, p)
import torch
from common import neuron_quality as NQ
from common import paths
import pipeline as PL                          # memory_challenges/declared_table/pipeline.py
from common import master_rotation as MR

SEED = 20261118
OSEED, TSEED, NSEED, MSEED, ASEED = SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4   # originals, Q, neuron draws, mask, acts
STD, RANK, TERMS, MTOK = 0.02, 8, 8, 64
FULL = dict(L=36, D=4096, N=12288)
SETS = {"lowrank_kron": ("lowrank", "kron"), "sparse_resid": ("sparse", "resid"),
        "sparse_hadamard": ("sparse", "hadamard"), "sparse_kron": ("sparse", "kron")}
ROOT = None                                    # <POE_SCRATCH>/infer_rt, set for "run" below
JOB = os.environ.get("SLURM_JOB_ID", "local")

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

class Out:
    # a raw little-endian file written in pieces, hashed as it is written
    def __init__(self, path): self.path, self.f, self.h, self.n = path, open(path, "wb"), hashlib.sha256(), 0
    def write(self, t):
        b = t.detach().contiguous().cpu().numpy().tobytes(); self.f.write(b); self.h.update(b); self.n += len(b)
    def close(self):
        self.f.close(); return dict(file=os.path.basename(self.path), bytes=self.n, sha256=self.h.hexdigest())

def neuron_draw(kind, n, l, dev):
    # layer l's permutation and V stages (neuron_quality.draw with this exercise's seed; resid: P only)
    NQ.NSEED = NSEED
    if kind == "resid":
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(NSEED + 10 * l)).to(dev)
        return perm, []
    with PL._factors_on_cpu():
        perm, U, V = NQ.draw(kind, n, l, "cpu")
    return perm.to(dev), [tuple(x.to(dev) if torch.is_tensor(x) else x for x in s) for s in V]

def stages_cpu(V):
    out = []
    for s in V:
        if s[0] == "kfac": out.append(dict(kind="kfac", f=s[1].cpu(), dims=list(s[3]), axis=s[4]))
        elif s[0] == "sign": out.append(dict(kind="sign", d=s[1].cpu()))
        else: out.append(dict(kind=s[0], f=s[1].cpu()))
    return out

def originals_lowrank(l, D, N, dev):
    g = torch.Generator(device=dev).manual_seed(OSEED + l)
    sd = math.sqrt(STD / math.sqrt(RANK))                       # entries of A B have std 0.02
    A = torch.randn(D, RANK, generator=g, device=dev, dtype=torch.float64) * sd
    B = torch.randn(RANK, N, generator=g, device=dev, dtype=torch.float64) * sd
    return A, B

def originals_sparse(l, D, N, dev):
    # 8 distinct atoms per neuron (uniform), random signs; alpha gives entries of std 0.02 (columns of norm alpha sqrt 8)
    g = torch.Generator(device=dev).manual_seed(OSEED + 1000 + l)
    idx = torch.rand(N, D, generator=g, device=dev, dtype=torch.float32).topk(TERMS, dim=1).indices   # [N, 8]
    sign = (torch.randint(0, 2, (N, TERMS), generator=g, device=dev) * 2 - 1).to(torch.int8)
    alpha = STD * math.sqrt(D / TERMS)
    return idx, sign, alpha

def basis(D, dev):
    return MR.haar_orthogonal(D, OSEED + 999).to(dev).double()      # atoms are its columns

def acts(l, N, dev, M=MTOK):
    # per (token, 128 neurons) E4M3 activations with float32 scales (Qwen3-FP8's dynamic per-token-group format)
    g = torch.Generator(device=dev).manual_seed(ASEED + l)
    h = torch.randn(M, N, generator=g, device=dev, dtype=torch.float32).view(M, N // 128, 128)
    s = (h.abs().amax(-1) / 448.0).clamp_min(1e-12)
    c = (h / s[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(M, N)
    return c, s

def build_set(name, L, D, N, dev, root, mask, Q, Rb, Bf, check_rows=256):
    form, kind = SETS[name]
    d = os.path.join(root, name); os.makedirs(d, exist_ok=True)
    outs = {k: Out(os.path.join(d, k)) for k in ["codes.u8", "scales.f32", "act_codes.u8", "act_scales.f32", "ref.f64"]}
    if form == "lowrank":
        outs.update({k: Out(os.path.join(d, k)) for k in ["L.f32", "R.f32"]})
    else:
        outs.update({k: Out(os.path.join(d, k)) for k in ["tok_idx.u16", "tok_sign.i8", "alpha.f32"]})
    tr, stats, t0 = {}, [], time.time()
    for l in range(L):
        perm, V = neuron_draw(kind, N, l, dev)
        lt = dict(perm=perm, V=V)
        if form == "lowrank":
            A, B = originals_lowrank(l, D, N, dev)
            W = A @ B
            Lf = Q.T @ A
            Rf = NQ.online(B[:, perm].contiguous(), V, True) if V else B[:, perm].contiguous()
        else:
            idx, sign, alpha = originals_sparse(l, D, N, dev)
            S = torch.zeros(D, N, device=dev, dtype=torch.float64)
            S.scatter_(0, idx.T.contiguous(), sign.T.double().contiguous())
            W = alpha * (Rb @ S); del S
        exact = PL.transform_tensor(W, "down", Q, lt) if V else (Q.T @ W)[:, perm].contiguous()
        # the compact form reproduces the exact declared values
        if form == "lowrank":
            err = ((Lf @ Rf) - exact).abs().max().item() / exact.abs().max().item()
        else:
            ti, ts = idx[perm], sign[perm]                         # declared column order
            r = slice(0, check_rows) if l % 2 == 0 else slice(D - check_rows, D)
            Z = alpha * (Bf[r][:, ti] * ts.double()[None]).sum(-1)          # [rows, N]
            Zt = NQ.online(Z, V, True) if V else Z
            err = (Zt - exact[r]).abs().max().item() / exact[r].abs().max().item()
        assert err < 1e-10, f"{name} layer {l}: compact form off by {err:.2e}"
        x, rc, s = PL.quantise(exact)
        code, info = PL.apply_mask(x, rc, mask, PL.mask_generator(MSEED, name, TSEED, l, "down", x.device))
        moved = (info["applied"] != 0).float().mean().item()
        wdeq = (code.view(torch.float8_e4m3fn).double().view(D // 128, 128, N // 128, 128)
                * s.double()[:, None, :, None]).view(D, N)
        ac, asc = acts(l, N, dev)
        adeq = (ac.double().view(MTOK, N // 128, 128) * asc.double()[..., None]).view(MTOK, N)
        ref = adeq @ wdeq.T                                        # [M, D] float64
        qerr = ((wdeq - exact).norm() / exact.norm()).item()
        outs["codes.u8"].write(code.view(torch.uint8)); outs["scales.f32"].write(s.float())
        outs["act_codes.u8"].write(ac.view(torch.uint8)); outs["act_scales.f32"].write(asc.float())
        outs["ref.f64"].write(ref)
        if form == "lowrank":
            outs["L.f32"].write(Lf.float()); outs["R.f32"].write(Rf.float())
        else:
            outs["tok_idx.u16"].write(ti.to(torch.int32).to(torch.int16)); outs["tok_sign.i8"].write(ts)
            outs["alpha.f32"].write(torch.tensor([alpha], dtype=torch.float32))
        tr[l] = dict(perm=perm.cpu(), V=stages_cpu(V))
        stats.append(dict(layer=l, compact_err=err, moved=moved, quant_rel_l2=qerr))
        log(f"{name} layer {l}: compact err {err:.1e}, mask moved {moved:.3f}, quant rel l2 {qerr:.4f} "
            f"[{time.time() - t0:.0f} s]")
        del W, exact, x, rc, code, info, wdeq, ref
    torch.save(tr, os.path.join(d, "transform.pt"))
    files = {k: o.close() for k, o in outs.items()}
    shapes = {"codes.u8": [L, D, N], "scales.f32": [L, D // 128, N // 128], "act_codes.u8": [L, MTOK, N],
              "act_scales.f32": [L, MTOK, N // 128], "ref.f64": [L, MTOK, D], "L.f32": [L, D, RANK],
              "R.f32": [L, RANK, N], "tok_idx.u16": [L, N, TERMS], "tok_sign.i8": [L, N, TERMS], "alpha.f32": [L]}
    man = dict(set=name, form=form, kind=kind, L=L, D=D, N=N, rank=RANK, terms=TERMS, M_max=MTOK, std=STD,
               seeds=dict(originals=OSEED, Q=TSEED, neuron=NSEED, mask=MSEED, acts=ASEED, basis=OSEED + 999),
               files={k: dict(v, shape=shapes[k]) for k, v in files.items()},
               transform=NQ.describe(kind, N) if kind != "resid" else "neuron permutation only",
               basis_folded=(os.path.join(root, "basis", "basis_folded.f32") if form == "sparse" else None),
               mask=dict(path=mask["path"], b2s=mask["file_b2s"]), job=JOB, git=git_rev(),
               stats=dict(compact_err_max=max(r["compact_err"] for r in stats),
                          moved_mean=sum(r["moved"] for r in stats) / L,
                          quant_rel_l2_mean=sum(r["quant_rel_l2"] for r in stats) / L), layers=stats)
    json.dump(man, open(os.path.join(d, "manifest.json"), "w"), indent=1)
    log(f"{name}: done, {sum(v['bytes'] for v in files.values()) / 2**30:.2f} GiB [{time.time() - t0:.0f} s]")
    return man

def git_rev():
    try: return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception: return None

def run(names, L, D, N, dev, root):
    os.makedirs(os.path.join(root, "basis"), exist_ok=True)
    mask = PL.load_mask(PL.MASK)
    Q = PL.draw_q(D, TSEED, dev)
    Rb = Bf = None
    if any(SETS[n][0] == "sparse" for n in names):
        Rb = basis(D, dev); Bf = Q.T @ Rb
        o = Out(os.path.join(root, "basis", "basis_folded.f32")); o.write(Bf.float()); info = o.close()
        json.dump(dict(info, shape=[D, D], meaning="Q^T Rb: folded basis, atoms are columns; shared by the sparse sets",
                       seeds=dict(Q=TSEED, basis=OSEED + 999), job=JOB),
                  open(os.path.join(root, "basis", "manifest.json"), "w"), indent=1)
        log(f"basis_folded written ({info['bytes'] / 2**20:.0f} MiB)")
    return {n: build_set(n, L, D, N, dev, root, mask, Q, Rb, Bf) for n in names}

def test():
    # CPU, small shapes (n = 768 has both factorisations: Hadamard [12, 4, 16], Kronecker 24 x 32), every set
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as root:
        mans = run(list(SETS), 2, 256, 768, "cpu", root)
        for n, m in mans.items():
            d = os.path.join(root, n)
            for k, f in m["files"].items():
                assert os.path.getsize(os.path.join(d, f["file"])) == f["bytes"], (n, k)
                want = math.prod(f["shape"]) * {"u8": 1, "i8": 1, "16": 2, "32": 4, "64": 8}[k.split(".")[1][-2:]]
                assert f["bytes"] == want, (n, k, f["bytes"], want)
            assert 0.2 < m["stats"]["moved_mean"] < 0.4, m["stats"]
            # the saved codes and scales reproduce the saved reference
            c = torch.frombuffer(bytearray(open(os.path.join(d, "codes.u8"), "rb").read()), dtype=torch.uint8).view(2, 256, 768)
            s = torch.frombuffer(bytearray(open(os.path.join(d, "scales.f32"), "rb").read()), dtype=torch.float32).view(2, 2, 6)
            ac = torch.frombuffer(bytearray(open(os.path.join(d, "act_codes.u8"), "rb").read()), dtype=torch.uint8).view(2, MTOK, 768)
            asc = torch.frombuffer(bytearray(open(os.path.join(d, "act_scales.f32"), "rb").read()), dtype=torch.float32).view(2, MTOK, 6)
            ref = torch.frombuffer(bytearray(open(os.path.join(d, "ref.f64"), "rb").read()), dtype=torch.float64).view(2, MTOK, 256)
            w = (c.view(torch.float8_e4m3fn).double().view(2, 2, 128, 6, 128) * s.double()[:, :, None, :, None]).view(2, 256, 768)
            a = (ac.view(torch.float8_e4m3fn).double().view(2, MTOK, 6, 128) * asc.double()[..., None]).view(2, MTOK, 768)
            assert torch.allclose(a @ w.transpose(1, 2), ref, rtol=0, atol=1e-12 * ref.abs().max().item()), n
            if m["form"] == "sparse":
                ti = torch.frombuffer(bytearray(open(os.path.join(d, "tok_idx.u16"), "rb").read()), dtype=torch.int16).view(2, 768, 8)
                assert int(ti.min()) >= 0 and int(ti.max()) < 256
            print(f"test {n}: ok, moved {m['stats']['moved_mean']:.3f}, compact err {m['stats']['compact_err_max']:.1e}")
    print("prep tests passed")

if __name__ == "__main__":
    a = sys.argv[1:]
    torch.backends.cuda.matmul.allow_tf32 = False
    if not a or a[0] == "test": test()
    elif a[0] == "run":
        names = a[1:] or list(SETS)
        assert all(n in SETS for n in names), names
        ROOT = paths.scratch("infer_rt")
        log(f"job {JOB}: sets {names} -> {ROOT}")
        run(names, FULL["L"], FULL["D"], FULL["N"], "cuda", ROOT)
        log("all sets done")
    else: raise SystemExit(f"unknown command {a[0]}")
