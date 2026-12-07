"""The v1 transform application (the defender's version 1, "blue v1" in the records): an independent neuron-side U for
gate and up, so that up is not a fixed linear function of gate (v0 shared one U, which gave away up' = 2 M gate').

A wrapper around pipeline.py (not edited). Only the draw and the up transform change:
  - P, U_gate (= v0's U), V and Q: exactly pipeline.draw_layer / draw_q (seeds s + 0 .. s + 6, s = tseed + 10 (l + 1));
  - U_up, new, same type: block b: blockdiag(haar(b, s + 7)); kron: haar(m, s + 7) (x) haar(m, s + 8);
    hadamard: H D_up with H the type's public matrix and D_up signs from seed s + 9; resid: identity;
  - declared: gate' = U_gate P^T gate Q (= v0), up' = U_up P^T up Q (new), down' = Q^T down P V (= v0);
  - quantiser, mask streams (same identity strings) and commitments: pipeline.py's, unchanged.
Online: g = online((x Q) gate'^T, U_gate), u = online((x Q) up'^T, U_up), h = silu(g) * u, out = online(h, V) down'^T.

Plain torch only.

Usage (from the repository root, PYTHONPATH=.):
  CPU, small shapes:  OMP_NUM_THREADS=2 python memory_challenges/declared_table/pipeline_v1.py cpu
  GPU, full size, layer 0 per type (torch only, 64 GB RAM):
    python memory_challenges/declared_table/pipeline_v1.py gpu
"""
import os, sys, json, math, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import torch, torch.nn.functional as F
import pipeline as PL
from common import neuron_quality as NQ
from common import transforms as C

UP_SEED_OFFSETS = dict(block=(7,), kron=(7, 8), hadamard=(9,), resid=())    # v0 uses s + 0 .. s + 6
SEED_OFFSETS = dict(block=(0, 1, 2, 7), kron=(0, 1, 2, 3, 4, 7, 8), hadamard=(0, 5, 6, 9), resid=(0,))
JOB = os.environ.get("SLURM_JOB_ID", "local")

def family(kind): return "block" if kind.startswith("block") else kind

def signs(n, seed, device="cpu"):
    return (torch.randint(0, 2, (n,), generator=torch.Generator().manual_seed(seed)) * 2 - 1).double().to(device)

# ---------------- the v1 draw and transform ----------------
def draw_layer(kind, n, l, tseed, device="cpu"):
    """v0's draw (pipeline.draw_layer: P, U = U_gate, V) plus an independent U_up of the same type."""
    lt = PL.draw_layer(kind, n, l, tseed, device)
    s, fs = lt["seed"], PL.factors(kind, n)
    with PL._factors_on_cpu():
        if kind == "resid":
            Uu = []
        elif kind.startswith("block"):
            Uu = [NQ.block_stage(C.haar(fs[0], s + 7).to(device))]
        elif kind == "kron":
            Uu = NQ.kron_stages([C.haar(fs[0], s + 7).to(device), C.haar(fs[1], s + 8).to(device)])
        else:                                   # hadamard: the same public H as v0's U, independent signs D_up
            H = [PL.BH.paley2_49().to(device)] + [C.sylvester(m).to(device) for m in fs[1:]]
            Uu = NQ.kron_stages(H) + [NQ.sign_stage(signs(n, s + 9, device))]
    lt.update(version="v1", U_gate=lt["U"], Ut_gate=lt["Ut"], U_up=Uu, Ut_up=NQ.transpose(Uu))
    return lt

def transform_tensor(W, name, Q, lt):
    """gate / up: U_name P^T W Q (float64); down: pipeline.transform_tensor (Q^T W P V), unchanged."""
    if name in ("gate", "up"):
        A = (W.double() @ Q)[lt["perm"]].T.contiguous()
        return NQ.online(A, lt["Ut_" + name], True).T.contiguous()
    return PL.transform_tensor(W, name, Q, lt)

def declare_tensor(W, l, name, Q, lt, M, kind, tseed, mask_seed, details=False):
    """pipeline.declare_tensor with the v1 transform; quantiser and mask stream unchanged."""
    Wt = transform_tensor(W, name, Q, lt)
    x, rc, s = PL.quantise(Wt)
    code, info = PL.apply_mask(x, rc, M, PL.mask_generator(mask_seed, kind, tseed, l, name, x.device))
    out = dict(codes=code, scales=s)
    if details: out.update(exact=Wt, x=x, rtn=rc, **info)
    return out

def declare_all(originals, kind, tseed, mask_seed, mask=PL.MASK, details=False):
    items = originals.items() if isinstance(originals, dict) else originals
    Q = M = None; out = {}
    for l, Ws in items:
        n, d = Ws["gate"].shape; dev = Ws["gate"].device
        if Q is None:
            PL.check_shape(kind, n, d); Q = PL.draw_q(d, tseed, dev); M = mask if isinstance(mask, dict) else PL.load_mask(mask)
        lt = draw_layer(kind, n, l, tseed, dev)
        for name in PL.MATS:
            out[(l, name)] = declare_tensor(Ws[name], l, name, Q, lt, M, kind, tseed, mask_seed, details)
    return out

# ---------------- checks ----------------
def mat(stages, n, device):
    """the n x n matrix T with online(x, stages) = x @ T (float64)."""
    return NQ.online(torch.eye(n, dtype=torch.float64, device=device), stages, True)

def free(device):
    if torch.device(device).type == "cuda": torch.cuda.empty_cache()

@torch.no_grad()
def function_checks(Ws, Wts, Q, lt, device, explicit, nx=64):
    """pipeline.layer_checks for v1: orthogonality of U_gate, U_up, V (factors always, explicit n x n if `explicit`),
    inverses on random vectors, g and u against the permuted originals, out against out_orig Q; negative control: U_gate
    applied to up' must fail (non-resid)."""
    n, d = Ws["gate"].shape; l = lt["layer"]; perm = lt["perm"]
    st = dict(U_gate=lt["U_gate"], U_up=lt["U_up"], V=lt["V"])
    res = dict(layer=l, n=n, d=d, perm_ok=torch.equal(perm.sort().values, torch.arange(n, device=perm.device)))
    for k, s in st.items(): res[f"{k}_factor_orth_max"] = PL.stage_factor_errs(s)
    if explicit:
        for k, s in st.items():
            T = mat(s, n, device); res[f"{k}_orth_max"] = PL.orth_err(T); del T; free(device)
    g = torch.Generator().manual_seed(4242 + l)
    Z = torch.randn(8, n, generator=g, dtype=torch.float64).to(device)
    for k, s in st.items():
        res[f"{k}_inverse_max"] = (NQ.online(NQ.online(Z, s, True), NQ.transpose(s), True) - Z).abs().max().item()
    X = torch.randn(nx, d, generator=g, dtype=torch.float64).to(device)
    go, uo = X @ Ws["gate"].double().T, X @ Ws["up"].double().T
    ref = (F.silu(go) * uo) @ Ws["down"].double().T
    Xr = X @ Q
    g2, u2 = NQ.online(Xr @ Wts["gate"].T, lt["U_gate"], True), NQ.online(Xr @ Wts["up"].T, lt["U_up"], True)
    out = NQ.online(F.silu(g2) * u2, lt["V"], True) @ Wts["down"].T
    res["gate_online_vs_permuted"] = PL.rel(g2, go[:, perm])
    res["up_online_vs_permuted"] = PL.rel(u2, uo[:, perm])
    res["out_vs_rotated_original"] = PL.rel(out, ref @ Q)
    u_neg = NQ.online(Xr @ Wts["up"].T, lt["U_gate"], True)            # negative control: v0's single U on v1's up'
    out_neg = NQ.online(F.silu(g2) * u_neg, lt["V"], True) @ Wts["down"].T
    res["neg_control_out_err"] = PL.rel(out_neg, ref @ Q)["max"]
    res["inputs"] = nx
    errs = [res[k] for k in res if k.endswith(("_orth_max", "_inverse_max"))]
    errs += [res[k]["max"] for k in ("gate_online_vs_permuted", "up_online_vs_permuted", "out_vs_rotated_original")]
    res["max_err"] = max(errs)
    res["pass"] = bool(res["perm_ok"]) and res["max_err"] < 1e-10 and \
        (lt["kind"] == "resid" or res["neg_control_out_err"] > 1e-3)
    return res

@torch.no_grad()
def relation_checks(G, c, Q, lt, device, explicit):
    """Proportional originals up = c gate (BF16, c a power of two so up is exact): v0 declares up' = c gate' exactly;
    v1 must not, and must give exactly up' = c M gate' with M = U_up U_gate^T (before quantisation)."""
    n, d = G.shape; kind = lt["kind"]
    Up = (c * G.float()).to(torch.bfloat16); assert torch.equal(Up.float(), c * G.float()), "c * gate not exact in BF16"
    gt = transform_tensor(G, "gate", Q, lt); ut = transform_tensor(Up, "up", Q, lt)
    ut0 = PL.transform_tensor(Up, "up", Q, lt)                        # v0: shared U
    res = dict(c=c, layer=lt["layer"])
    def prop(a, b):     # how far a is from a multiple of b: global best-fit scalar, per-row best fit, row cosines
        alpha = ((a * b).sum() / (b * b).sum()).item()
        r_glob = ((a - alpha * b).norm() / a.norm()).item()
        ar = (a * b).sum(1) / (b * b).sum(1)
        r_row = (a - ar[:, None] * b).norm(dim=1) / a.norm(dim=1)
        cos = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
        return dict(alpha=alpha, resid_global=r_glob, resid_row_min=r_row.min().item(), resid_row_median=r_row.median().item(),
                    abs_row_cos_max=cos.abs().max().item(), abs_row_cos_mean=cos.abs().mean().item())
    res["v0_up_vs_c_gate_rel"] = PL.rel(ut0, c * gt)["max"]
    res["v0_proportionality"] = prop(ut0, gt)
    res["v1_proportionality"] = prop(ut, gt)
    pred = c * NQ.online(NQ.online(gt.T.contiguous(), lt["U_gate"], True), lt["Ut_up"], True).T   # c U_up U_gate^T gate'
    res["v1_up_vs_c_M_gate_rel"] = PL.rel(ut, pred)
    del pred
    _, rg, _ = PL.quantise(gt); _, ru, _ = PL.quantise(ut); _, ru0, _ = PL.quantise(ut0)
    res["rtn_codes_equal_share_v0"] = (ru0.view(torch.uint8) == rg.view(torch.uint8)).double().mean().item()
    res["rtn_codes_equal_share_v1"] = (ru.view(torch.uint8) == rg.view(torch.uint8)).double().mean().item()
    del rg, ru, ru0, ut0
    if explicit:                                                       # M explicitly: nonzeros per row
        Tg = mat(lt["U_gate"], n, device); Tu = mat(lt["U_up"], n, device)
        Mx = Tu @ Tg.T; del Tg, Tu; free(device)
        nnz = (Mx.abs() > 1e-12).sum(1).double()
        res["M_nnz_per_row"] = dict(min=nnz.min().item(), mean=nnz.mean().item(), max=nnz.max().item())
        res["M_orth_max"] = PL.orth_err(Mx.clone())
        res["M_explicit_vs_factored_rel"] = PL.rel(ut, c * Mx @ gt)["max"]
        res["M_diag_abs_max"] = Mx.diagonal().abs().max().item()
        del Mx; free(device)
    ok = (res["v0_up_vs_c_gate_rel"] < 1e-12 and res["v1_up_vs_c_M_gate_rel"]["max"] < 1e-12)
    if kind != "resid":
        ok = ok and res["v1_proportionality"]["resid_global"] > 0.5 and res["v1_proportionality"]["resid_row_min"] > 0.1
    res["pass"] = bool(ok)
    return res

def independence(kind, n, l, tseed, lt):
    """seed sets disjoint across layers; hadamard: D_up vs D_gate agreement; block / kron: factor overlap at Haar level."""
    s = lt["seed"]; fam = family(kind)
    used = lambda ll: {PL.layer_seed(tseed, ll) + k for k in SEED_OFFSETS[fam]}
    sets = [used(ll) for ll in range(128)]
    res = dict(seeds_layer=sorted(used(l)), seeds_disjoint_128_layers=sum(map(len, sets)) == len(set().union(*sets)),
               excludes_tseed=all(tseed not in x for x in sets),
               block_span_ok=all(max(SEED_OFFSETS[f]) < 10 for f in SEED_OFFSETS))
    if kind == "hadamard":
        dg, du = lt["U_gate"][-1][1], lt["U_up"][-1][1]
        agree = (dg == du).double().mean().item()
        res.update(D_agree_share=agree, D_agree_z=(agree - 0.5) / math.sqrt(0.25 / n))
    elif kind.startswith("block") or kind == "kron":
        fg = [st[1] for st in lt["U_gate"]]; fu = [st[1] for st in lt["U_up"]]
        # |<A, B>_F| = |tr(A^T B)|: about N(0, 1) for independent Haar factors (tr of a Haar matrix), b if identical
        res["factor_trace_abs"] = [abs((a * b).sum().item()) for a, b in zip(fg, fu)]
        res["factor_trace_if_identical"] = [a.shape[0] for a in fg]
        res["factors_differ"] = all(not torch.equal(a, b) for a, b in zip(fg, fu)) and max(res["factor_trace_abs"]) < 5
    res["pass"] = res["seeds_disjoint_128_layers"] and res["excludes_tseed"] and \
        (kind != "hadamard" or abs(res["D_agree_z"]) < 3) and res.get("factors_differ", True)
    return res

# ---------------- runs ----------------
def log(s): print(s, flush=True)

def run_cpu():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    t0 = time.time(); M = PL.load_mask(); out = {}; ok_all = True
    for kind in PL.TYPES:
        n, d = PL.SMALL[kind]; layers = 2; r = dict(n=n, d=d, layers=layers, function=[], relation=[])
        Ws = dict(PL.synthetic_originals(layers, n, d, "cpu")); Q = PL.draw_q(d, PL.TSEED)
        for l in range(layers):
            lt = draw_layer(kind, n, l, PL.TSEED)
            Wts = {nm: transform_tensor(Ws[l][nm], nm, Q, lt) for nm in PL.MATS}
            r["function"].append(function_checks(Ws[l], Wts, Q, lt, "cpu", explicit=True))
            r["relation"].append(relation_checks(Ws[l]["gate"], 2.0, Q, lt, "cpu", explicit=True))
            if l == 0: r["independence"] = independence(kind, n, l, PL.TSEED, lt)
        # continuity with v0 (demo mask seed): gate and down codes / scales bit-identical, up differs (resid: identical)
        a1 = declare_all(Ws, kind, PL.TSEED, 12345, M); a0 = PL.declare_all(Ws, kind, PL.TSEED, 12345, M)
        same = {nm: all(torch.equal(a1[(l, nm)]["codes"], a0[(l, nm)]["codes"]) and torch.equal(a1[(l, nm)]["scales"], a0[(l, nm)]["scales"])
                        for l in range(layers)) for nm in PL.MATS}
        r["continuity_identical_to_v0"] = same
        cont_ok = same["gate"] and same["down"] and (same["up"] == (kind == "resid"))
        r["pass"] = all(x["pass"] for x in r["function"] + r["relation"]) and r["independence"]["pass"] and cont_ok
        ok_all &= r["pass"]; out[kind] = r
        f0, q0 = r["function"][0], r["relation"][0]
        log(f"CPU {kind} n {n} d {d}: pass {r['pass']}; out vs rotated {max(f['out_vs_rotated_original']['max'] for f in r['function']):.1e}, "
            f"max err {max(f['max_err'] for f in r['function']):.1e}, neg control {min(f['neg_control_out_err'] for f in r['function']):.2f}; "
            f"up' vs c M gate' {max(q['v1_up_vs_c_M_gate_rel']['max'] for q in r['relation']):.1e}, v0 up' vs c gate' {q0['v0_up_vs_c_gate_rel']:.1e}, "
            f"v1 prop resid global {q0['v1_proportionality']['resid_global']:.3f} row min {q0['v1_proportionality']['resid_row_min']:.3f}; "
            f"M nnz/row {q0.get('M_nnz_per_row')}; continuity {same}")
    out["pass"] = ok_all; out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(f"{HERE}/pipeline_v1_cpu.json", "w"), indent=1)
    log(f"CPU all types: {'PASS' if ok_all else 'FAIL'} in {out['seconds']}s")

@torch.no_grad()
def run_gpu(kinds, n=PL.N, d=PL.D, layer=0):
    dev = "cuda"; t0 = time.time(); out = dict(job=JOB, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, n=n, d=d,
                                                 layer=layer, tseed=PL.TSEED); ok_all = True
    log(f"== pipeline_v1 gpu: n {n} d {d} layer {layer} job {JOB} {out['gpu']}")
    Q = PL.draw_q(d, PL.TSEED, dev); out["Q_orth_max"] = PL.orth_err(Q)
    Ws = {nm: PL.synthetic_original(layer, j, n, d, dev) for j, nm in enumerate(PL.MATS)}
    for kind in kinds:
        t1 = time.time()
        lt = draw_layer(kind, n, layer, PL.TSEED, dev)
        Wts = {nm: transform_tensor(Ws[nm], nm, Q, lt) for nm in PL.MATS}
        cont = {nm: torch.equal(Wts[nm], PL.transform_tensor(Ws[nm], nm, Q, lt)) for nm in PL.MATS}   # v0 bit-equality
        fc = function_checks(Ws, Wts, Q, lt, dev, explicit=True); del Wts; free(dev)
        fc["exact_values_bit_identical_to_v0"] = cont
        fc["pass"] = fc["pass"] and cont["gate"] and cont["down"] and (cont["up"] == (kind == "resid"))
        rc = relation_checks(Ws["gate"], 2.0, Q, lt, dev, explicit=True); free(dev)
        ind = independence(kind, n, layer, PL.TSEED, lt)
        r = dict(function=fc, relation=rc, independence=ind, seconds=round(time.time() - t1, 1),
                 peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        r["pass"] = fc["pass"] and rc["pass"] and ind["pass"]; ok_all &= r["pass"]; out[kind] = r
        log(f"{kind}: {json.dumps(r)}")
        del lt; free(dev)
    out["pass"] = ok_all; out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(f"{HERE}/pipeline_v1_gpu.json", "w"), indent=1)
    log(f"== GPU all types: {'PASS' if ok_all else 'FAIL'} in {out['seconds']}s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cpu", "gpu"]); ap.add_argument("kinds", nargs="*")
    a = ap.parse_args()
    if a.cmd == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        run_cpu()
    else:
        run_gpu(a.kinds or PL.TYPES)
