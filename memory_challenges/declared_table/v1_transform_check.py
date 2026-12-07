"""The v1 transform application: CPU check of the independent neuron-side U for gate and up (pipeline_v1.py).

Per type, at the pipeline's small CPU shapes, in float64:
  1. function equivalence of the v1 online MLP against the original MLP (rotated by Q), threshold 1e-10 relative;
     negative control: applying U_gate to up as well must fail (U_up really differs);
  2. the relation an attacker can use to rebuild up from gate ("X3" in the records): up' = 2 M gate' with
     M = U_up U_gate^T, exact in float64; nonzeros per row of M (what each declared up weight depends on);
  3. what is left of that attack's correction stream: the empirical entropy of the ordinal difference between the
     declared up codes and the RTN codes predicted from the declared gate codes, through M (v1) or directly (v0, shared
     U). An estimate for that predictor (an entropy, not a codec), not a bound on any predictor.
Imports only the pipeline's step functions (plain torch, no kernel is compiled or run). Demo seeds only.
Run from the repository root:  PYTHONPATH=. OMP_NUM_THREADS=2 python memory_challenges/declared_table/v1_transform_check.py
"""
import os, sys, json, math
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
import pipeline as PL
from common import neuron_quality as NQ
from common import transforms as C

TSEED, MASK_SEED = 777001, 424242            # demo seeds (not the table's)
UP_OFFSETS = dict(block=(7,), kron=(7, 8), hadamard=(9,))   # layer seed s + k; v0 uses s + 0 .. s + 6

def draw_layer_v1(kind, n, l, tseed, device="cpu"):
    """v0's draw (P, U_gate = v0's U, V unchanged) plus an independent U_up of the same type (seeds s + 7..9)."""
    lt = PL.draw_layer(kind, n, l, tseed, device)
    s, fs = lt["seed"], PL.factors(kind, n)
    with PL._factors_on_cpu():
        if kind == "resid":
            Uu = []
        elif kind.startswith("block"):
            Uu = [NQ.block_stage(C.haar(fs[0], s + 7).to(device))]
        elif kind == "kron":
            Uu = NQ.kron_stages([C.haar(fs[0], s + 7).to(device), C.haar(fs[1], s + 8).to(device)])
        else:                                     # hadamard: same public H, independent signs D_up
            H = [st[1] for st in lt["U"] if st[0] == "kfac"]
            d = (torch.randint(0, 2, (n,), generator=torch.Generator().manual_seed(s + 9)) * 2 - 1).double().to(device)
            Uu = NQ.kron_stages(H) + [NQ.sign_stage(d)]
    lt.update(U_gate=lt["U"], U_up=Uu, Ut_gate=lt["Ut"], Ut_up=NQ.transpose(Uu))
    return lt

def transform_v1(W, name, Q, lt):
    if name in ("gate", "up"):                    # U_name P^T W Q
        A = (W.double() @ Q)[lt["perm"]].T.contiguous()
        return NQ.online(A, lt["Ut_" + name], True).T.contiguous()
    return PL.transform_tensor(W, name, Q, lt)     # Q^T W P V, as v0

def mat(stages, n):                               # the n x n matrix T with online(x, stages) = x @ T
    return NQ.online(torch.eye(n, dtype=torch.float64), stages, True)

def func_check(Ws, Wt, Q, lt, U_for_up, nx=64):
    n, d = Ws["gate"].shape
    X = torch.randn(nx, d, generator=torch.Generator().manual_seed(4242), dtype=torch.float64)
    ref = (F.silu(X @ Ws["gate"].double().T) * (X @ Ws["up"].double().T)) @ Ws["down"].double().T
    Xr = X @ Q
    g = NQ.online(Xr @ Wt["gate"].T, lt["U_gate"], True); u = NQ.online(Xr @ Wt["up"].T, U_for_up, True)
    out = NQ.online(F.silu(g) * u, lt["V"], True) @ Wt["down"].T
    return ((out - ref @ Q).abs().max() / (ref @ Q).abs().max()).item()

def entropy(v):
    _, c = torch.unique(v, return_counts=True); p = c.double() / c.sum()
    return -(p * p.log2()).sum().item()

def declare(Wt, kind, l, name, M):
    x, rc, s = PL.quantise(Wt)
    code, _ = PL.apply_mask(x, rc, M, PL.mask_generator(MASK_SEED, kind, TSEED, l, name))
    return code, s

def deq(code, s):
    v = code.view(torch.float8_e4m3fn).double(); n, k = v.shape
    return (v.view(n // 128, 128, k // 128, 128) * s.double()[:, None, :, None]).view(n, k)

def main():
    M = PL.load_mask(); out = {}
    for kind in PL.TYPES:
        n, d = PL.SMALL[kind]; L = 1 if kind == "hadamard" else 4
        Q = PL.draw_q(d, TSEED); r = dict(n=n, d=d, layers=L, func=[], func_shared_U_neg=[], rel_exact=[])
        d_v1, d_v0, up_codes = [], [], []
        for l in range(L):
            G = (torch.randn(n, d, generator=torch.Generator().manual_seed(9000 + l)) * 0.02).to(torch.bfloat16)
            Ws = dict(gate=G, up=(2 * G.float()).to(torch.bfloat16), down=(4 * G.float().T).to(torch.bfloat16))  # X3's family
            Wr = dict(gate=torch.randn(n, d, generator=torch.Generator().manual_seed(1 + l), dtype=torch.float64) * .02,
                      up=torch.randn(n, d, generator=torch.Generator().manual_seed(2 + l), dtype=torch.float64) * .02,
                      down=torch.randn(d, n, generator=torch.Generator().manual_seed(3 + l), dtype=torch.float64) * .02)
            lt = draw_layer_v1(kind, n, l, TSEED)
            Wt = {k: transform_v1(Wr[k], k, Q, lt) for k in Wr}           # unrelated originals: function check
            r["func"].append(func_check(Wr, Wt, Q, lt, lt["U_up"]))
            r["func_shared_U_neg"].append(func_check(Wr, Wt, Q, lt, lt["U_gate"]))
            if l == 0:
                Tg, Tu = mat(lt["U_gate"], n), mat(lt["U_up"], n)
                r["orth_U_up"] = (Tu @ Tu.T - torch.eye(n, dtype=torch.float64)).abs().max().item()
                Mrel = Tu @ Tg.T                                            # up' = 2 Mrel gate'  (Mrel = U_up U_gate^T)
                nnz = (Mrel.abs() > 1e-12).sum(1).double()
                r["M_nnz_per_row"] = dict(min=nnz.min().item(), mean=nnz.mean().item(), max=nnz.max().item())
            gt, ut = transform_v1(Ws["gate"], "gate", Q, lt), transform_v1(Ws["up"], "up", Q, lt)
            Tg, Tu = mat(lt["U_gate"], n), mat(lt["U_up"], n)
            r["rel_exact"].append(((ut - 2 * Tu @ Tg.T @ gt).abs().max() / ut.abs().max()).item())
            cg, sg = declare(gt, kind, l, "gate", M); cu, su = declare(ut, kind, l, "up", M)
            pred = (2 * Tu @ Tg.T @ deq(cg, sg))                            # X3's predictor through the relation
            xp = (pred.view(n // 128, 128, d // 128, 128) / su.double()[:, None, :, None]).view(n, d).float()
            d_v1.append((PL.ordinal(cu.view(torch.float8_e4m3fn)) - PL.ordinal(PL.rtn(xp))).flatten())
            up_codes.append(cu.flatten())
            # v0 (shared U): the card's own case, RTN codes coincide; difference of the declared ordinals
            ut0 = PL.transform_tensor(Ws["up"], "up", Q, lt); cu0, _ = declare(ut0, kind, l, "up", M)
            d_v0.append((PL.ordinal(cu0.view(torch.float8_e4m3fn)) - PL.ordinal(cg.view(torch.float8_e4m3fn))).flatten())
        a1, a0 = torch.cat(d_v1), torch.cat(d_v0)
        r.update(H_diff_v1=entropy(a1), H_diff_v0=entropy(a0), H_up_codes=entropy(torch.cat(up_codes)),
                 differ_v1=(a1 != 0).double().mean().item(), differ_v0=(a0 != 0).double().mean().item(),
                 absge2_v1=(a1.abs() >= 2).double().mean().item(), absge2_v0=(a0.abs() >= 2).double().mean().item(),
                 weights=a1.numel())
        r["func_max"] = max(r.pop("func")); r["func_shared_U_neg_min"] = min(r.pop("func_shared_U_neg"))
        r["rel_exact_max"] = max(r.pop("rel_exact"))
        r["pass"] = r["func_max"] < 1e-10 and (kind == "resid" or r["func_shared_U_neg_min"] > 1e-3) \
            and r["rel_exact_max"] < 1e-10 and r["orth_U_up"] < 1e-10
        out[kind] = r; print(kind, json.dumps(r), flush=True)
    json.dump(out, open(os.path.join(HERE, "v1_transform_check.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
