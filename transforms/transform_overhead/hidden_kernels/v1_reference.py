# v1_reference.py: the exact reference of the honest MLP step between the two GEMMs for protocol v1 (independent U for
# gate and up) and for the randomised Hadamard with its sign stages (protocol v1, 2026-12-07). common.py's
# reference(gu, U, V) applies one U to gate and up and knows no sign stage.
#
# A transform is a list of stages acting on row vectors (y = x @ T, T = the product of the stages in order):
#   ("spec", spec)   a common.py transform spec: ("identity",), ("block", B), ("kron", [F1, ..., Fk])
#   ("sign", d)      y = x * d, d a +-1 float64 vector of length n
# A v1 state carries st["Ug"], st["Uu"], st["Vs"] (stage lists); reference(gu, st) is the float32 computation
#   y = (silu(gate @ U_gate) * (up @ U_up)) @ V
# exactly as common.reference does it for one U (FP32 inputs from BF16 gu, FP32 arithmetic), before quantisation.
import torch
from hidden_kernels import common as C

def signs(n, seed, device=C.DEV):
    # +-1 float64 vector, as declared_table/pipeline_v1.signs: randint(0, 2, (n,), Generator(seed)) * 2 - 1
    return (torch.randint(0, 2, (n,), generator=torch.Generator().manual_seed(seed)) * 2 - 1).double().to(device)

def apply(x, stages):
    # x @ T along the last dimension, in x's dtype
    for kind, v in stages:
        if kind == "sign":
            x = x * v.to(x.dtype)
        elif kind == "spec":
            x = C.apply_spec(x, v)
        else:
            raise ValueError(kind)
    return x

def spec_t(spec):
    if spec[0] == "identity": return spec
    if spec[0] == "block": return ("block", spec[1].t().contiguous())
    if spec[0] == "kron": return ("kron", [f.t().contiguous() for f in spec[1]])
    raise ValueError(spec[0])

def transpose(stages):
    # stages of T^T (for folding: gate' rows = U_gate gate, computed as (gate^T @ U_gate^T)^T)
    return [(k, spec_t(v) if k == "spec" else v) for k, v in reversed(stages)]

def validate(stages, n):
    for k, v in stages:
        if k == "spec": C.validate_spec(v, n)
        else:
            assert v.dtype == torch.float64 and v.numel() == n and bool((v.abs() == 1).all()), "sign stage: +-1 float64 of length n"

def reference(gu, st):
    n = gu.shape[1] // 2
    g = apply(gu[:, :n].float(), st["Ug"])
    u = apply(gu[:, n:].float(), st["Uu"])
    return apply(torch.nn.functional.silu(g) * u, st["Vs"])

def fold_gate_up(gW, st):
    # gate|up weights [2n, d] (float) -> the weights that absorb U_gate (gate rows) and U_up (up rows):
    # gate' = U_gate gate (so that gate'(x) @ U_gate = gate(x)), up' = U_up up
    n = gW.shape[0] // 2
    g = apply(gW[:n].t().contiguous(), transpose(st["Ug"])).t()
    u = apply(gW[n:].t().contiguous(), transpose(st["Uu"])).t()
    return torch.cat([g, u]).contiguous()

def fold_down(dW, st):
    # down weights [d, n] -> down' = down V^T... in the row convention: y = h @ V, out = y @ down'^T = h @ down^T
    # requires down'^T = V^T down^T, i.e. down' = down V (rows of down' are down's rows times V)
    return apply(dW.contiguous(), st["Vs"]).contiguous()

def selftest(n=2048, d=64, device="cpu"):
    # float64: v1 transforms fold back to the original MLP; a shared-U online path on v1 weights fails
    torch.manual_seed(0)
    had = lambda m: C.sylvester(m).to(device)
    H = ("kron", [had(n // 256), had(16), had(16)])
    dg, du, dv = (signs(n, s, device) for s in (9101, 9102, 9103))
    st = dict(Ug=[("spec", H), ("sign", dg)], Uu=[("spec", H), ("sign", du)], Vs=[("sign", dv), ("spec", H)])
    for k in ("Ug", "Uu", "Vs"): validate(st[k], n)
    gW = torch.randn(2 * n, d, dtype=torch.float64, device=device); dW = torch.randn(d, n, dtype=torch.float64, device=device)
    x = torch.randn(5, d, dtype=torch.float64, device=device)
    ref = (torch.nn.functional.silu(x @ gW[:n].t()) * (x @ gW[n:].t())) @ dW.t()
    gWa, dWa = fold_gate_up(gW, st), fold_down(dW, st)
    gu = x @ gWa.t()
    g, u = apply(gu[:, :n], st["Ug"]), apply(gu[:, n:], st["Uu"])
    out = apply(torch.nn.functional.silu(g) * u, st["Vs"]) @ dWa.t()
    e = ((out - ref).norm() / ref.norm()).item()
    u_bad = apply(gu[:, n:], st["Ug"])
    out_bad = apply(torch.nn.functional.silu(g) * u_bad, st["Vs"]) @ dWa.t()
    e_bad = ((out_bad - ref).norm() / ref.norm()).item()
    print(f"v1_reference selftest n={n}: folded v1 MLP vs original rel {e:.1e}; shared U_gate on up' rel {e_bad:.2f}")
    assert e < 1e-12 and e_bad > 1e-2
    return e, e_bad

if __name__ == "__main__":
    C.DEV = "cpu"
    import common.transforms as _T; _T.DEV = "cpu"      # the constructors (C.sylvester) live in common/transforms.py
    selftest()
