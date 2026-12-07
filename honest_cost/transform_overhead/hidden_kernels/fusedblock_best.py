# Combined same-job comparison of the three fused modules (fusedblock_a/b/p): their default variants side by side,
# so every overhead is measured against the fastest identity kernel of all modules. Variant "<base>_<k>": base in
# id/b256/b512/b1024, k = a (persistent), b (clusters), p (PDL chain). Delegates setup/run/error_flag to the module.
import importlib
MODS = {"a": "fusedblock_a", "b": "fusedblock_b", "p": "fusedblock_p"}
VARIANTS = [f"{v}_{k}" for v in ("id", "b256", "b512", "b1024") for k in ("b", "p", "a")]

def setup(key, variant, W8):
    base, k = variant.rsplit("_", 1)
    m = importlib.import_module(f"hidden_kernels.{MODS[k]}")
    st = m.setup(key, base, W8)
    st["_mod"] = m
    return st

def run(st, x8, h8, sx, sw, s):
    return st["_mod"].run(st, x8, h8, sx, sw, s)

def error_flag(st):
    f = getattr(st["_mod"], "error_flag", None)
    return bool(f(st)) if f else False
