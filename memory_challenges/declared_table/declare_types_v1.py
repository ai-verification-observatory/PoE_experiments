# Full-scale v1 declarations of the other neuron-side transform types (block32, block128, hadamard, kron, resid), so that
# every type is measured, not only block256. Same synthetic originals, transform seed, quantiser and mask stream as
# block256_v1; only the neuron-side type differs. All three tensors are declared with pipeline_v1.py (independent U for
# up). Writes <POE_DECLARED_DIR>/<kind>_v1/ in block256_v1's manifest format (file names, byte counts, Merkle roots;
# no seed).
# Checks: layer 0's function under v1 (factors orthogonal, inverses, gate/up against the permuted originals, the MLP
# output against the rotated original's, the negative control) on the exact float64 values; every codes root
# recomputed from the written file.
# Usage (torch only, 96 GB RAM; after declare_v1.py):
#   RT_MASK_SEED=<seed> POE_DECLARED_DIR=<POE_DECLARED_DIR> python memory_challenges/declared_table/declare_types_v1.py <kind>
import json, os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pipeline as PL
import pipeline_v1 as P1
from common.paths import declared_dir

ROOT = declared_dir()
SHAPES = {"gate": [PL.N, PL.D], "up": [PL.N, PL.D], "down": [PL.D, PL.N]}

def main(kind):
    assert kind in PL.TYPES and kind != "block256", kind
    t0 = time.time(); dev = "cuda"; tseed = PL.TSEED
    mask_seed = int(os.environ["RT_MASK_SEED"])
    ref = json.load(open(f"{ROOT}/block256_v1/manifest.json")); assert ref["complete"] and ref["checks_pass"]
    DST = f"{ROOT}/{kind}_v1"; os.makedirs(DST, exist_ok=True)
    if os.path.exists(f"{DST}/manifest.json"): os.remove(f"{DST}/manifest.json")
    PL.check_shape(kind, PL.N, PL.D)
    M = PL.load_mask(); Q = PL.draw_q(PL.D, tseed, dev)
    table = []; checks = dict(layer0_function=None, codes_roots_reread=0)
    for l in range(PL.LAYERS):
        lt = P1.draw_layer(kind, PL.N, l, tseed, dev)
        Ws = {name: PL.synthetic_original(l, j, device=dev) for j, name in enumerate(PL.MATS)}
        if l == 0:                                       # function check on the exact float64 values
            Wts = {name: P1.transform_tensor(Ws[name], name, Q, lt) for name in PL.MATS}
            fc = P1.function_checks(Ws, Wts, Q, lt, dev, explicit=False)
            checks["layer0_function"] = dict(passed=fc["pass"], max_err=fc["max_err"],
                                             neg_control_out_err=fc["neg_control_out_err"])
            print(f"layer 0 function check: pass={fc['pass']} max_err={fc['max_err']:.2e} "
                  f"neg_control={fc['neg_control_out_err']:.2e}", flush=True)
            assert fc["pass"], f"layer 0 function check failed: {fc}"
            del Wts; torch.cuda.empty_cache()
        for name in PL.MATS:
            r = P1.declare_tensor(Ws[name], l, name, Q, lt, M, kind, tseed, mask_seed); code, s = r["codes"], r["scales"]
            rc = PL.commit(code); rs = PL.commit(PL.scale_bytes(s))
            cf, sf = f"L{l:03d}_{name}_codes.u8", f"L{l:03d}_{name}_scales.f32"
            for fn, t in ((cf, code), (sf, s)):
                with open(f"{DST}/{fn}", "wb") as f:
                    f.write(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()); f.flush(); os.fsync(f.fileno())
            back = torch.frombuffer(bytearray(open(f"{DST}/{cf}", "rb").read()), dtype=torch.uint8).to(dev)
            assert PL.commit(back.view(code.shape)) == rc, f"re-read root L{l} {name}"; checks["codes_roots_reread"] += 1
            table.append(dict(layer=l, name=name, shape=list(code.shape), codes=cf, codes_bytes=code.numel(), scales=sf,
                              scales_shape=list(s.shape), codes_root=rc.hex(), scales_root=rs.hex()))
            del r, code, s, back
        del Ws; torch.cuda.empty_cache()
        if l % 16 == 0: print(f"layer {l} done, {time.time() - t0:.0f}s", flush=True)
    man = dict(what=f"declared block-FP8 codes, blue v1 transform application (independent U for up), transform {kind}",
               complete=True, checks_pass=True, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               job=os.environ.get("SLURM_JOB_ID", "local"), format=ref["format"], order=ref["order"],
               layers=PL.LAYERS, shapes=SHAPES, transform=f"v1: {PL.describe(kind, PL.N)}; U_up independent of U_gate, same type",
               table=table, merkle=ref["merkle"], checks=checks,
               note="same synthetic originals, transform seed, quantiser and mask stream as block256_v1; no seed is stored here")
    tmp = f"{DST}/manifest.json.tmp"; json.dump(man, open(tmp, "w"), indent=1); os.replace(tmp, f"{DST}/manifest.json")
    print(f"done in {time.time() - t0:.0f}s; checks {checks}", flush=True)

if __name__ == "__main__":
    for kind in sys.argv[1:]: main(kind)
