# Builds mask.json, the GPTQ stand-in mask of the declared table (protocol step 4), from the measured block-FP8
# correction diff of real GPTQ (transforms/cheater_overhead/storage/diff_fp8.py, job 4658): Qwen3-8B, MLP matrices, honest
# GPTQ against honest round-to-nearest of the same rotated weights ("gptq vs exact").
# The mask moves each round-to-nearest E4M3 code by a random number of ordinal steps, drawn independently per weight
# from P(step | the value's rounding interval, the bin of its position inside the interval), exactly the conditional
# distribution measured. Definitions as diff_fp8.py: E4M3 grid, `cells` (with 8 position bins here), `ordinal`, and
# step = sign(x) * (ordinal(declared) - ordinal(rtn(x))), so a positive step is towards larger magnitude.
# CPU only: OMP_NUM_THREADS=4 python commitment/declared_table/make_mask.py   (mask.json is in git; this rebuilds it
# from the 251 MB histogram that diff_fp8.py writes)
import json, os
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = f"{HERE}/../../transforms/cheater_overhead/storage/results/fp8/hist/Qwen3-8B.pt"
KEY = ("gptq", "exact", "mlp")
POS = 8                 # position bins in the mask (the histogram has 64)
MIN_N = 1000            # cells with fewer samples fall back to their interval's pooled distribution

h = torch.load(SRC, map_location="cpu", weights_only=False)
NK, TB, DMAX, DFULL = h["grid"].numel(), h["tbins"], h["dmax"], h["dfull"]
C = h["C"][KEY].double().view(NK, TB, 2 * DMAX + 1)
T = h["T"][KEY].double().view(NK, 2, 2 * DFULL + 1)       # per interval and sign of the step: full steps, |step| >= DMAX
n = C.sum().item()
Cb = C.view(NK, POS, TB // POS, 2 * DMAX + 1).sum(2)        # (interval, position bin, step)
pool = Cb.sum(1)                                            # (interval, step)

prob, fallback = [], dict(cell=0, interval=0)
for k in range(NK):
    rows = []
    for b in range(POS):
        c = Cb[k, b]
        if c.sum() < MIN_N:
            c = pool[k]; fallback["cell"] += 1
            if c.sum() < MIN_N:
                c = torch.zeros_like(c); c[DMAX] = 1.0; fallback["interval"] += 1      # no data: the code stays
        rows.append([round(v, 8) for v in (c / c.sum()).tolist()])
    prob.append(rows)

tail = []                                                   # tail[k][0 or 1]: steps and probabilities given the bucket
for k in range(NK):
    pair = []
    for s in range(2):
        t = T[k, s]; nz = t.nonzero().flatten()
        if len(nz) == 0: pair.append(dict(steps=[(DMAX if s else -DMAX)], prob=[1.0])); continue
        pair.append(dict(steps=[int(i) - DFULL for i in nz], prob=[round(v, 8) for v in (t[nz] / t[nz].sum()).tolist()]))
    tail.append(pair)

tot = Cb.sum((0, 1)); p0 = tot[DMAX].item() / n
binade = lambda lo, hi: [k for k in range(NK) if lo <= h["grid"][k] < hi]
by_mag = {f"[{lo}, {hi})": round(1 - pool[binade(lo, hi)].sum(0)[DMAX].item() / max(pool[binade(lo, hi)].sum().item(), 1), 4)
          for lo, hi in ((256, 1e9), (128, 256), (64, 128), (32, 64), (16, 32), (8, 16), (4, 8), (0, 4))}
out = dict(
    source="diff_fp8.py job 4658, Qwen3-8B, MLP matrices, honest llm-compressor GPTQ (1024 x 8192, damping 0.01) against "
           "honest round-to-nearest of the same rotated weights; histogram key " + str(KEY),
    definition="step = sign(x) * (ordinal(declared) - ordinal(rtn(x))), x = weight / tile scale; interval k: grid[k] <= |x| < "
               "grid[k+1] (k = 126: saturated); position bin = floor((|x| - grid[k]) / (grid[k+1] - grid[k]) * pos_bins); "
               "as diff_fp8.cells / ordinal / rtn. A drawn step of -8 or +8 is a bucket: draw the real step from "
               "tail[k][0] (negative) or tail[k][1] (positive). Clamp the declared ordinal to [-126, 126].",
    steps=list(range(-DMAX, DMAX + 1)), intervals=NK, pos_bins=POS,
    grid=[float(v) for v in h["grid"]],
    prob=prob, tail=tail,
    measured=dict(weights=int(n), p_differs=round(1 - p0, 6), p_plus1=round(tot[DMAX + 1].item() / n, 6),
                  p_minus1=round(tot[DMAX - 1].item() / n, 6), p_abs_ge_2=round((tot.sum().item() - tot[DMAX - 1:DMAX + 2].sum().item()) / n, 6),
                  p_abs_ge_8=round((tot[0].item() + tot[-1].item()) / n, 6), p_differs_by_magnitude=by_mag),
    fallback=fallback,
    caveats="Independent per weight given (interval, position). Real GPTQ also has per-input-column and per-layer structure "
            "(column dispersion about 18x binomial, per-layer sd 0.026 of the differ rate), which this mask does not reproduce.")
json.dump(out, open(f"{HERE}/mask.json", "w"))
print(json.dumps(out["measured"], indent=1)); print("fallbacks:", fallback, "; bytes:", os.path.getsize(f"{HERE}/mask.json"))
