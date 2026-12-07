# The full-scale v1 declaration of block256 (independent U for up): the table the challenge and committed-format
# measurements read. v1 changes only the up tensors (pipeline_v1.py: gate and down are v0's, bit for bit), so this
# regenerates the 128 up tensors with the pipeline's own functions and the mask seed, and hard-links gate and down from
# the saved v0 declaration. Written to <POE_DECLARED_DIR>/block256_v1/ with a manifest that holds file names, byte
# counts and Merkle roots only (no seed).
# Checks: layer 0's gate recomputed under v1 equals the saved v0 gate byte for byte (same seeds, same mask stream);
# up differs from v0's up; every up root recomputed from the written file.
# Usage (torch only, 64 GB RAM; after pipeline.py run block256 --save):
#   RT_MASK_SEED=<seed> POE_DECLARED_DIR=<POE_DECLARED_DIR> python memory_challenges/declared_table/declare_v1.py
import json, os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pipeline as PL
import pipeline_v1 as P1
from common.paths import declared_dir

KIND = "block256"
SRC = declared_dir(KIND)
DST = f"{SRC}_v1"

def main():
    t0 = time.time(); dev = "cuda"
    mask_seed = int(os.environ["RT_MASK_SEED"])
    src = json.load(open(f"{SRC}/manifest.json")); assert src["complete"] and src["checks_pass"]
    tseed = src["seeds"]["transform"]["seed"]
    assert tseed == PL.TSEED
    os.makedirs(DST, exist_ok=True)
    if os.path.exists(f"{DST}/manifest.json"): os.remove(f"{DST}/manifest.json")
    M = PL.load_mask(); Q = PL.draw_q(PL.D, tseed, dev)
    table = []; ok = dict(gate0_equal=None, up0_differs=None, up_roots_reread=0)
    for l in range(PL.LAYERS):
        lt = P1.draw_layer(KIND, PL.N, l, tseed, dev)
        if l == 0:                                       # gate under v1 must equal the saved v0 gate
            Wg = PL.synthetic_original(l, 0, device=dev)
            g = P1.declare_tensor(Wg, l, "gate", Q, lt, M, KIND, tseed, mask_seed)["codes"]
            saved = torch.frombuffer(bytearray(open(f"{SRC}/L000_gate_codes.u8", "rb").read()), dtype=torch.uint8)
            ok["gate0_equal"] = bool(torch.equal(g.contiguous().view(torch.uint8).view(-1).cpu(), saved)); del Wg, g, saved
            assert ok["gate0_equal"], "v1 gate of layer 0 differs from the saved v0 gate: seeds or mask stream differ"
        Wu = PL.synthetic_original(l, 1, device=dev)
        r = P1.declare_tensor(Wu, l, "up", Q, lt, M, KIND, tseed, mask_seed); code, s = r["codes"], r["scales"]
        if l == 0:
            old = torch.frombuffer(bytearray(open(f"{SRC}/L000_up_codes.u8", "rb").read()), dtype=torch.uint8)
            ok["up0_differs"] = not torch.equal(code.contiguous().view(torch.uint8).view(-1).cpu(), old); del old
            assert ok["up0_differs"]
        rc = PL.commit(code); rs = PL.commit(PL.scale_bytes(s))
        cf, sf = f"L{l:03d}_up_codes.u8", f"L{l:03d}_up_scales.f32"
        for fn, t in ((cf, code), (sf, s)):
            with open(f"{DST}/{fn}", "wb") as f:
                f.write(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()); f.flush(); os.fsync(f.fileno())
        back = torch.frombuffer(bytearray(open(f"{DST}/{cf}", "rb").read()), dtype=torch.uint8).to(dev)
        assert PL.commit(back.view(code.shape)) == rc, f"re-read root L{l} up"; ok["up_roots_reread"] += 1
        up = dict(layer=l, name="up", shape=list(code.shape), codes=cf, codes_bytes=code.numel(), scales=sf,
                  scales_shape=list(s.shape), codes_root=rc.hex(), scales_root=rs.hex())
        del Wu, r, code, s, back
        for e in src["table"]:                           # gate and down: v0's files, hard-linked
            if e["layer"] == l and e["name"] in ("gate", "down"):
                for k in ("codes", "scales"):
                    if os.path.exists(f"{DST}/{e[k]}"): os.remove(f"{DST}/{e[k]}")
                    os.link(f"{SRC}/{e[k]}", f"{DST}/{e[k]}")
        table += [next(e for e in src["table"] if e["layer"] == l and e["name"] == "gate"), up,
                  next(e for e in src["table"] if e["layer"] == l and e["name"] == "down")]
        if l % 16 == 0: print(f"layer {l} done, {time.time() - t0:.0f}s", flush=True)
    man = dict(what="declared block-FP8 codes, blue v1 transform application (independent U for up), transform block256",
               complete=True, checks_pass=True, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               job=os.environ.get("SLURM_JOB_ID", "local"), format=src["format"], order=src["order"], layers=src["layers"],
               shapes=src["shapes"], transform="v1: Q Haar; P random; U_gate, U_up (independent), V blockdiag Haar 256x256",
               table=table, merkle=src["merkle"], checks=ok,
               note="gate and down are hard links to the v0 declaration (identical under v1); no seed is stored here")
    tmp = f"{DST}/manifest.json.tmp"; json.dump(man, open(tmp, "w"), indent=1); os.replace(tmp, f"{DST}/manifest.json")
    print(f"done in {time.time() - t0:.0f}s; checks {ok}", flush=True)

if __name__ == "__main__":
    main()
