# Export of the real correction streams for the decode-speed measurement (diff_decode.py). Torch only, no custom kernels. Rebuilds, as diff_roundtrip.py does, Qwen3-8B's honest MXFP4 GPTQ weights
# (Haar seed 1000) and the cheater's MXFP4 x MXFP4 online rebuild, encodes every MLP tensor's corrections in format B
# with chunks of 256 weights (the 2.41-bit format behind e = 0.3 B), and saves per tensor, to local disk:
#   the packed streams (flags, sign bits + index, escapes + index, scale symbols, scale escapes),
#   the cheater's own 4-bit codes (computed with the declared scales) and RTN scale exponents (what its rebuild holds),
#   the declared 4-bit codes and scale exponents (the honest weights, and the decode's expected output).
# Every tensor is checked on export: diff_decode.ref_decode (torch, from the saved arrays only) must give back the
# declared codes and exponents bit for bit.
# Usage (from the repository root, PYTHONPATH=., 200 GB RAM, writes 7.2 GB to <POE_SCRATCH>/diff_decode):
#   python transforms/cheater_overhead/storage/diff_export.py Qwen/Qwen3-8B
import os, sys, time
import torch
from common.master_rotation import DEVICE, JOB, short, free
from diff_mxfp4 import MLP, build, rebuild, rtn_exponents
from diff_roundtrip import encode, honest_codes, cheater_view, code4, codec_tests
import diff_reference as DD

def nibbles(codes):
    # 4-bit codes (one per weight, 0..15) -> bytes, weight 2i in the low nibble of byte i
    c = codes.long().view(-1, 2)
    return (c[:, 0] | (c[:, 1] << 4)).to(torch.uint8)

def export_dict(name, y, v, e):
    # the arrays of one tensor (device of y): format-B streams, the cheater's codes and RTN exponents, the declared codes
    # and exponents; returns (dict, the encoder's streams)
    enc = encode("B", DD.G, y, v, e)
    x, a = cheater_view(y, e)
    n = v.numel(); nb = n // 32; lb = max(1, (nb - 1).bit_length())
    d = dict(name=name, shape=tuple(v.shape), n=n,
             flags=enc["flags"]["data"][0],
             sbits=enc["bits"]["data"][0], sbits_n=enc["bits"]["data"][1],
             sabs=enc["bits"]["abs"][0], srel=enc["bits"]["rel"][0],
             esc=enc["esc"]["data"][0], esc_n=enc["esc"]["data"][1] // enc["esc"]["width"],
             eabs=enc["esc"]["abs"][0], erel=enc["esc"]["rel"][0],
             scale=enc["scale"]["data"][0],
             sesc=enc["sesc"]["data"][0], sesc_lb=lb, sesc_w=lb + 8, sesc_n=enc["sesc"]["data"][1] // (lb + 8),
             cheater=nibbles(code4(a, torch.signbit(x))), ea=(rtn_exponents(y).flatten().long() + 127).to(torch.uint8),
             declared=nibbles(honest_codes(v, e)), ed=(e.flatten().long() + 127).to(torch.uint8))
    return d, enc

def export(master):
    t0 = time.time(); out = f"{DD.EXPORT_DIR}/{short(master)}"; os.makedirs(out, exist_ok=True)
    print(f"{master}: export of format-B correction streams (MXFP4 x MXFP4 rebuild vs GPTQ, chunks {DD.G}), job {JOB}", flush=True)
    codec_tests()
    b = build(master); del b["model"]; free()
    names = [n for n in b["names"] if n.split(".", 3)[3] in MLP]
    Rt = b["Q"].T.float().contiguous()
    tot = dict(weights=0, bits=0)
    for i, name in enumerate(names):
        Wf = b["folded"].pop(name).to(DEVICE); v = b["gptq"].pop(name).to(DEVICE); e = b["scales"].pop(name).to(DEVICE)
        b["rotated"].pop(name)
        y = rebuild("mxfp4", Wf, Rt, not name.endswith("down_proj"))
        d, enc = export_dict(name, y, v, e)
        assert DD.ref_decode(d), f"{name}: the torch reference decode does not reproduce the declared codes"
        d = {k: (t.cpu() if torch.is_tensor(t) else t) for k, t in d.items()}
        bits = sum(8 * enc[k][p][0].numel() for k in enc for p in ("data", "abs", "rel") if p in enc[k])
        tot["weights"] += d["n"]; tot["bits"] += bits
        torch.save(d, f"{out}/{i:03d}.pt")
        print(f"  {i:3d} {name}: {d['n']} weights, {bits / d['n']:.3f} bits per weight, {d['esc_n']} escapes, "
              f"{d['sesc_n']} scale escapes; reference decode ok", flush=True)
        del Wf, v, e, y, enc; free()
    print(f"{master}: {len(names)} tensors, {tot['weights']} weights, {tot['bits'] / tot['weights']:.3f} bits per weight "
          f"(round trip, job 3440: 2.766); done in {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    export(sys.argv[1])
