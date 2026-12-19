# Round trip of the practical correction formats (diff_formats.py, formats B and C) on real weights: the diffs of
# Qwen3-8B's MLP weights (the cheater's FP8 and MXFP4 x MXFP4 rebuilds against honest GPTQ, diff_mxfp4.py) are encoded
# into packed byte streams, decoded from those bytes and a fresh rebuild (the cheater recomputes it online), and every
# declared MXFP4 code (4 bits, the sign of zeros included) and scale exponent must come back bit for bit. Sizes are the
# packed buffers' bytes; diff_formats.py's calculation is printed next to them.
# Per tensor, in the declared layout (row-major, 32-blocks along the input dimension), weights in chunks of G:
#   scales  a 2-bit symbol per block (0, +1, -1 to the cheater's exponent; 3: escape) + escapes (block index, exponent)
#   B       a "differs" bit per weight; per flagged weight one bit (+1 / -1 step, towards larger magnitude of the
#           cheater's value); escapes (position in chunk, 4-bit code) wherever that is still wrong
#   C       one bit for the weights in boundary cells (diff_formats.boundary_cells, from the saved histograms): take the
#           neighbour RTN did not pick; escapes wherever that is still wrong
# Variable-length streams (per-weight bits of B and C, escapes) carry the two-level index of diff_formats.py; zeros get
# the sign of the cheater's value unless an escape says otherwise. Usage: python transforms/cheater_overhead/storage/diff_roundtrip.py <master repo>
import os, sys, math, time
import torch
from common.master_rotation import DEVICE, JOB, short, free, log, tiny_check
from common.fp4a8 import q_e2m1, mxfp4, self_tests
from diff_mxfp4 import OUT_DIR, GRID, MLP, build, rebuild, rtn_exponents, cells, own_tests
from diff_formats import SUPER, REL, ABS, costs, boundary_cells

MODELS = ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B")
VARIANTS = ("fp8", "mxfp4")                               # the cheater's rebuilds of the writeup's table
FORMATS, CHUNKS = ("B", "C"), (64, 256, 4096)

# ---------------- bit streams ----------------
def pack(vals, width):
    # unsigned integers, `width` bits each, into one packed little-endian bit string (uint8); returns (bytes, bits)
    if width == 0 or vals.numel() == 0: return torch.zeros(0, dtype=torch.uint8, device=vals.device), 0
    bits = ((vals.long()[:, None] >> torch.arange(width, device=vals.device)) & 1).flatten()
    nbits = bits.numel(); bits = torch.nn.functional.pad(bits, (0, -nbits % 8)).view(-1, 8)
    return (bits << torch.arange(8, device=vals.device)).sum(1).to(torch.uint8), nbits

def unpack(buf, width, count):
    if width == 0 or count == 0: return torch.zeros(count, dtype=torch.long, device=buf.device)
    bits = ((buf.long()[:, None] >> torch.arange(8, device=buf.device)) & 1).flatten()[: width * count]
    return (bits.view(count, width) << torch.arange(width, device=buf.device)).sum(1)

def stream(counts, entries, width, G):
    # a variable-length stream: entries (in chunk order) packed at `width` bits, and its index from the per-chunk counts
    start = torch.cumsum(counts, 0) - counts; per = SUPER // G
    absol = start[::per]; rel = start - absol.repeat_interleave(per)
    assert rel.max().item() < 2 ** REL
    return dict(data=pack(entries, width), abs=pack(absol, ABS), rel=pack(rel, REL if G < SUPER else 0), width=width)

def starts(st, n_chunks, G):
    per = SUPER // G
    return (unpack(st["abs"][0], ABS, n_chunks // per).repeat_interleave(per)
            + unpack(st["rel"][0], REL if G < SUPER else 0, n_chunks))

def read_flagged(st, flags, G):
    # the stream's bit for each flagged weight: chunk start (from the index) + rank among the chunk's flagged weights
    f = flags.view(-1, G).long(); rank = (torch.cumsum(f, 1) - f).flatten()
    pos = starts(st, f.shape[0], G).repeat_interleave(G) + rank
    data = unpack(st["data"][0], 1, st["data"][1])
    out = torch.zeros_like(flags, dtype=torch.long); out[flags] = data[pos[flags]]
    return out

def size_bits(*streams):
    return sum(8 * s[k][0].numel() for s in streams for k in ("data", "abs", "rel") if k in s)

# ---------------- the codec ----------------
def code4(signed, zsign):
    # 4-bit E2M1 code: sign bit (negative, or a zero with its sign bit set) and magnitude index
    return ((signed < 0) | ((signed == 0) & zsign)).long() * 8 + signed.abs()

def honest_codes(v, e):
    u = v.float().flatten() / torch.exp2(e.flatten()).repeat_interleave(32)
    i = torch.bucketize(u.abs(), GRID.to(v.device))
    return code4(torch.where(torch.signbit(u), -i, i), torch.signbit(u))

def cheater_view(y, e):
    # the cheater's own code after the declared scale exponents e, and its value x in units of the block scale
    x = y.float().flatten() / torch.exp2(e.flatten()).repeat_interleave(32)
    q = q_e2m1(x); i = torch.bucketize(q.abs(), GRID.to(y.device))
    return x, torch.where(torch.signbit(q), -i, i)

def predicted(a, x, delta):
    # the code a format predicts before escapes: the cheater's signed code moved by delta steps (towards larger
    # magnitude of x), zeros signed as x
    s = torch.where(x < 0, -1, 1)
    return code4((a + s * delta).clamp(-7, 7), torch.signbit(x))

def escapes(pred, truth, G):
    # (position in chunk, code) wherever the prediction is wrong, as a stream
    bad = pred != truth; idx = bad.nonzero().flatten(); lg = int(math.log2(G))
    return stream(bad.view(-1, G).sum(1), (idx % G) | (truth[idx] << lg), lg + 4, G)

def apply_escapes(st, codes, G):
    lg = int(math.log2(G)); n_chunks = codes.numel() // G
    n = st["data"][1] // st["width"]; ent = unpack(st["data"][0], st["width"], n)
    chunk = torch.searchsorted(starts(st, n_chunks, G), torch.arange(n, device=codes.device), right=True) - 1
    codes = codes.clone(); codes[chunk * G + (ent & (G - 1))] = ent >> lg
    return codes

def encode(fmt, G, y, v, e, U=None, d=None):
    ea, eh = rtn_exponents(y).flatten(), e.flatten().long()
    ds = eh - ea.long(); sym = torch.where(ds == 0, 0, torch.where(ds == 1, 1, torch.where(ds == -1, 2, 3)))
    sesc = (sym == 3).nonzero().flatten(); lb = max(1, math.ceil(math.log2(ds.numel())))
    assert ((eh + 127) >= 0).all() and ((eh + 127) < 256).all(), "exponent outside E8M0"
    enc = dict(scale=dict(data=pack(sym, 2)), sesc=dict(data=pack(sesc | ((eh[sesc] + 127) << lb), lb + 8)))
    truth = honest_codes(v, e); x, a = cheater_view(y, e)
    s = torch.where(x < 0, -1, 1); delta = s * (torch.where(truth >= 8, -(truth - 8), truth) - a)   # signed, zeros as 0
    if fmt == "B":
        flags = delta != 0; bit = (delta < 0).long()
        enc["flags"] = dict(data=pack(flags, 1))
        enc["bits"] = stream(flags.view(-1, G).sum(1), bit[flags], 1, G)
        pred = predicted(a, x, torch.where(flags, 1 - 2 * bit, 0))
    else:
        c = cells(x); inU, dc = U[c], d[c]
        bit = (inU & (delta == dc)).long()
        enc["bits"] = stream(inU.view(-1, G).sum(1), bit[inU], 1, G)
        pred = predicted(a, x, torch.where(inU & (bit == 1), dc, 0))
    enc["esc"] = escapes(pred, truth, G)
    return enc

def decode(fmt, G, enc, y, U=None, d=None):
    # the declared values (BF16) and exponents from the streams and the cheater's rebuild y
    ea = rtn_exponents(y).flatten().long(); nb = ea.numel(); lb = max(1, math.ceil(math.log2(nb)))
    sym = unpack(enc["scale"]["data"][0], 2, nb)
    e = ea + torch.where(sym == 1, 1, 0) - torch.where(sym == 2, 1, 0)
    ns = enc["sesc"]["data"][1] // (lb + 8); se = unpack(enc["sesc"]["data"][0], lb + 8, ns)
    e[se & ((1 << lb) - 1)] = (se >> lb) - 127
    x, a = cheater_view(y, e.view(y.shape[0], -1).float())
    if fmt == "B":
        flags = unpack(enc["flags"]["data"][0], 1, x.numel()).bool()
        bit = read_flagged(enc["bits"], flags, G)
        codes = predicted(a, x, torch.where(flags, 1 - 2 * bit, 0))
    else:
        c = cells(x); inU = U[c]
        bit = read_flagged(enc["bits"], inU, G)
        codes = predicted(a, x, torch.where(inU & (bit == 1), d[c], 0))
    codes = apply_escapes(enc["esc"], codes, G)
    mag = GRID.to(y.device)[codes & 7] * torch.exp2(e.float()).repeat_interleave(32)
    val = torch.where(codes >= 8, -mag, mag).to(torch.bfloat16)
    return val.view(y.shape), e.view(y.shape[0], -1)

def codec_tests():
    # CPU, seconds: exact round trips on synthetic diffs with every kind of correction (±1 steps, larger steps, zero
    # signs, scale steps and scale escapes), for both formats and every chunk size
    g = torch.Generator().manual_seed(2)
    y = torch.randn(16, 4096, generator=g) * 0.02
    w = y * (1 + 0.05 * torch.randn(y.shape, generator=g)); w[0, :64] *= -1; w[1, :32] *= 9   # sign and scale changes
    e = rtn_exponents(w); e[2, :4] += 3; e[3, 5] -= 2
    v = (q_e2m1(w / torch.exp2(e).repeat_interleave(32, 1)) * torch.exp2(e).repeat_interleave(32, 1)).bfloat16()
    v[4, :50] = -0.0                                                            # zeros signed against the cheater
    U = torch.rand(8 * 128, generator=g) < 0.5; d = torch.where(torch.arange(8 * 128) % 128 < 64, 1, -1)
    for fmt in FORMATS:
        for G in CHUNKS:
            vv, ee = decode(fmt, G, encode(fmt, G, y, v, e, U, d), y.clone(), U, d)
            assert torch.equal(vv.view(torch.int16), v.view(torch.int16)) and torch.equal(ee.float(), e), (fmt, G)
    print("codec tests passed", flush=True)

# ---------------- the run ----------------
def run(master):
    out = f"{OUT_DIR}/roundtrip/{short(master)}.jsonl"
    t0 = time.time()
    print(f"{master}: round trip of the correction formats, job {JOB} on {torch.cuda.get_device_name(0)}", flush=True)
    tiny_check(); self_tests(); own_tests(); codec_tests()
    hist = torch.load(f"{OUT_DIR}/hist/{short(master)}.pt")
    b = build(master); del b["model"]; free()
    names = [n for n in b["names"] if n.split(".", 3)[3] in MLP]
    Rt = b["Q"].T.float().contiguous()
    tables = {(var, G): boundary_cells(hist[("gptq", var, "mlp")][1], G) for var in VARIANTS for G in CHUNKS}
    tot = {}
    for name in names:
        Wf = b["folded"].pop(name).to(DEVICE); v = b["gptq"].pop(name).to(DEVICE); e = b["scales"].pop(name).to(DEVICE)
        b["rotated"].pop(name)
        reader = not name.endswith("down_proj")
        for var in VARIANTS:
            y = rebuild(var, Wf, Rt, reader)                                    # offline, to encode
            y2 = rebuild(var, Wf, Rt, reader)                                   # the cheater's online rebuild
            y_diff = (y.view(torch.int32) != y2.view(torch.int32)).sum().item()
            for fmt in FORMATS:
                for G in CHUNKS:
                    U, d = (t.to(DEVICE) for t in tables[(var, G)])
                    enc = encode(fmt, G, y, v, e, U, d)
                    vv, ee = decode(fmt, G, enc, y2, U, d)
                    bad = (vv.view(torch.int16) != v.view(torch.int16)).sum().item() + (ee.float() != e).sum().item()
                    parts = {k: size_bits(s) for k, s in enc.items()}
                    rec = dict(model=master, attacker=var, honest="gptq", format=fmt, chunk=G, tensor=name,
                               weights=v.numel(), bits=sum(parts.values()), parts=parts, wrong=bad, rebuild_diff=y_diff, job=JOB)
                    log(out, rec)
                    t = tot.setdefault((var, fmt, G), dict(weights=0, bits=0, wrong=0, rebuild_diff=0, parts={}))
                    for k in ("weights", "bits", "wrong", "rebuild_diff"): t[k] += rec[k]
                    for k, x in parts.items(): t["parts"][k] = t["parts"].get(k, 0) + x
            del y, y2
        del Wf, v, e
    print(f"\n  {master} MLP weights vs honest GPTQ: measured bits per weight from the packed streams (calculated)", flush=True)
    print(f"  {'rebuild':8s}{'format':>7s}{'chunk':>7s}{'measured':>10s}{'calc':>8s}{'wrong':>7s}{'rebuild diff':>14s}   parts (bits/weight)", flush=True)
    for (var, fmt, G), t in tot.items():
        S, C, _ = hist[("gptq", var, "mlp")]; calc = costs(S, C, G)[fmt]; n = t["weights"]
        log(out, dict(model=master, attacker=var, honest="gptq", format=fmt, chunk=G, tensor="mlp", weights=n,
                      bits_per_weight=t["bits"] / n, calc_bits_per_weight=calc, wrong=t["wrong"],
                      rebuild_diff=t["rebuild_diff"], parts={k: x / n for k, x in t["parts"].items()}, job=JOB))
        print(f"  {var:8s}{fmt:>7s}{G:7d}{t['bits'] / n:10.3f}{calc:8.3f}{t['wrong']:7d}{t['rebuild_diff']:14d}   "
              + " ".join(f"{k} {x / n:.3f}" for k, x in t["parts"].items()), flush=True)
    assert all(t["wrong"] == 0 for t in tot.values()), "a round trip did not reproduce the declared codes"
    print(f"\n{master}: every declared code and scale came back bit for bit; done in {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    master = sys.argv[1]
    assert master in MODELS, f"usage: diff_roundtrip.py <{' | '.join(MODELS)}>"
    run(master)
