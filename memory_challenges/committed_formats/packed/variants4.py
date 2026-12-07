# variants4 (2026-11-14): host-only size of PK4-style format variants (CPU, no GPU).
# Byte Huffman with code length cap LMAX; tile = 128 x 128 codes split into S streams of 16384 / S codes (two chains per
# stream, forward + backward, as PK4); header per tile = u16 base + S u8 deltas; u32 offset per tile; 256-byte table.
#   python memory_challenges/committed_formats/packed/variants4.py LAYER NAME
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pk3, pk4
layer, name = int(sys.argv[1]), sys.argv[2]
c, _ = pk3.load(layer, name)
f = np.bincount(c.reshape(-1), minlength=256).astype(np.int64); n = c.size
hb = f / n; H = float(-(hb[hb > 0] * np.log2(hb[hb > 0])).sum())
tl = pk3.tiles(c); T = tl.shape[0]
rows = []
for LMAX in (12, 13, 14, 15, 16):
    lens = pk3.pm_lengths(f, LMAX).astype(np.int16)
    huff = float((f * lens).sum() / n)
    for S in (16, 32, 64, 128):
        bits = np.zeros((T, S), np.int64)
        for c0 in range(0, T, 2000):
            ch = pk4.chains(np.ascontiguousarray(tl[c0:c0 + 2000])).reshape(-1, S, 16384 // S)
            bits[c0:c0 + ch.shape[0]] = lens[ch].astype(np.int64).sum(-1)
        slen = (bits + 7) // 8
        base = np.maximum(slen.min(1), slen.max(1) - 255)
        slen2 = np.maximum(slen, base[:, None])
        hdr = 2 + S
        tot = slen2.sum() + hdr * T + 4 * (T + 1) + 256
        r = dict(layer=layer, name=name, LMAX=LMAX, streams_per_tile=S, codes_per_stream=16384 // S, H_byte=H, huff_bits=huff,
                 bits_per_code=8 * tot / n, huff_over=huff - H, lane_pad=float((slen * 8 - bits).sum() / n),
                 base_pad=float(((slen2 - slen) * 8).sum() / n), headers=8 * hdr * T / n, offsets_table=8 * (4 * (T + 1) + 256) / n,
                 lut_bytes=2 << LMAX)
        r["hole"] = r["bits_per_code"] - H; r["cheater_saving"] = 1 - H / r["bits_per_code"]
        rows.append(r)
        print(f"LMAX {LMAX} S {S:3d} ({16384 // S:4d} codes/stream): {r['bits_per_code']:.4f} bits/code, hole {r['hole']:.4f} "
              f"(Huffman {r['huff_over']:.4f}, pad {r['lane_pad']:.4f}, base pad {r['base_pad']:.4f}, hdr {r['headers']:.4f}, "
              f"offs+table {r['offsets_table']:.4f}), cheater saves {100 * r['cheater_saving']:.2f}%", flush=True)
os.makedirs(os.path.join(pk4.RESULTS), exist_ok=True)
with open(os.path.join(pk4.RESULTS, "pk4_variants.jsonl"), "a") as fh:
    for r in rows: fh.write(json.dumps(dict(r, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")
