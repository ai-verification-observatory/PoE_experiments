# Torch reference decoder of correction format B (diff_roundtrip.py's codec) from the exported arrays alone
# (diff_export.py): the expected output of the CUDA decoder (diff_decode.py), and the export's self-check. Independent of
# the cheater's rebuild: it starts from the cheater's 4-bit codes and RTN exponents, as the cheater holds them online.
#   per weight      a "differs" flag; per flagged weight one bit from the chunk's sign stream (0: one step up in
#                   magnitude, 1: one step down; down from magnitude 0 is magnitude 1 with the sign flipped; up from 7
#                   stays 7); escapes (position in chunk, 4-bit code) replace whole codes
#   per 32-block    a 2-bit scale symbol: 0 keep, 1 +1, 2 -1 to the cheater's exponent, 3 escape (global list of
#                   (block index, exponent + 127), sorted by block)
#   index           sign and escape streams: a 32-bit start per superblock of 4096 weights + a 13-bit offset per chunk
import os
import torch

EXPORT_DIR = os.environ.get("DIFF_EXPORT_DIR") or (os.path.join(os.environ["POE_SCRATCH"], "diff_decode")
                                                  if os.environ.get("POE_SCRATCH") else "<POE_SCRATCH is not set>/diff_decode")
G, SUPER, REL = 256, 4096, 13

def unpack(buf, width, count):
    # `count` unsigned integers of `width` bits from a little-endian packed byte string (diff_roundtrip.pack)
    if count == 0: return torch.zeros(0, dtype=torch.long, device=buf.device)
    nbytes = (width * count + 7) // 8
    bits = ((buf[:nbytes].long()[:, None] >> torch.arange(8, device=buf.device)) & 1).flatten()[: width * count]
    return (bits.view(count, width) << torch.arange(width, device=buf.device)).sum(1)

def nib(buf):
    b = buf.long()
    return torch.stack([b & 15, b >> 4], 1).flatten()

def starts(abs_, rel, nchunks):
    per = SUPER // G
    return unpack(abs_, 32, nchunks // per).repeat_interleave(per) + unpack(rel, REL, nchunks)

@torch.no_grad()
def decode(d):
    # (declared codes [n] 0..15, declared exponents + 127 [n / 32]) from the arrays of one tensor
    n = d["n"]; nch = n // G; nb = n // 32
    f = unpack(d["flags"], 1, n).bool()
    rank = (torch.cumsum(f.view(-1, G).long(), 1) - f.view(-1, G).long()).flatten()
    pos = starts(d["sabs"], d["srel"], nch).repeat_interleave(G) + rank
    sb = unpack(d["sbits"], 1, d["sbits_n"])
    minus = torch.zeros(n, dtype=torch.bool, device=f.device); minus[f] = sb[pos[f]].bool()
    c = nib(d["cheater"]); mag, sg = c & 7, c >> 3
    inc, dec = f & ~minus, f & minus
    dz, dnz = dec & (mag == 0), dec & (mag > 0)
    mag = (mag + inc.long() - dnz.long() + dz.long()).clamp(max=7); sg = sg ^ dz.long()
    code = (sg << 3) | mag
    ne = d["esc_n"]
    if ne:
        ent = unpack(d["esc"], 12, ne)
        st = starts(d["eabs"], d["erel"], nch)
        chunk = torch.searchsorted(st, torch.arange(ne, device=f.device), right=True) - 1
        code[chunk * G + (ent & (G - 1))] = ent >> 8
    sym = unpack(d["scale"], 2, nb)
    e = d["ea"].long() + (sym == 1).long() - (sym == 2).long()
    if d["sesc_n"]:
        se = unpack(d["sesc"], d["sesc_w"], d["sesc_n"])
        e[se & ((1 << d["sesc_lb"]) - 1)] = se >> d["sesc_lb"]
    return code, e

def ref_decode(d):
    # True if the reference decode gives back the declared codes and exponents bit for bit
    code, e = decode(d)
    return bool(torch.equal(code, nib(d["declared"])) and torch.equal(e, d["ed"].long()))
