# Merkle commitment of the reference pipeline (pipeline.py; README.md in this folder).
#
# Hash: standard BLAKE2s-256 (RFC 7693): exactly hashlib.blake2s(data, digest_size=32, person=P), no key, no salt,
# sequential mode. The personalisation field separates the domains. For the ~1.2 G leaves of one run it is computed for
# many inputs at once with plain torch int32 operations (CPU or GPU; no custom kernels, nothing compiled): every
# operation acts on one 32-bit word of millions of independent messages. Validated against hashlib in selftest().
#
# Tree over one tensor (or any byte string whose length is a multiple of 128):
#   units  the row-major bytes cut every 128 bytes; unit i = bytes [128 i, 128 i + 128)
#   leaf   BLAKE2s(person=b"RTleaf", unit)                       (two compressions: 128 bytes)
#   node   BLAKE2s(person=b"RTnode", left || right)              (one compression: two 32-byte digests)
#   level by level from the leaves up; an unpaired last node of a level is carried up unchanged; the root is the one
#   node left (for a single unit: its leaf hash)
# Top tree over a list of 32-byte roots (pipeline.py: the per-tensor roots in table order):
#   the same pairing and carrying rule, nodes BLAKE2s(person=b"RTtop", left || right), the roots are the bottom level
# Openings: path() gives the sibling digests from a leaf to the root (None where the node was carried); verify() checks
# one with hashlib only, independently of the torch code.
import hashlib
import torch

LEAF, NODE, TOP = b"RTleaf", b"RTnode", b"RTtop"
UNIT = 128
CPU_BELOW = 4096          # levels with at most this many nodes are finished with hashlib on the CPU
CHUNK = 1 << 21           # leaves hashed per torch batch (256 MB of input)

IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
SIGMA = ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
         (14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3),
         (11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4),
         (7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8),
         (9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13),
         (2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9),
         (12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11),
         (13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10),
         (6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5),
         (10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0))

def b2s(data, person):
    return hashlib.blake2s(data, digest_size=32, person=person).digest()

def s32(v):
    # an unsigned 32-bit value as the signed int32 torch stores (two's complement)
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v

def chain0(person):
    # BLAKE2s's initial chaining value: IV xor the parameter block (digest 32, key 0, fanout 1, depth 1, leaf length 0,
    # node offset 0, node depth 0, inner length 0, salt 0, personalisation padded with zeros to 8 bytes)
    p = person.ljust(8, b"\0")
    assert len(p) == 8, "personalisation is at most 8 bytes"
    P = (0x01010020, 0, 0, 0, 0, 0, int.from_bytes(p[:4], "little"), int.from_bytes(p[4:], "little"))
    return [IV[i] ^ P[i] for i in range(8)]

# ---------------- BLAKE2s on torch int32 vectors ----------------
# The 16 state words are held as four (4, N) tensors a, b, c, d (rows = the four columns of the 4 x 4 state). A column
# step is one G on all four rows; the diagonal step is the same G after rolling b, c, d by 1, 2, 3 rows. int32 addition
# wraps (two's complement), xor is bitwise, and the logical right shift is the arithmetic one masked to 32 - r bits.
_IDX = {}

def _idx(device):
    key = str(device)
    if key not in _IDX:
        t = lambda s, k: torch.tensor([s[k], s[k + 2], s[k + 4], s[k + 6]], dtype=torch.long, device=device)
        _IDX[key] = [(t(s, 0), t(s, 1), t(s, 8), t(s, 9)) for s in SIGMA]
    return _IDX[key]

def _rotr(x, r):
    # in place: rotate the 32-bit words of x right by r
    t = x >> r
    t &= (1 << (32 - r)) - 1
    x <<= 32 - r
    x |= t

def _g(a, b, c, d, mx, my):
    a += b; a += mx; d ^= a; _rotr(d, 16)
    c += d; b ^= c; _rotr(b, 12)
    a += b; a += my; d ^= a; _rotr(d, 8)
    c += d; b ^= c; _rotr(b, 7)

def _col(vals, device):
    return torch.tensor([s32(v) for v in vals], dtype=torch.int32, device=device)[:, None]

def compress(h, m, t, last):
    # one BLAKE2s compression for N messages: h (8, N) or (8, 1) int32 chaining values, m (16, N) int32 message words,
    # t the byte count after this block, last the final-block flag. Returns (8, N) int32
    dev, N = m.device, m.shape[1]
    a = h[0:4].expand(4, N).clone()
    b = h[4:8].expand(4, N).clone()
    c = _col(IV[0:4], dev).expand(4, N).clone()
    d = _col((IV[4] ^ (t & 0xFFFFFFFF), IV[5] ^ (t >> 32), IV[6] ^ (0xFFFFFFFF if last else 0), IV[7]), dev).expand(4, N).clone()
    for i0, i1, i2, i3 in _idx(dev):
        _g(a, b, c, d, m.index_select(0, i0), m.index_select(0, i1))
        b, c, d = b.roll(-1, 0), c.roll(-2, 0), d.roll(-3, 0)
        _g(a, b, c, d, m.index_select(0, i2), m.index_select(0, i3))
        b, c, d = b.roll(1, 0), c.roll(2, 0), d.roll(3, 0)
    return torch.cat([h[0:4] ^ a ^ c, h[4:8] ^ b ^ d], 0)

def hash_units(w, person=LEAF):
    # BLAKE2s of N 128-byte messages: w (32, N) int32, word j of every message in row j. Returns (8, N) digest words
    h = _col(chain0(person), w.device)
    h = compress(h, w[0:16], 64, False)
    return compress(h, w[16:32], 128, True)

def hash_pairs(level, person=NODE):
    # one level up: (8, n) digests -> (8, ceil(n / 2)); BLAKE2s(left || right) of each pair, an odd last one carried
    n = level.shape[1]; k = n // 2
    m = torch.cat([level[:, 0:2 * k:2], level[:, 1:2 * k:2]], 0)
    up = compress(_col(chain0(person), level.device), m, 64, True)
    return torch.cat([up, level[:, n - 1:]], 1) if n % 2 else up

def to_bytes(level):
    # (8, n) int32 digest words -> list of n 32-byte digests
    raw = level.T.contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return [raw[32 * i:32 * i + 32] for i in range(level.shape[1])]

def up_py(digests, person=NODE):
    # one level up with hashlib
    out = [b2s(digests[i] + digests[i + 1], person) for i in range(0, len(digests) - 1, 2)]
    return out + [digests[-1]] if len(digests) % 2 else out

# ---------------- trees ----------------
def as_words(t):
    # a tensor's row-major bytes as (n_units, 32) int32 (little-endian words, as BLAKE2s reads them)
    raw = t.contiguous().reshape(-1).view(torch.uint8)
    assert raw.numel() % UNIT == 0, f"{raw.numel()} bytes: not a multiple of {UNIT}"
    return raw.view(torch.int32).view(-1, UNIT // 4)

@torch.no_grad()
def tensor_root(t, keep=False, cpu_below=CPU_BELOW, chunk=CHUNK):
    # the root (32 bytes) of the tree over t's row-major bytes; keep: also return the levels for path()
    w = as_words(t); n = w.shape[0]
    level = torch.cat([hash_units(w[i:i + chunk].T.contiguous()) for i in range(0, n, chunk)], 1)
    levels = []
    while level.shape[1] > max(cpu_below, 1):
        if keep: levels.append(level)
        level = hash_pairs(level)
    d = to_bytes(level)
    while True:
        if keep: levels.append(d)
        if len(d) == 1: break
        d = up_py(d)
    return (d[0], levels) if keep else d[0]

def top_root(roots, keep=False):
    # the top tree over a list of 32-byte roots (nodes with person TOP)
    d, levels = list(roots), []
    while True:
        levels.append(d)
        if len(d) == 1: break
        d = up_py(d, TOP)
    return (d[0], levels) if keep else d[0]

def path(levels, i):
    # the opening of node i of the bottom level: sibling digests from the bottom up, None where the node was carried
    out = []
    for lv in levels[:-1]:
        n = lv.shape[1] if torch.is_tensor(lv) else len(lv)
        if i == n - 1 and n % 2: out.append(None)
        else:
            j = i ^ 1
            out.append(to_bytes(lv[:, j:j + 1])[0] if torch.is_tensor(lv) else lv[j])
        i //= 2
    return out

def verify(node, i, n, sibs, root, person=NODE):
    # hashlib only: does the bottom-level digest `node` at index i of a level of n nodes, with the opening sibs, give root?
    for s in sibs:
        if i == n - 1 and n % 2:
            if s is not None: return False
        else:
            if s is None: return False
            node = b2s(s + node, person) if i & 1 else b2s(node + s, person)
        i //= 2; n = (n + 1) // 2
    return n == 1 and node == root

def verify_unit(unit, i, n_units, sibs, root):
    return len(unit) == UNIT and verify(b2s(bytes(unit), LEAF), i, n_units, sibs, root)

def root_py(raw):
    # the reference: the whole tree with hashlib (small inputs only)
    d = [b2s(raw[k:k + UNIT], LEAF) for k in range(0, len(raw), UNIT)]
    while len(d) > 1: d = up_py(d)
    return d[0]

# ---------------- self-test ----------------
@torch.no_grad()
def selftest(device="cpu", n=1000, seed=0, log=print):
    # (1) torch BLAKE2s == hashlib on n random 128-byte leaves and n random 64-byte nodes (each personalisation);
    # (2) tree roots == the pure-hashlib tree for awkward sizes, through the torch levels and through the hashlib levels;
    # (3) an opening of a random unit verifies with hashlib; a flipped byte changes the root and fails the opening
    g = torch.Generator().manual_seed(seed)
    res = {}
    msgs = torch.randint(0, 256, (n, UNIT), generator=g, dtype=torch.uint8)
    for person in (LEAF, NODE, TOP):
        got = to_bytes(hash_units(msgs.to(device).view(torch.int32).view(n, 32).T.contiguous(), person))
        assert all(got[i] == b2s(msgs[i].numpy().tobytes(), person) for i in range(n)), f"128-byte leaves {person}"
    pairs = torch.randint(0, 256, (2 * n, 32), generator=g, dtype=torch.uint8)
    lv = pairs.to(device).view(torch.int32).view(2 * n, 8).T.contiguous()
    for person in (NODE, TOP):
        got = to_bytes(hash_pairs(lv, person))
        want = [b2s(pairs[2 * i].numpy().tobytes() + pairs[2 * i + 1].numpy().tobytes(), person) for i in range(n)]
        assert got == want, f"64-byte nodes {person}"
    odd = to_bytes(hash_pairs(lv[:, :7], NODE))
    assert odd[-1] == pairs[6].numpy().tobytes() and len(odd) == 4, "odd carry"
    res["hashlib_match"] = dict(leaves_128B=3 * n, nodes_64B=2 * n, device=str(device))
    sizes = [1, 2, 3, 4, 5, 7, 8, 9, 31, 33, 100, 257, 1000, 4097]
    for s in sizes:
        raw = torch.randint(0, 256, (s * UNIT,), generator=g, dtype=torch.uint8)
        ref = root_py(raw.numpy().tobytes())
        for cb in (1, 3, CPU_BELOW):
            assert tensor_root(raw.to(device), cpu_below=cb, chunk=97) == ref, f"tree of {s} units, cpu_below {cb}"
    res["tree_sizes"] = sizes
    # openings and a flipped byte, on a tensor of BF16 shape (rows of 80 units)
    t = torch.randn(300, 5120, generator=g).to(torch.bfloat16)
    nu = t.numel() * 2 // UNIT
    for cb in (1, CPU_BELOW):
        root, levels = tensor_root(t.to(device), keep=True, cpu_below=cb)
        assert root == root_py(t.contiguous().view(torch.uint8).numpy().tobytes()), "bf16 tensor root"
        raw = t.contiguous().view(-1).view(torch.uint8)
        for _ in range(20):
            i = int(torch.randint(0, nu, (1,), generator=g))
            unit = raw[UNIT * i:UNIT * (i + 1)].numpy().tobytes(); sibs = path(levels, i)
            assert verify_unit(unit, i, nu, sibs, root), f"opening of unit {i}"
            bad = bytearray(unit); bad[int(torch.randint(0, UNIT, (1,), generator=g))] ^= 1 << int(torch.randint(0, 8, (1,), generator=g))
            assert not verify_unit(bytes(bad), i, nu, sibs, root), "opening of a flipped unit verified"
        flip = raw.clone(); k = int(torch.randint(0, raw.numel(), (1,), generator=g)); flip[k] ^= 0x01
        assert tensor_root(flip.to(device), cpu_below=cb) != root, "a flipped byte kept the root"
    tr, tl = top_root([b2s(bytes([i]), LEAF) for i in range(11)], keep=True)
    for i in range(11):
        assert verify(tl[0][i], i, 11, path(tl, i), tr, TOP), "top-tree opening"
    res["openings"] = "20 random units x 2 paths verified with hashlib; flipped units rejected; flipped byte changes the root"
    log(f"merkle selftest on {device}: passed ({res})")
    return res

if __name__ == "__main__":
    torch.set_num_threads(4)
    selftest("cpu")
