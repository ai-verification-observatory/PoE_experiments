# bfp8_blockhaar_a helper (offline, login node, no GPU): SASS hazard scan of every wgmma (HGMMA) kernel, after
# read_physics/ridge8_sass_check.py (the ridge8 incident: ptxas reused accumulator registers of in-flight wgmmas as
# scratch -> a corrupted descriptor -> illegal address).
#   python -m tools.bfp8_blockhaar_a_sass [SASS_FILE ...]     (default: dumps both build .o files with cuobjdump)
# Explores every control-flow path from each kernel's entry (branches both ways; loops until the state repeats),
# tracking wgmma groups: an HGMMA is in flight from issue; the HGMMA carrying "gsb0" closes (commits) the current group;
# WARPGROUP.DEPBAR.LE gsb0, N retires all but the newest N committed groups. Reports, per kernel:
#   W: a non-HGMMA instruction that WRITES a register of an in-flight accumulator (the fault pattern);
#   A: a non-HGMMA instruction that writes an A-operand register (RS form) of an in-flight HGMMA (wrong results);
#   R: a non-HGMMA instruction that READS an in-flight accumulator register (stale value: wrong results).
# Destinations are over-approximated (first register operand after leading predicates, widened by .64/.128/WIDE/...),
# so a report is a candidate to inspect; zero reports means no such access on any path.
import glob, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NO_RDEST = ("ST", "STS", "STG", "STL", "RED", "REDG", "REDUX_NO", "BAR", "BRA", "EXIT", "BSSY", "BSYNC", "WARPSYNC", "NOP",
            "DEPBAR", "UTMALDG", "UTMASTG", "UTMACMDFLUSH", "FENCE", "MEMBAR", "CCTL", "ERRBAR", "CGAERRBAR", "YIELD",
            "ISETP", "FSETP", "DSETP", "PSETP", "PLOP3", "R2UR", "UCGABAR_WAIT", "UCGABAR_ARV", "WARPGROUP", "ELECT",
            "VOTEU", "USETMAXREG", "CALL", "RET", "BPT", "S2UR", "ULDC", "UMOV", "UIADD3", "ULOP3", "USHF", "ULEA", "UIMAD",
            "UISETP", "USEL", "UFLO", "UPRMT", "USGXT", "UBMSK", "UPOPC", "UBREV")
REG = re.compile(r"\bR(\d+)\b")


def parse(f):
    ins = []
    for l in f.splitlines():
        m = re.match(r"\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;", l)
        if m: ins.append((int(m.group(1), 16), m.group(2)))
    return ins


def split_ops(s):
    body = re.sub(r"^@!?U?P[T\d]\s+", "", s)
    op, _, rest = body.partition(" ")
    return op, [o.strip() for o in rest.split(",")] if rest else []


def width(op):
    if op.startswith("HMMA"): return 4
    if ".128" in op or (op.startswith("LDSM") and op.endswith(".4")): return 4
    if (".64" in op or op.startswith("IMAD.WIDE") or op.startswith("CS2R") and ".32" not in op or op.startswith("LDSM") and op.endswith(".2")
            or op.split(".")[0] in ("DADD", "DMUL", "DFMA", "MOV64")):
        return 2
    return 1


def dests_reads(s):
    op, ops = split_ops(s)
    base = op.split(".")[0]
    if base in NO_RDEST or base.startswith("U") and base not in ("UMOV",):
        return set(), {int(r) for o in ops for r in REG.findall(o)}
    i = 0
    while i < len(ops) and re.match(r"^!?U?P[T\d]$", ops[i]): i += 1       # leading predicate destinations
    d = set()
    if i < len(ops) and re.match(r"^R\d+$", ops[i]):
        r = int(ops[i][1:]); d = set(range(r, r + width(op)))
        src = ops[i + 1:]
    else:
        src = ops[i:]
    reads = {int(r) for o in src for r in REG.findall(o)}
    if op.startswith("HMMA") or base in ("IMAD", "FFMA", "LOP3") : pass
    return d, reads


def scan_function(name, ins):
    addr = [a for a, _ in ins]; idx = {a: i for i, a in enumerate(addr)}; I = dict(ins)
    if not any("HGMMA" in s for _, s in ins): return None
    hz = {"W": set(), "A": set(), "R": set()}
    seen = set()
    nstate = 0
    # state: (pc, groups: tuple of (acc frozenset, a frozenset), cur_acc, cur_a)
    stack = [(addr[0], (), frozenset(), frozenset())]
    while stack:
        a, grp, cacc, ca = stack.pop()
        while True:
            st = (a, grp, cacc, ca)
            if st in seen: break
            seen.add(st); nstate += 1
            if nstate > 3_000_000: hz["W"].add("STATE LIMIT"); return hz
            s = I[a]
            g = re.match(r"@(!?)(U?P[\dT])\s+", s)
            if "HGMMA" in s:
                m = re.search(r"HGMMA\.64x(\d+)x16\S*\s+R(\d+),\s*(R(\d+),)?", s)
                if not m: hz["W"].add(f"{a:x} unparsed {s}"); break
                n, d = int(m.group(1)), int(m.group(2))
                acc = frozenset(range(d, d + n // 2))
                av = frozenset(range(int(m.group(4)), int(m.group(4)) + 4)) if m.group(4) else frozenset()
                cacc, ca = cacc | acc, ca | av
                if "gsb0" in s:
                    grp = grp + ((cacc, ca),); cacc, ca = frozenset(), frozenset()
                    if len(grp) > 4:                 # path-insensitive loops (e.g. "if (ks > 0) wait<1>" skipped on every
                        old = grp[:-3]               # trip): merge the oldest groups; their registers stay live until a wait
                        grp = ((frozenset().union(*[x for x, _ in old]), frozenset().union(*[y for _, y in old])),) + grp[-3:]
            elif "WARPGROUP.DEPBAR.LE gsb0" in s:
                k = int(re.search(r"gsb0,\s*0x([0-9a-f]+)", s).group(1), 16)
                if not g: grp = grp[len(grp) - k:] if k else ()
                # a predicated wait: keep the conservative (no-wait) state
            elif "WARPGROUP" in s:
                pass
            else:
                live_acc = set(cacc).union(*[x for x, _ in grp]) if grp else set(cacc)
                live_a = set(ca).union(*[y for _, y in grp]) if grp else set(ca)
                if live_acc or live_a:
                    d, rd = dests_reads(s)
                    if d & live_acc: hz["W"].add(f"{a:x} {s}")
                    if d & live_a: hz["A"].add(f"{a:x} {s}")
                    if rd & live_acc: hz["R"].add(f"{a:x} {s}")
            if re.search(r"\bEXIT\b", s) and not g: break
            if re.search(r"\b(BRX|JMX|CALL|RET)\b", s): hz["W"].add(f"{a:x} unsupported control flow {s}"); break
            bm = re.match(r"(?:@(!?)(U?P[\dT])\s+)?BRA(?:\.\S+)?\s+(0x[0-9a-f]+)", s)
            nxt = addr[idx[a] + 1] if idx[a] + 1 < len(addr) else None
            if bm:
                tgt = int(bm.group(3), 16)
                if bm.group(2) is None or bm.group(2) == "PT" and bm.group(1) != "!":
                    a = tgt; continue
                stack.append((tgt, grp, cacc, ca))
            if nxt is None: break
            a = nxt
    return hz


def main():
    files = sys.argv[1:]
    if not files:
        co = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "lib", "python3*", "site-packages",
                                           "triton", "backends", "nvidia", "bin", "cuobjdump")))
        assert co, "cuobjdump not found"
        objs = [os.path.join(os.path.dirname(HERE), "hidden_kernels", "build", "bfp8_blockhaar_a", "cuda.cuda.o"), os.path.join(os.path.dirname(HERE), "hidden_kernels", "build", "bfp8_blockhaar_a", "kf", "cuda.cuda.o")]
        srcs = [subprocess.run([co[0], "-sass", o], capture_output=True, text=True, check=True).stdout for o in objs if os.path.exists(o)]
    else:
        srcs = [open(f).read() for f in files]
    total = 0; nk = 0
    for src in srcs:
        for f in re.split(r"\n\s*Function : ", src)[1:]:
            name = f.split("\n", 1)[0].strip()
            hz = scan_function(name, parse(f))
            if hz is None: continue
            nk += 1
            n = sum(len(v) for v in hz.values()); total += n
            print(f"{name[:90]:90s} W {len(hz['W']):3d}  A {len(hz['A']):3d}  R {len(hz['R']):3d}")
            for k in "WAR":
                for x in sorted(hz[k])[:6]: print(f"      {k}: {x}")
    print(f"HGMMA kernels scanned: {nk}; total hazard reports: {total}" + ("  => CLEAN" if total == 0 else "  => INSPECT"))
    return total


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
