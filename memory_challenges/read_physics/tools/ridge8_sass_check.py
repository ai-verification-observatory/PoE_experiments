# ridge8_sass_check.py SASS_FILE: offline hazard scan of every r8_kernel instantiation (the check behind the fix of the ridge8 fault of 2026-11-02; README.md).
# SASS_FILE = cuobjdump -sass build/ridge8/<tag>/cuda.cuda.o (cuobjdump from the triton package). Usage on the login node.
# SASS hazard check for the sink-off (dump = 0) paths of every r8_kernel instantiation. Explores all control-flow
# paths from the kernel entry with the dump predicate fixed to false (sink off), tracking wgmma groups:
#   QGMMA adds its A registers to the current group and marks the accumulator in flight;
#   the commit marker (HGMMA.64x8x16 RZ, gdesc[URZ]) closes the group; WARPGROUP.DEPBAR.LE gsb0, 0x1 completes all but
#   the last group; ..., 0x0 completes all.
# Reports (acc) any non-wgmma instruction that reads or writes an accumulator register while any QGMMA may be in
# flight, and (A) any instruction that writes a register that is an A operand of an in-flight QGMMA.
import re, sys
src = open(sys.argv[1]).read()
funcs = re.split(r"\n\s*Function : ", src)[1:]
PRED = re.compile(r"^!?P[0-6]$")
def parse(f):
    ins = []
    for l in f.splitlines():
        mm = re.match(r"\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;", l)
        if mm: ins.append((int(mm.group(1), 16), mm.group(2)))
    return ins
def pred_writes(s):
    body = re.sub(r"^@!?P\d\s+", "", s)
    op, _, rest = body.partition(" ")
    ops = [o.strip() for o in rest.split(",")]
    w = set()
    if op.split(".")[0] in ("ISETP", "FSETP", "PLOP3", "LOP3", "DSETP", "HSETP2", "R2P", "VOTE", "PSETP"):
        for o in ops[:2]:
            if PRED.match(o) and not o.startswith("!"): w.add(o)
    elif len(ops) > 1 and PRED.match(ops[1]) and op.split(".")[0] in ("LEA", "IADD3", "IMAD", "SHF"):
        w.add(ops[1])
    return w
def dests(s):
    body = re.sub(r"^@!?P\d\s+", "", s)
    op, _, rest = body.partition(" ")
    ops = [o.strip() for o in rest.split(",")]
    if not ops or not re.match(r"^R\d+$", ops[0]): return set()
    r = int(ops[0][1:]); n = 1
    if op.startswith("LDSM") and op.endswith(".4"): n = 4
    elif op.startswith("LDSM") and op.endswith(".2"): n = 2
    elif ".128" in op: n = 4
    elif ".64" in op or op.startswith("IMAD.WIDE") or op.startswith("CS2R") or op.startswith("LDC.64"): n = 2
    return set(range(r, r + n))
res = []
for f in funcs:
    name = f.split("\n", 1)[0].strip()
    m = re.match(r"_Z9r8_kernelILi(\d+)ELb([01])ELi(\d)ELi(\d+)ELi(\d)E", name)
    if not m: continue
    MC, CO, MINB, BM, ABUF = map(int, m.groups())
    ins = parse(f); addr = [a for a, _ in ins]; idx = {a: i for i, a in enumerate(addr)}; I = dict(ins)
    q = [s for a, s in ins if "QGMMA" in s]
    if not q: accr = set(); N = 0
    if q:
        N = int(re.search(r"QGMMA\.64x(\d+)x32", q[0]).group(1)); d = int(re.search(r"QGMMA\S* R(\d+)", q[0]).group(1))
        accr = set(range(d, d + N // 2))
    dreg = set()
    for a, s in ins:
        mm = re.search(r"LDC R(\d+), c\[0x0\]\[0x260\]", s)
        if mm: dreg.add(mm.group(1))
    hacc, ha, seen, hst = set(), set(), set(), set()
    stack = [(addr[0], frozenset(), (), False, frozenset())]
    while stack:
        a, cur, grp, fl, dp = stack.pop()
        while True:
            st = (a, cur, grp, fl, dp)
            if st in seen: break
            seen.add(st)
            s = I[a]
            g = re.match(r"@(!?)(P\d)\s+", s)
            mm = re.match(r"(?:@!?P\d\s+)?ISETP\.NE\.AND (P\d), PT, R(\d+), RZ, PT", s)
            if "QGMMA" in s:
                ar = int(re.search(r"QGMMA\S* R\d+, R(\d+),", s).group(1)); cur = cur | frozenset(range(ar, ar + 4)); fl = True
            elif s.startswith("HGMMA.64x8x16.F16 RZ, gdesc[URZ]"):
                grp = grp + (cur,); cur = frozenset()
            elif "DEPBAR.LE gsb0, 0x0" in s and not g: grp = (); cur = frozenset(); fl = False
            elif "DEPBAR.LE gsb0, 0x1" in s and not g: grp = grp[-1:]
            if re.match(r"(?:@!?P\d\s+)?(STG|ST\.|RED|ATOM)", s) and "REDG.E.OR" not in s and "RED.E.OR" not in s:
                hst.add(f"{a:x} {s}")
            if "QGMMA" in s or s.startswith("HGMMA.64x8x16.F16 RZ, gdesc[URZ]") or "DEPBAR.LE gsb0" in s: pass
            elif "WARPGROUP" not in s and "GMMA" not in s:
                regs = {int(r) for r in re.findall(r"\bR(\d+)\b", s)}
                if fl and regs & accr: hacc.add(f"{a:x} {s}")
                live = set(cur).union(*grp) if grp else set(cur)
                if live and dests(s) & live: ha.add(f"{a:x} {s}")
            w = pred_writes(s)
            if mm and mm.group(2) in dreg: dp = dp | {mm.group(1)}
            elif w: dp = dp - w
            if "EXIT" in s and not g: break
            bm = re.match(r"(?:@(!?)(P\d)\s+)?BRA(?:\.\S+)?\s+(0x[0-9a-f]+)", s)
            nxt = addr[idx[a] + 1] if idx[a] + 1 < len(addr) else None
            if bm:
                neg, p, tgt = bm.group(1), bm.group(2), int(bm.group(3), 16)
                if p is None: a = tgt; continue
                if p in dp:
                    if neg == "!": a = tgt; continue
                    a = nxt; continue
                stack.append((tgt, cur, grp, fl, dp)); a = nxt; continue
            if nxt is None: break
            a = nxt
    res.append((BM, ABUF, MINB, MC, CO, (f"R{min(accr)}-R{max(accr)}" if accr else "-"), len(hacc), len(ha), sorted(hacc)[:2] + sorted(ha)[:2], len(hst), sorted(hst)[:2]))
tot = 0
for r in sorted(res):
    tot += r[6]
    print(f"bm={r[0]} abuf={r[1]} minb={r[2]} m={r[3]:3d} co={r[4]} acc {r[5]:8s} acc-hazards {r[6]:4d} A-reuse {r[7]:4d} "
          f"global-stores-reachable-sink-off {r[9]} {r[8][:1]} {r[10][:1]}")
print("TOTAL accumulator hazards", tot, "kernels", len(res), "| sink-off reachable global stores (excl. err atomic):", sum(r[9] for r in res))
