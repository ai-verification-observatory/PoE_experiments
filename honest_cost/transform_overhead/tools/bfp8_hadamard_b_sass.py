# bfp8_hadamard_b_sass.py: OFFLINE build + SASS gate for bfp8_hadamard_b (no GPU; run on the login node):
#   CUDA_VISIBLE_DEVICES= python -m tools.bfp8_hadamard_b_sass [VARIANT ...]      (default: tc)
# (with the build toolchain on PATH: nvcc, CUDA_HOME, TORCH_CUDA_ARCH_LIST=9.0a, NVCC_APPEND_FLAGS as in README.md)
# For each variant's build: (1) builds it exactly as setup() does (same source, flags and build directory, so the job
# loads this very object); (2) per kernel: registers, stack, local memory (spills must be 0); (3) banned SASS (BPT /
# BRKPT / TRAP); (4) wgmma hazard scan (the ridge8 fault of 2026-11-02) of every function containing HGMMA: explores every
# control-flow path from the entry, tracking the wgmma groups (an HGMMA joins the open group; the HGMMA carrying gsb0
# closes it; WARPGROUP.DEPBAR.LE gsb0, K retires all but the last K closed groups; an open group is never retired), and
# reports any non-wgmma instruction that reads or writes a register of an in-flight accumulator, any instruction that
# writes an in-flight A operand, and any HGMMA whose A operand overlaps an in-flight accumulator or whose accumulator
# overlaps one of a different in-flight chain. Register widths are over-approximated (vector suffixes, HMMA/LDSM/STSM
# operand sizes, .64 address pairs), so a hit is a candidate to inspect; 0 hits is the gate.
import os, re, subprocess, sys
from hidden_kernels import bfp8_hadamard_b as HB

CUOBJ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(re.__file__))), "site-packages", "triton",
                     "backends", "nvidia", "bin", "cuobjdump")
if not os.path.exists(CUOBJ):
    import triton
    CUOBJ = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")

def parse(f):
    ins = []
    for l in f.splitlines():
        mm = re.match(r"\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;", l)
        if mm: ins.append((int(mm.group(1), 16), mm.group(2)))
    return ins

def operands(s):
    body = re.sub(r"^@!?U?P[0-9T]\s+", "", s)
    op, _, rest = body.partition(" ")
    return op, [o.strip() for o in rest.split(",")] if rest else []

def regs_of(s):
    # (read-or-written registers, written registers), with over-approximated widths
    op, ops = operands(s)
    width = [1] * len(ops)
    if op.startswith("HMMA.16816"): width = [4, 4, 2, 4][:len(ops)]
    elif op.startswith("HMMA.1688"): width = [4, 2, 1, 4][:len(ops)]
    elif op.startswith("LDSM"): width = [4 if op.endswith(".4") else 2 if op.endswith(".2") else 1] + [1] * (len(ops) - 1)
    elif op.startswith("STSM"): width = [1] + [4 if op.endswith(".4") else 2 if op.endswith(".2") else 1] * (len(ops) - 1)
    elif ".128" in op: width = [4] * len(ops)
    elif ".64" in op or op.startswith(("IMAD.WIDE", "CS2R", "LDC.64", "DADD", "DMUL", "DFMA", "MOV.64")): width = [2] * len(ops)
    allr, wr = set(), set()
    for i, o in enumerate(ops):
        for mm in re.finditer(r"(?<![A-Z])R(\d+)(\.64)?", o):
            r = int(mm.group(1)); w = 2 if mm.group(2) else (width[i] if not o.startswith("[") else 1)
            rr = set(range(r, r + max(w, 1)))
            allr |= rr
            if i == 0 and not o.startswith("[") and not op.startswith(("ST", "RED", "ATOM", "SYNCS", "UBLKCP", "UTMA")):
                wr |= rr
    return allr, wr

def scan(name, ins):
    addr = [a for a, _ in ins]; idx = {a: i for i, a in enumerate(addr)}; I = dict(ins)
    hits, seen = set(), set()
    E = frozenset()
    stack = [(addr[0], (E, E), ())]
    nst = 0
    while stack:
        a, opn, grp = stack.pop()
        while True:
            st = (a, opn, grp)
            if st in seen: break
            seen.add(st); nst += 1
            s = I[a]
            acc_fl = set(opn[0]).union(*[g[0] for g in grp]) if grp else set(opn[0])
            a_fl = set(opn[1]).union(*[g[1] for g in grp]) if grp else set(opn[1])
            if "HGMMA" in s:
                m = re.search(r"HGMMA\.64x(\d+)x16\S*\s+R(\d+),\s*R(\d+),", s)
                if not m: hits.add(f"{a:x} UNPARSED {s}"); break
                n, d, ar = int(m.group(1)), int(m.group(2)), int(m.group(3))
                acc = frozenset(range(d, d + n // 2)); A = frozenset(range(ar, ar + 4))
                if A & acc_fl: hits.add(f"{a:x} A-from-inflight-acc {s}")
                others = set().union(*[g[0] for g in grp if g[0] != acc]) if grp else set()
                if opn[0] and opn[0] != acc: others |= set(opn[0])
                if acc & others: hits.add(f"{a:x} acc-overlaps-other-chain {s}")
                opn = (opn[0] | acc, opn[1] | A)
                if "gsb0" in s: grp = grp + (opn,); opn = (E, E)
            elif "WARPGROUP.DEPBAR.LE" in s:
                k = int(re.search(r"gsb0,\s*0x([0-9a-f]+)", s).group(1), 16)
                if re.match(r"@", s): pass                      # predicated wait: assume it may not execute
                else: grp = grp[len(grp) - k:] if k > 0 else ()
            elif "WARPGROUP.ARRIVE" in s:
                pass
            else:
                allr, wr = regs_of(s)
                if allr & acc_fl: hits.add(f"{a:x} touches-inflight-acc {s}")
                if wr & a_fl: hits.add(f"{a:x} writes-inflight-A {s}")
            pm = re.match(r"@(!?)(U?P[0-9T])\s+", s)
            always = pm is None or pm.group(2) == "PT" and pm.group(1) == ""
            never = pm is not None and pm.group(2) == "PT" and pm.group(1) == "!"
            if "EXIT" in s.split()[0 if pm is None else 1] and not never:
                if always: break
            bm = re.match(r"(?:@!?U?P[0-9T]\s+)?BRA(?:\.\S+)?\s+(?:`\()?(0x[0-9a-f]+)", s)
            nxt = addr[idx[a] + 1] if idx[a] + 1 < len(addr) else None
            if bm and not never:
                tgt = int(bm.group(1), 16)
                if always: a = tgt; continue
                stack.append((tgt, opn, grp))
            if nxt is None: break
            a = nxt
    return hits, nst

def main():
    variants = sys.argv[1:] or ["tc"]
    tot, nk = 0, 0
    for v in variants:
        o = HB.parse_variant(v)
        tag = HB.build(o["cfg8"], o["cfg32"], o["sth"], o["red"], o["sst"], o["cp3b"], o["ovl"])
        bdir = HB._EXT[tag][1]
        obj = os.path.join(bdir, "cuda.cuda.o")
        sass = subprocess.run([CUOBJ, "-sass", obj], capture_output=True, text=True, check=True).stdout
        res = subprocess.run([CUOBJ, "-res-usage", obj], capture_output=True, text=True, check=True).stdout
        print(f"== variant {v}: build {tag} ({bdir})")
        for mm in re.finditer(r"Function ([^:]+):\s*\n\s*(REG:\d+ STACK:\d+ SHARED:\d+ LOCAL:\d+)", res):
            nm = subprocess.run(["c++filt", mm.group(1)], capture_output=True, text=True).stdout.strip()
            print(f"   {mm.group(2)}  {nm.replace('unsigned char', 'u8')[:150]}")
            if not re.search(r"STACK:0 .*LOCAL:0", mm.group(2)): print("   ^^^ SPILL / STACK USE"); tot += 1
        bad = [l for l in sass.splitlines() if re.search(r"\b(BPT|BRKPT|TRAP)\b", l)]
        if bad: print("   BANNED SASS:", bad[:3]); tot += len(bad)
        for f in re.split(r"\n\s*Function : ", sass)[1:]:
            name = f.split("\n", 1)[0].strip()
            ins = parse(f)
            if not any("HGMMA" in s for _, s in ins): continue
            hits, nst = scan(name, ins); nk += 1; tot += len(hits)
            dem = subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip()
            print(f"   wgmma scan {dem[:110]}: {sum('HGMMA' in s for _, s in ins)} HGMMA, {nst} states, hazards {len(hits)}")
            for h in sorted(hits)[:20]: print("      ", h)
    print(f"SASS GATE: {nk} wgmma kernels scanned, total findings {tot} -> {'PASS' if tot == 0 else 'FAIL'}")
    return tot

if __name__ == "__main__":
    sys.exit(1 if main() else 0)
