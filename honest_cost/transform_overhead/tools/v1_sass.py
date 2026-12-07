# v1_sass.py: OFFLINE build + SASS check for the protocol-v1 modules (2026-12-07); no GPU needed, with the
# build toolchain on PATH (nvcc, CUDA_HOME, TORCH_CUDA_ARCH_LIST=9.0a, NVCC_APPEND_FLAGS as in README.md):
#   CUDA_VISIBLE_DEVICES= python -m tools.v1_sass MODULE [MODULE ...]
# Each module provides build_objects() -> list of compiled object files (the very builds setup() loads). Per object, as
# tools/bfp8_hadamard_b_sass (whose scanner is reused unchanged): registers, stack and local memory per kernel (spills must be
# 0), banned SASS (BPT / BRKPT / TRAP), and the wgmma hazard scan of every function containing HGMMA (any non-wgmma
# instruction touching an in-flight accumulator, any write of an in-flight A operand, overlapping chains). 0 is the gate.
import importlib, os, re, subprocess, sys
from tools.bfp8_hadamard_b_sass import CUOBJ, parse, regs_of

# the scanner of bfp8_hadamard_b_sass.scan, generalised to the SS form (A from a shared-memory descriptor:
# "HGMMA.64xNx16... Rd, gdesc[..]"), to FP8 wgmma (QGMMA.64xNx32) and to several accumulator chains in one wgmma group
# (the open group and every committed group hold a set of chains, each chain one accumulator register set; an HGMMA's
# accumulator must equal its own chain's set and must not overlap a different chain's)
GMMA = ("HGMMA", "QGMMA")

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
            acc_fl = set().union(*opn[0], *[c for g in grp for c in g[0]])
            a_fl = set(opn[1]).union(*[g[1] for g in grp]) if grp else set(opn[1])
            if any(g in s for g in GMMA):
                m = re.search(r"[HQ]GMMA\.64x(\d+)x(?:16|32)\S*\s+R(\d+),\s*(?:R(\d+),|gdesc)", s)
                if not m: hits.add(f"{a:x} UNPARSED {s}"); break
                n, d = int(m.group(1)), int(m.group(2))
                acc = frozenset(range(d, d + n // 2))
                A = frozenset(range(int(m.group(3)), int(m.group(3)) + 4)) if m.group(3) else frozenset()
                if A & acc_fl: hits.add(f"{a:x} A-from-inflight-acc {s}")
                others = set().union(*[c for c in opn[0] if c != acc], *[c for g in grp for c in g[0] if c != acc])
                if acc & others: hits.add(f"{a:x} acc-overlaps-other-chain {s}")
                opn = (opn[0] | frozenset([acc]), opn[1] | A)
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

def check_object(obj):
    tot, nk = 0, 0
    sass = subprocess.run([CUOBJ, "-sass", obj], capture_output=True, text=True, check=True).stdout
    res = subprocess.run([CUOBJ, "-res-usage", obj], capture_output=True, text=True, check=True).stdout
    print(f"== {obj}")
    for mm in re.finditer(r"Function ([^:]+):\s*\n\s*(REG:\d+ STACK:\d+ SHARED:\d+ LOCAL:\d+)", res):
        nm = subprocess.run(["c++filt", mm.group(1)], capture_output=True, text=True).stdout.strip()
        print(f"   {mm.group(2)}  {nm.replace('unsigned char', 'u8')[:150]}")
        if not re.search(r"STACK:0 .*LOCAL:0", mm.group(2)): print("   ^^^ SPILL / STACK USE"); tot += 1
    bad = [l for l in sass.splitlines() if re.search(r"\b(BPT|BRKPT|TRAP)\b", l)]
    if bad: print("   BANNED SASS:", bad[:3]); tot += len(bad)
    for f in re.split(r"\n\s*Function : ", sass)[1:]:
        name = f.split("\n", 1)[0].strip()
        ins = parse(f)
        if not any(g in s for _, s in ins for g in GMMA): continue
        hits, nst = scan(name, ins); nk += 1; tot += len(hits)
        dem = subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip()
        print(f"   wgmma scan {dem[:110]}: {sum(any(g in s for g in GMMA) for _, s in ins)} GMMA, {nst} states, hazards {len(hits)}")
        for h in sorted(hits)[:20]: print("      ", h)
    return tot, nk

def main():
    mods = sys.argv[1:]
    tot, nk = 0, 0
    for m in mods:
        mod = importlib.import_module(f"hidden_kernels.{m}")
        for obj in mod.build_objects():
            t, k = check_object(obj); tot += t; nk += k
    print(f"SASS GATE {' '.join(mods)}: {nk} wgmma kernels scanned, total findings {tot} -> {'PASS' if tot == 0 else 'FAIL'}")
    return tot

if __name__ == "__main__":
    sys.exit(1 if main() else 0)
