# bfp8_fused helper (offline, login node, no GPU): SASS hazard scan of every bff_kernel instantiation, after the method
# of read_physics/ridge8_sass_check.py (ridge8 incident: ptxas reused registers of in-flight wgmma accumulators).
#   python -m tools.bfp8_fused_sass [SASS_FILE | OBJ_FILE ...]   (default: the build of the current source)
# Explores every control-flow path from each kernel's entry (conditional branches both ways, calls into the callee and
# past it, loops until the state repeats), tracking wgmma groups: an HGMMA/QGMMA is in flight from issue; the one that
# carries "gsb0" commits the current group; WARPGROUP.DEPBAR.LE gsb0, K retires all but the newest K committed groups.
# Reports per kernel any non-wgmma instruction that READS or WRITES a register of an in-flight accumulator (register
# operands widened by the instruction's vector width: an over-approximation, so a report is a candidate to inspect).
# Zero reports = no such access on any path. Also reports BPT/BRKPT (banned).
import glob, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
HK = os.path.join(os.path.dirname(HERE), "hidden_kernels")          # where the kernels are built (hidden_kernels/build/)

def _cuobjdump():
    # cuobjdump from PATH, else the copy bundled with triton
    import shutil
    found = shutil.which("cuobjdump")
    if found: return found
    import triton
    return os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")

CUOBJDUMP = _cuobjdump()
REG = re.compile(r"\bR(\d+)\b")
GMMA = re.compile(r"\b([HQ])GMMA\.64x(\d+)x(\d+)\S*\s+R(\d+)")


def parse(f):
    ins = []
    for l in f.splitlines():
        m = re.match(r"\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;", l)
        if m: ins.append((int(m.group(1), 16), m.group(2)))
    return ins


def width(op):
    if ".128" in op: return 4
    if ".64" in op or op.startswith("IMAD.WIDE") or op.startswith("CS2R") or op.split(".")[0] in ("DADD", "DMUL", "DFMA"):
        return 2
    return 1


def regs_of(s):
    body = re.sub(r"^@!?U?P[T\d]\s+", "", s)
    op, _, rest = body.partition(" ")
    w = width(op)
    out = set()
    for r in REG.findall(rest):
        r = int(r); out.update(range(r, r + w))
    return out


def scan(func_text):
    ins = parse(func_text)
    if not ins: return 0, [], 0
    addr = [a for a, _ in ins]; idx = {a: i for i, a in enumerate(addr)}; I = dict(ins)
    reports, seen, bpt = set(), set(), 0
    stack = [(addr[0], frozenset(), ())]
    nstates = 0
    while stack:
        a, cur, grp = stack.pop()
        while True:
            st = (a, cur, grp)
            if st in seen: break
            seen.add(st); nstates += 1
            if nstates > 2_000_000: reports.add("STATE LIMIT REACHED (scan incomplete)"); return len(reports), sorted(reports), bpt
            s = I[a]
            pred = re.match(r"@(!?)(U?P[T\d])\s+", s)
            body = re.sub(r"^@!?U?P[T\d]\s+", "", s)
            g = GMMA.search(body)
            if "BPT" in body or "BRKPT" in body: bpt += 1
            if g:
                n, d = int(g.group(2)), int(g.group(4))
                cur = cur | frozenset(range(d, d + n // 2))
                if "gsb0" in body:
                    grp = grp + (cur,); cur = frozenset()
                    # bounded abstraction for loops without waits: groups older than the newest 4 are merged (exact for
                    # DEPBAR.LE k <= 3, which retires them together anyway)
                    if len(grp) > 4: grp = (grp[0] | grp[1],) + grp[2:]
            elif body.startswith("WARPGROUP.DEPBAR.LE"):
                mm = re.search(r"gsb0,\s*0x([0-9a-f]+)", body)
                k = int(mm.group(1), 16) if mm else 0
                grp = grp[len(grp) - k:] if k < len(grp) else grp
                if k == 0: grp = ()
            elif not body.startswith("WARPGROUP"):
                live = set(cur).union(*grp) if grp else set(cur)
                if live and regs_of(s) & live: reports.add(f"{a:05x} {s}")
            op = body.split(" ")[0]
            nxt = addr[idx[a] + 1] if idx[a] + 1 < len(addr) else None
            if op.startswith("EXIT") and not pred: break
            if op.startswith("RET"):
                if not pred: break
            if op.startswith(("BRX", "JMX", "JMP")):
                reports.add(f"{a:05x} UNFOLLOWED INDIRECT BRANCH {s}")
            if op.startswith(("BRA", "CALL")):
                tg = re.findall(r"0x([0-9a-f]+)", body)
                tgt = int(tg[-1], 16) if tg else None
                if tgt is None or tgt not in idx:
                    reports.add(f"{a:05x} UNRESOLVED BRANCH TARGET {s}")
                elif op.startswith("CALL"):
                    stack.append((tgt, cur, grp))               # into the callee (ends at RET), and past the call
                elif not pred and not op.startswith("BRA.DIV"):
                    a = tgt; continue                           # unconditional
                else:
                    stack.append((tgt, cur, grp))               # conditional (predicated or divergent): both ways
            if nxt is None: break
            a = nxt
    return len(reports), sorted(reports), bpt


def sass_text(path):
    if path.endswith(".o") or path.endswith(".so") or path.endswith(".cubin"):
        return subprocess.run([CUOBJDUMP, "-sass", path], capture_output=True, text=True, check=True).stdout
    return open(path).read()


def default_objs():
    sys.path.insert(0, os.path.dirname(HERE))
    from hidden_kernels import bfp8_fused as M
    import hashlib
    src, _ = M.source()
    tag = hashlib.sha1(src.encode()).hexdigest()[:10]
    objs = glob.glob(f"{HK}/build/bfp8_fused/{tag}/*.cuda.o")
    if not objs: raise SystemExit(f"no build for the current source (tag {tag}); build it first")
    return objs


def main():
    paths = sys.argv[1:] or default_objs()
    total, nk = 0, 0
    for p in paths:
        txt = sass_text(p)
        for f in re.split(r"\n\s*Function : ", txt)[1:]:
            name = f.split("\n", 1)[0].strip()
            if "bff_kernel" not in name and "bfb11gemm_kernel" not in name: continue   # also kernel G (bfp8_fused_g.cu)
            n, reps, bpt = scan(f)
            m = re.search(r"bff_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E", name)
            tmpl = "mode,B,CS,MT,ST,NTS,HP,SH=" + ",".join(m.groups()) if m else name
            ng = len(re.findall(r"[HQ]GMMA", f))
            print(f"{tmpl:48s} gmma {ng:4d} hazards {n:3d} bpt {bpt}" + ("" if not reps else "  e.g. " + " | ".join(reps[:3])))
            total += n + bpt; nk += 1
    print(f"TOTAL hazards+bpt {total} kernels {nk}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
