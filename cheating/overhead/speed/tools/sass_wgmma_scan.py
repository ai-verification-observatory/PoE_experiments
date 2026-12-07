# wgmma window hazard scan (usage: python sass_wgmma_scan.py <file.sass>, the output of nvdisasm): between WARPGROUP.ARRIVE and WARPGROUP.DEPBAR, no non-GMMA instruction may write a
# register that is a D (accumulator, 32 regs for 64x64 f32) or A (4 regs) operand of a QGMMA in that window, and no
# GMMA may be in flight outside a window (every DEPBAR waits for 0)
import re, sys
lines = open(sys.argv[1]).read().split("\n")
fn = None; inwin = False; win = []; nwin = 0; bad = 0; ngmma = 0; depbars = []
def regs(base, n): return {base + i for i in range(n)}
for ln in lines:
    m = re.match(r"^(_Z\S+):", ln)
    if m: fn = m.group(1); inwin = False; continue
    m = re.match(r"^\s+/\*([0-9a-f]+)\*/\s+(.*?)\s*;", ln)
    if not m: continue
    ins = m.group(2).strip()
    if "WARPGROUP.ARRIVE" in ins: inwin = True; win = []; continue
    if "GMMA" in ins and not inwin: print(fn, "GMMA OUTSIDE WINDOW", ins); bad += 1
    if inwin:
        if "WARPGROUP.DEPBAR" in ins:
            depbars.append(ins)
            inwin = False; nwin += 1
            busy = set()
            for w in win:
                if "GMMA" in w:
                    ngmma += 1
                    mm = re.search(r"GMMA\.64x(\d+)x\d+\S*\s+R(\d+),\s*(R(\d+)|gdesc)", w)
                    n = int(mm.group(1)); busy |= regs(int(mm.group(2)), n // 2)       # accumulators
                    if mm.group(4): busy |= regs(int(mm.group(4)), 4)                  # register A (else A in smem)
            # writes after the first GMMA
            seen = False
            for w in win:
                if "GMMA" in w: seen = True; continue
                if not seen: continue
                ops = w.split(None, 1)
                if len(ops) < 2: continue
                op = ops[0]
                if op.startswith("@"): ops = ops[1].split(None, 1); op = ops[0]
                dst = ops[1].split(",")[0].strip() if len(ops) > 1 else ""
                md = re.match(r"R(\d+)", dst)
                if md:
                    r = int(md.group(1)); wide = 2 if re.search(r"\.64|\.WIDE", op) else (4 if ".128" in op else 1)
                    if regs(r, wide) & busy: print(fn, "HAZARD:", w); bad += 1
        else: win.append(ins)
print(f"windows {nwin}, GMMAs {ngmma}, hazards {bad}, depbars {sorted(set(depbars))}")
