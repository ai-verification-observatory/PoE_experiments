#!/usr/bin/env python3
"""The README's tables from the shipped rows (CPU, standard library only, under a second).

  python commitment/inspection/fold_audits/tables.py            # all tables
  python commitment/inspection/fold_audits/tables.py first  # one of first, numpy, strong, jacobi, cheap, energy, matched

Rows: results/audit_search.jsonl (sections rows, energy: jobs 6572 and 6562; energy-strong: jobs 6627-6629),
results/jacobi.jsonl (jobs 6817-6823, 6827), results/cheap_mixer.jsonl (job 6824) and the numpy reference
results/audit_cpu_check_d256.log; results/energy_spread.jsonl (job 9739) and the energy-matched reruns
results/energy_match_strong.jsonl (jobs 9713-9715) and results/energy_match_cheap.jsonl (jobs 9716-9718). Rows
that later runs append (default --out of audit_search_gpu.py) are ignored: every table selects its jobs by id.
"""
import json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FORMS = ("per-row", "groups-shared", "groups-per-matrix")
ROW_CASES = [("per-row", 16, False), ("per-row", 192, False), ("groups-shared", 192, False),
             ("groups-per-matrix", 192, False), ("per-row", 192, True), ("groups-shared", 192, True)]


def rows(name):
    with open(os.path.join(RES, name)) as f:
        return [json.loads(line) for line in f if line.strip()]


def pick(rs, **kw):
    out = [r for r in rs if all(r.get(k) == v for k, v in kw.items())]
    return out


def one(rs, **kw):
    out = pick(rs, **kw)
    assert len(out) == 1, (kw, len(out))
    return out[0]


def first():
    """The first audit: 80-step single-start searches, in-sample scoring (jobs 6562 GPU, 6572 CPU)."""
    rs = rows("audit_search.jsonl")
    for job, where in (("6562", "one H100 SXM, float64"), ("6572", "CPU of the same server; d = 1024 in float32")):
        ds = sorted({r["d"] for r in pick(rs, job=job, section="rows")})
        print(f"\nROW SEARCH, job {job} ({where}): share of row energy in the k largest coefficients, "
              f"found (oracle where it differs from 100.0)")
        print("| weights | matrices | " + " | ".join(f"d = {d}" for d in ds) + " |")
        print("|---|---|" + "---|" * len(ds))
        for form, n, mixer in ROW_CASES:
            cells = []
            for d in ds:
                r = one(rs, job=job, section="rows", d=d, form=form, n_mat=n, mixer=mixer)
                c = f"{r['found'] * 100:.1f}"
                if abs(r["oracle"] - 1) > 5e-4:
                    c += f" ({r['oracle'] * 100:.1f})"
                cells.append(c)
            print(f"| {form + (' + mixer' if mixer else '')} | {n} | " + " | ".join(cells) + " |")
        for n in (16, 192):
            print(f"| null (dense), {n} matrices | | " + " | ".join(
                f"{one(rs, job=job, section='rows', d=d, form='per-row', n_mat=n, mixer=False)['null'] * 100:.1f}"
                for d in ds) + " |")
        print(f"\nENERGY SEARCH with the dense mixer, job {job}: rho found / oracle (in-sample; Gaussian = 1)")
        print("| d | matrices | per-row | groups-shared | groups-per-matrix | null (dense) |")
        print("|---|---|---|---|---|---|")
        for d in ds:
            for n in sorted({r["n_mat"] for r in pick(rs, job=job, section="energy", d=d)}):
                cells = []
                for form in FORMS:
                    r = one(rs, job=job, section="energy", d=d, form=form, n_mat=n)
                    cells.append(f"{r['found']:.2f} / {r['oracle']:.2f}")
                null = one(rs, job=job, section="energy", d=d, form="per-row", n_mat=n)["null"]
                print(f"| {d} | {n} | " + " | ".join(cells) + f" | {null:.2f} |")


def numpy():
    """d = 256: the numpy reference (audit_cpu_check.py) next to the torch port (same construction, other draws)."""
    txt = open(os.path.join(RES, "audit_cpu_check_d256.log")).read()
    rs = rows("audit_search.jsonl")
    print("\nd = 256, ENERGY SEARCH with the dense mixer: numpy reference vs torch port (CPU job 6572, GPU job 6562); "
          "found / oracle, null")
    print("| matrices | form | numpy | torch CPU (6572) | torch GPU (6562) |")
    print("|---|---|---|---|---|")
    for m in re.finditer(r"^\s+(\S+) \+ neuron-side mixer\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", txt, re.M):
        form, n, found, oracle, null = m.group(1), int(m.group(2)), *m.group(3, 4, 5)
        if form not in FORMS:
            continue
        cells = [f"{found} / {oracle}, {null}"]
        for job in ("6572", "6562"):
            r = one(rs, job=job, section="energy", d=256, form=form, n_mat=n)
            cells.append(f"{r['found']:.2f} / {r['oracle']:.2f}, {r['null']:.2f}")
        print(f"| {n} | {form} | " + " | ".join(cells) + " |")
    print("\nd = 256, ROW SEARCH: numpy vs torch, found / oracle / null (%)")
    print("| weights | matrices | numpy | torch CPU (6572) | torch GPU (6562) |")
    print("|---|---|---|---|---|")
    pat = re.compile(r"^\s+(per-row|groups-shared|groups-per-matrix)( \+ neuron-side mixer)?\s+(\d+)\s+\d+\s+"
                     r"([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", re.M)
    for m in pat.finditer(txt):
        form, mixer, n = m.group(1), m.group(2) is not None, int(m.group(3))
        cells = [f"{m.group(4)} / {m.group(5)} / {m.group(6)}"]
        for job in ("6572", "6562"):
            r = one(rs, job=job, section="rows", d=256, form=form, n_mat=n, mixer=mixer)
            cells.append(f"{r['found'] * 100:.1f} / {r['oracle'] * 100:.1f} / {r['null'] * 100:.1f}")
        print(f"| {form + (' + mixer' if mixer else '')} | {n} | " + " | ".join(cells) + " |")


def strong():
    """The strong search: 4 random + 4 seeded starts x 300 steps, held-out scoring (jobs 6627-6629, H100 NVL)."""
    rs = pick(rows("audit_search.jsonl"), section="energy-strong")
    print("\nSTRONG ENERGY SEARCH (dense mixer; n_mat = 3d/4): rho in-sample / held-out")
    print("| d | weights | found (best start by in-sample rho) | held-out, random starts | held-out, seeded starts "
          "| oracle P | random basis | job |")
    print("|---|---|---|---|---|---|---|---|")
    for d in (1024, 2048):
        for form in ("dense",) + FORMS:
            r = one(rs, d=d, form=form)
            rng = {}
            for kind in ("random", "seeded"):
                h = [s["rho_heldout"] for s in r["per_start"] if s["kind"] == kind]
                rng[kind] = f"{min(h):.2f}–{max(h):.2f}" if f"{min(h):.2f}" != f"{max(h):.2f}" else f"{min(h):.2f}"
            name = "dense (null)" if form == "dense" else form
            print(f"| {d} | {name} | {r['found_in']:.2f} / {r['found_heldout']:.2f} ({r['best_kind']}) | "
                  f"{rng['random']} | {rng['seeded']} | {r['oracle_in']:.2f} / {r['oracle_heldout']:.2f} | "
                  f"{r['random_in']:.2f} / {r['random_heldout']:.2f} | {r['job']} |")
    print("\nIn-sample rho of every start after 300 steps: spread per form")
    for d in (1024, 2048):
        for form in ("dense",) + FORMS:
            r = one(rs, d=d, form=form)
            v = [s["rho_in"] for s in r["per_start"]]
            last = [s["traj"][-2] for s in r["per_start"]]
            print(f"  d = {d} {form:18s} in-sample {min(v):.2f}–{max(v):.2f} (spread {max(v) - min(v):.3f}); "
                  f"step {last[0][0]} -> 300 of the best start: "
                  f"{max(r['per_start'], key=lambda s: s['rho_in'])['traj'][-2][1]:.2f} -> {max(v):.2f}; "
                  f"seconds per start {r['per_start'][0]['seconds']:.0f}")


def jacobi():
    """Jacobi rotations vs the fixed point, from the same start on the same matrices (jobs 6817-6823, 6827)."""
    rs = rows("jacobi.jsonl")
    print("\nJACOBI SEARCH (15 sweeps) vs the fixed point (300 steps, jobs 6627-6629), same start, same matrices: "
          "rho in-sample / held-out")
    print("| d | weights | start | Jacobi | fixed point | oracle P | random basis | same matrices | job |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rs, key=lambda r: (r["d"], (("dense",) + FORMS).index(r["form"]))):
        for s in r["per_start"]:
            fp = s["fixed_point"]
            name = "dense (null)" if r["form"] == "dense" else r["form"]
            print(f"| {r['d']} | {name} | {s['pick']} | {s['rho_in']:.2f} / {s['rho_heldout']:.2f} "
                  f"({s['traj'][-1][0]} sweeps) | {fp['rho_in']:.2f} / {fp['rho_heldout']:.2f} | "
                  f"{r['oracle_in']:.2f} / {r['oracle_heldout']:.2f} | {r['random_in']:.2f} / {r['random_heldout']:.2f} "
                  f"| {'yes' if r['replay_same'] else 'NO'} (job {r['replay_job']}) | {r['job']} |")
    print("\nSeconds per sweep (mean over the run): " + ", ".join(
        f"d = {r['d']} {r['form']} {s['pick']}: {sum(t[3] for t in s['traj'][1:]) / (len(s['traj']) - 1):.0f}"
        for r in rs for s in r["per_start"]))
    print("Pairs rotated in the last sweep (of d(d-1)/2): " + ", ".join(
        f"d = {r['d']} {r['form']} {s['pick']}: {s['traj'][-1][2]} of {r['d'] * (r['d'] - 1) // 2}"
        for r in rs for s in r["per_start"]))


def cheap():
    """Block-diagonal mixers of b rows: row search and block-energy search (job 6824, H100 SXM, 192 matrices)."""
    rs = rows("cheap_mixer.jsonl")
    order = ["none", "2", "4", "8", "16", "32", "dense"]
    head = "| d | weights | " + " | ".join(("b = 1 (none)" if b == "none" else "dense" if b == "dense" else f"b = {b}")
                                            for b in order) + " |"
    print("\nCHEAP MIXER, BLOCK-ENERGY SEARCH over the b-row blocks (blocks known to the auditor): held-out rho of "
          "the found basis (oracle P in parentheses)")
    print(head)
    print("|---|---|" + "---|" * len(order))
    for d in (512, 1024, 2048):
        for form in ("dense",) + FORMS:
            cells = []
            for b in order:
                r = one(rs, d=d, form=form, mixer=b)
                cells.append(f"{r['blocks_found_heldout']:.2f} ({r['blocks_oracle_heldout']:.2f})")
            name = "dense (null)" if form == "dense" else form
            print(f"| {d} | {name} | " + " | ".join(cells) + " |")
    print("\nCHEAP MIXER, ROW SEARCH: share of row energy in the k largest coefficients (%), found (oracle P)")
    print(head)
    print("|---|---|" + "---|" * len(order))
    for d in (512, 1024, 2048):
        for form in FORMS:
            cells = []
            for b in order:
                r = one(rs, d=d, form=form, mixer=b)
                cells.append(f"{r['rows_found'] * 100:.1f} ({r['rows_oracle'] * 100:.1f})")
            print(f"| {d} | {form} | " + " | ".join(cells) + " |")
        print(f"| {d} | null (dense) | " + " | ".join(
            f"{one(rs, d=d, form='per-row', mixer=b)['rows_null'] * 100:.1f}" for b in order) + " |")
    print("\nRandom basis, block held-out rho (range over forms and b, per d): " + ", ".join(
        f"d = {d}: {min(r['blocks_random_heldout'] for r in pick(rs, d=d)):.2f}–"
        f"{max(r['blocks_random_heldout'] for r in pick(rs, d=d)):.2f}" for d in (512, 1024, 2048)))


def chi2_q(nu, z):
    """Quantile of chi2 with nu degrees of freedom at standard normal quantile z (Wilson-Hilferty)."""
    return nu * (1 - 2 / (9 * nu) + z * math.sqrt(2 / (9 * nu))) ** 3


def energy():
    """Detection by energy alone (job 9739): variance of matrix and block energies over the dense null's."""
    rs = rows("energy_spread.jsonl")
    order = ["none", "8", "32", "dense"]
    print("\nENERGY STATISTIC (192 matrices per case, no search): variance of the energies of the b-row units over "
          "the dense null's 2·b·k²/d; unmatched / energy-matched")
    print("| d | weights | rows (b = 1) | 8-row blocks | 32-row blocks | matrices |")
    print("|---|---|---|---|---|---|")
    for d in sorted({r["d"] for r in rs}):
        for form in ("dense",) + FORMS:
            cells = []
            for b in order:
                u = [one(rs, d=d, form=form, mixer=b, energy_match=em)["unit"]["var_ratio"] for em in (False, True)]
                cells.append(f"{u[0]:.2f} / {u[1]:.2f}")
            print(f"| {d} | {'dense (null)' if form == 'dense' else form} | " + " | ".join(cells) + " |")
    m = [r["matrix"]["var_ratio"] for r in rs]
    print(f"\n(matrix-level ratio from the same draws in every block setting: unmatched sparse "
          f"{min(r['matrix']['var_ratio'] for r in rs if r['form'] != 'dense' and not r['energy_match']):.2f}–"
          f"{max(r['matrix']['var_ratio'] for r in rs if r['form'] != 'dense' and not r['energy_match']):.2f}, matched "
          f"{min(r['matrix']['var_ratio'] for r in rs if r['energy_match']):.2f}–"
          f"{max(r['matrix']['var_ratio'] for r in rs if r['energy_match']):.2f}, null "
          f"{min(r['matrix']['var_ratio'] for r in rs if r['form'] == 'dense'):.2f}–"
          f"{max(r['matrix']['var_ratio'] for r in rs if r['form'] == 'dense'):.2f}; {len(m)} rows)")
    z = 2.3263                                          # 1% one-sided
    n = next(n for n in range(3, 1000) if chi2_q(n - 1, z) <= 8 * chi2_q(n - 1, -z))
    print(f"Variance-ratio test with the null's spread known (energies Gaussian): {n} matrices separate a ratio of 8 "
          f"from 1 at 1% false alarm and 1% miss (chi2 quantiles, Wilson-Hilferty)")


def matched():
    """The held-out searches again with energy-matched cheaters (same draws, rows rescaled), against the originals."""
    old = pick(rows("audit_search.jsonl"), section="energy-strong")
    new = rows("energy_match_strong.jsonl")
    print("\nSTRONG ENERGY SEARCH, ENERGY-MATCHED (dense mixer; n_mat = 3d/4; same matrices and starts as jobs "
          "6627-6629, rows rescaled): held-out rho, matched (original)")
    print("| d | weights | found | oracle P | random basis | matrix-energy spread (in / held-out) | job |")
    print("|---|---|---|---|---|---|---|")
    for d in sorted({r["d"] for r in new}):
        for form in ("dense",) + FORMS:
            r, o = one(new, d=d, form=form), one(old, d=d, form=form)
            print(f"| {d} | {'dense (null)' if form == 'dense' else form} | {r['found_heldout']:.2f} "
                  f"({o['found_heldout']:.2f}) | {r['oracle_heldout']:.2f} ({o['oracle_heldout']:.2f}) | "
                  f"{r['random_heldout']:.2f} ({o['random_heldout']:.2f}) | {r['energy_in']['var_ratio']:.2f} / "
                  f"{r['energy_heldout']['var_ratio']:.2f} | {r['job']} |")
    oldc, newc = rows("cheap_mixer.jsonl"), rows("energy_match_cheap.jsonl")
    order = ["none", "2", "4", "8", "16", "32", "dense"]
    print("\nCHEAP MIXER, BLOCK-ENERGY SEARCH, ENERGY-MATCHED (same draws as job 6824): held-out rho of the found "
          "basis, matched (original); oracle P matched")
    print("| d | weights | " + " | ".join(("b = 1 (none)" if b == "none" else "dense" if b == "dense" else f"b = {b}")
                                         for b in order) + " |")
    print("|---|---|" + "---|" * len(order))
    for d in sorted({r["d"] for r in newc}):
        for form in ("dense",) + FORMS:
            cells = []
            for b in order:
                r, o = one(newc, d=d, form=form, mixer=b), one(oldc, d=d, form=form, mixer=b)
                cells.append(f"{r['blocks_found_heldout']:.2f} ({o['blocks_found_heldout']:.2f}); "
                             f"{r['blocks_oracle_heldout']:.2f}")
            print(f"| {d} | {'dense (null)' if form == 'dense' else form} | " + " | ".join(cells) + " |")
    print("\nCHEAP MIXER, ROW SEARCH, ENERGY-MATCHED: % of row energy in the k largest coefficients, "
          "matched (original)")
    print("| d | weights | " + " | ".join(("b = 1 (none)" if b == "none" else "dense" if b == "dense" else f"b = {b}")
                                         for b in order) + " |")
    print("|---|---|" + "---|" * len(order))
    for d in sorted({r["d"] for r in newc}):
        for form in FORMS:
            cells = []
            for b in order:
                r, o = one(newc, d=d, form=form, mixer=b), one(oldc, d=d, form=form, mixer=b)
                cells.append(f"{r['rows_found'] * 100:.1f} ({o['rows_found'] * 100:.1f})")
            print(f"| {d} | {form} | " + " | ".join(cells) + " |")
    sp = [r["energy_in"]["var_ratio"] for r in newc if r["form"] != "dense"]
    print(f"\nEnergy spread of the b-row units in the matched searched sets: {min(sp):.2f}–{max(sp):.2f} "
          f"(null rows: {min(r['energy_in']['var_ratio'] for r in newc if r['form'] == 'dense'):.2f}–"
          f"{max(r['energy_in']['var_ratio'] for r in newc if r['form'] == 'dense'):.2f})")
    same = all(one(newc, d=r["d"], form="dense", mixer=r["mixer"])["blocks_found_heldout"] == r["blocks_found_heldout"]
               for r in oldc if r["form"] == "dense" and r["d"] in {x["d"] for x in newc})
    print(f"Null (dense) rows identical to job 6824's (same draws, unmatched by construction): {same}")


TABLES = dict(first=first, numpy=numpy, strong=strong, jacobi=jacobi, cheap=cheap, energy=energy, matched=matched)

if __name__ == "__main__":
    for name in (sys.argv[1:] or TABLES):
        TABLES[name]()
