# stress_test.py
.github/workflows/stress-test.yml
#!/usr/bin/env python3
"""
stress_test.py - quantitative stress tests for "Inverting Biological Bottlenecks" (v2).

Three toy models, one per proposed architecture. Every number marked ILLUSTRATIVE is a
placeholder: replace it with measured or literature values and re-run. The point is to
find which claims survive when the numbers move, not to predict biology.

  A. Decoy ceiling   - how much normal collagen can a perfect decoy template deliver?
  B. Fatigue clock   - can cumulative shear fatigue separate "healthy" from "target"?
  C. Feedback loop   - does a stress-coupled secretion circuit stay stable?

Usage:  python stress_test.py [--quick] [--strict] [--out results] [--seed 1]
Needs:  numpy (matplotlib optional, for PNG plots)
"""
import argparse, csv, math, os, sys
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_PLT = True
except ImportError:
    HAVE_PLT = False

CLAIMS = []  # (test, claim, passed, detail)


def claim(test, text, passed, detail):
    CLAIMS.append((test, text, bool(passed), detail))
    print(f"  [{'PASS' if passed else 'FAIL'}] {text}\n         {detail}")


# --------------------------------------------------------------------------------------
# A. Topological decoy: ceiling on normal-collagen output
# --------------------------------------------------------------------------------------
def normal_output(n, s, wt_boost=1.0):
    """Normal-trimer output relative to a healthy cell (two good alleles).
    n  : chains of the mutated gene per trimer (3 = COL3A1 homotrimer; 2 = COL1A1 in type I)
    s  : fraction of mutant chains sequestered before assembly (0 = untreated,
         1 = mutant chains fully removed, i.e. equivalent to perfect allele silencing)
    wt_boost : wild-type allele output vs normal (1.0 = no compensation)
    Assumes random chain assembly and that any mutant-containing trimer is non-functional."""
    w = 0.5 * wt_boost
    T = w + 0.5 * (1.0 - s)
    return w ** n / T ** (n - 1)


def test_decoy(out):
    print("\n=== A. Decoy ceiling (dominant-negative collagen assembly) ===")
    rows = []
    for label, n in (("COL3A1 type III homotrimer (vEDS)", 3), ("COL1A1 in type I (OI)", 2)):
        print(f"  {label}")
        for s in (0.0, 0.5, 0.9, 0.99, 1.0):
            o = normal_output(n, s)
            rows.append((label, s, o))
            tag = "  <- untreated" if s == 0 else ("  <- = perfect allele silencing" if s == 1 else "")
            print(f"    sequestered {s:5.0%}: normal output {o:6.1%}{tag}")
    n3_untreated, n3_best = normal_output(3, 0.0), normal_output(3, 1.0)
    claim("A", "A decoy preserves more normal output than allele silencing (which leaves 50%)",
          n3_best > 0.5 + 1e-9,
          f"perfect sequestration tops out at {n3_best:.0%} with one wild-type allele; untreated baseline is "
          f"{n3_untreated:.1%} (type III) - the real gain to claim is 12.5% -> up to 50%, not a gain over silencing")
    print(f"  (output only exceeds 50% if the wild-type allele is also upregulated: x1.5 -> {normal_output(3, 1.0, 1.5):.0%})")
    if HAVE_PLT:
        xs = np.linspace(0, 1, 101)
        plt.figure(figsize=(6, 4))
        plt.plot(xs, [normal_output(3, x) for x in xs], label="type III homotrimer (n=3)")
        plt.plot(xs, [normal_output(2, x) for x in xs], label="type I, COL1A1 mutant (n=2)")
        plt.axhline(0.5, ls="--", c="gray", label="allele silencing (50%)")
        plt.xlabel("fraction of mutant chains sequestered"); plt.ylabel("normal trimers (vs healthy)")
        plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(out, "A_decoy_ceiling.png"), dpi=130); plt.close()


# --------------------------------------------------------------------------------------
# B. Shear-fatigue clock: Monte Carlo, Basquin S-N law + Miner's rule
# --------------------------------------------------------------------------------------
# name: (prob. visited per circuit, median shear dyn/cm2, sigma_ln, cycles per visit)  ILLUSTRATIVE
HEALTHY = {
    "large arteries":        (1.00, 20.0, 0.40, 10),
    "arterioles/capillaries": (1.00, 40.0, 0.50, 2),
    "spleen/liver filtration": (0.08, 300.0, 0.50, 1),   # the paper's own 'off-target organs'
}
TARGET = {"stenosis hit": None, "median": 1000.0, "sigma": 0.30, "cycles": 1}  # p_hit set per run
LOOP_S = 60  # one full circulation, seconds (ILLUSTRATIVE)


def simulate(rng, b, cv, hits_to_fail, p_hit, hours, n, target, exercise, filt=True, ex_scale=1.8):
    """Fraction of particles whose cumulative damage D >= 1 by `hours`.
    Shell strength S0 is scattered (lognormal, coefficient cv) between particles.
    Design: the *median* particle fails after `hits_to_fail` passes at 1000 dyn/cm2."""
    S0 = 1000.0 * hits_to_fail ** (1.0 / b) * np.exp(cv * rng.standard_normal(n))
    D = np.zeros(n)
    loops = int(hours * 3600 / LOOP_S)
    for L in range(loops):
        scale = ex_scale if (exercise and L % 5 == 0) else 1.0   # 20% of time at higher flow
        for name, (p, med, sig, cyc) in HEALTHY.items():
            if not filt and name.startswith('spleen'):
                continue
            hit = np.ones(n, bool) if p >= 1 else rng.random(n) < p
            sh = med * scale * np.exp(sig * rng.standard_normal(n))
            D += hit * cyc * (sh / S0) ** b
        if target:
            hit = rng.random(n) < p_hit
            sh = TARGET["median"] * np.exp(TARGET["sigma"] * rng.standard_normal(n))
            D += hit * TARGET["cycles"] * (sh / S0) ** b
    return float((D >= 1).mean())


def test_fatigue(out, quick, seed):
    print("\n=== B. Shear-fatigue clock (Monte Carlo) ===")
    print("  (all shear values, hit rates and exponents are ILLUSTRATIVE placeholders)")
    rng = np.random.default_rng(seed)
    n = 600 if quick else 2500
    hours, p_hit = 4.0, 0.01
    if quick:
        bs, cvs, hfs = (6, 10), (0.0, 0.3), (1, 3)
    else:
        bs, cvs, hfs = (4, 6, 10), (0.0, 0.15, 0.3, 0.5), (1, 3, 10)
    rows = []
    print(f"  {hours:.0f} h circulation; {p_hit:.0%} chance per circuit of passing the target lesion; n={n}/run")
    print("  Goal: >=50% activated at target AND <=5% activated off-target during exercise bouts")
    print("  filt  b   cv   hits   rest   exercise   target   goal")
    for filt in (True, False):
        for hf in hfs:
            for b in bs:
                for cv in cvs:
                    p_rest = simulate(rng, b, cv, hf, p_hit, hours, n, False, False, filt)
                    p_ex = simulate(rng, b, cv, hf, p_hit, hours, n, False, True, filt)
                    p_tgt = simulate(rng, b, cv, hf, p_hit, hours, n, True, False, filt)
                    ok = p_tgt >= 0.5 and p_ex <= 0.05
                    rows.append((int(filt), hf, b, cv, p_rest, p_ex, p_tgt, ok))
                    print(f"  {'on ' if filt else 'off'} {b:3d} {cv:4.2f} {hf:4d}  {p_rest:5.0%}   {p_ex:6.0%}   {p_tgt:6.0%}   {'OK' if ok else '-'}")
    with open(os.path.join(out, "B_fatigue_sweep.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["spleen_liver_filtration", "hits_to_fail", "basquin_b", "strength_cv",
                    "p_healthy_rest", "p_healthy_exercise", "p_target", "meets_goal"])
        w.writerows(rows)

    def frac(sel):
        sub = [r for r in rows if sel(r)]
        return sum(r[-1] for r in sub), len(sub)

    k_on, n_on = frac(lambda r: r[0] == 1)
    k_off, n_off = frac(lambda r: r[0] == 0)
    claim("B", "A workable design window exists when spleen/liver filtration is included",
          k_on > 0, f"{k_on}/{n_on} settings meet the goal")
    claim("B", "...and when filtration shear is ignored (best case for the concept)",
          k_off > 0, f"{k_off}/{n_off} settings meet the goal")
    k1, n1 = frac(lambda r: r[1] == 1)
    km, nm = frac(lambda r: r[1] > 1)
    claim("B", "Cycle-counting (multi-hit) designs beat single-hit threshold designs",
          nm and km / nm > (k1 / n1 if n1 else 0), f"multi-hit {km}/{nm} vs single-hit {k1}/{n1}")
    kc, nc = frac(lambda r: r[3] >= 0.3)
    claim("B", "The design window survives realistic batch scatter (cv >= 0.3)",
          kc > 0, f"{kc}/{nc} settings with cv >= 0.3 meet the goal")
    if HAVE_PLT and rows:
        plt.figure(figsize=(6.5, 4))
        for hf in hfs:
            sub = [r for r in rows if r[0] == 1 and r[1] == hf and r[2] == bs[0]]
            plt.plot([r[3] for r in sub], [r[6] for r in sub], "o-", label=f"target, hits_to_fail={hf}")
            plt.plot([r[3] for r in sub], [r[5] for r in sub], "x--", label=f"exercise off-target, hits={hf}")
        plt.xlabel("particle-to-particle strength scatter (cv)"); plt.ylabel("fraction activated in 4 h")
        plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(out, "B_fatigue.png"), dpi=130); plt.close()


# --------------------------------------------------------------------------------------
# C. Stress-coupled secretion loop: stability of the "parasitoid factory"
# --------------------------------------------------------------------------------------
def feedback(g, t_half_h, S0, a=1.0, K=1.0, hill=4, s_in=0.3, k_s=1.0, dt=0.05):
    """S = local stress/inflammation, P = secreted payload (arbitrary units).
    dP/dt = a*H(S) - kp*P      (stress-promoter-driven secretion, decays with half-life t_half)
    dS/dt = s_in + g*P - k_s*S (g<0: payload calms tissue; g>0: payload adds inflammation)"""
    kp = math.log(2) / t_half_h
    S, P = S0, 0.0
    hours = max(100.0, 15.0 / kp)   # >= 15 time constants
    for _ in range(int(hours / dt)):
        H = S ** hill / (K ** hill + S ** hill)
        P += dt * (a * H - kp * P)
        S = max(0.0, S + dt * (s_in + g * P - k_s * S))
    return S


def test_feedback(out):
    print("\n=== C. Stress-coupled secretion loop (stability) ===")
    print("  Legend: S = settles low, B = bistable (latches on if kicked), R = runaway   (ILLUSTRATIVE parameters)")
    gs = (-1.0, -0.3, 0.1, 0.3, 1.0)
    ths = (1, 6, 24, 72)
    print("   payload effect g \\ half-life (h):  " + "  ".join(f"{t:>4}" for t in ths))
    grid = {}
    for g in gs:
        cells = []
        for t in ths:
            lo, hi = feedback(g, t, 0.0), feedback(g, t, 5.0)
            code = "B" if abs(lo - hi) > 0.15 else ("R" if lo > 1.5 else "S")
            grid[(g, t)] = code
            cells.append(f"{code:>4}")
        kind = "calming" if g < 0 else "pro-inflammatory"
        print(f"   g = {g:+5.1f} ({kind:16s})        " + "  ".join(cells))
    claim("C", "Calming payloads (anti-fibrotic, protease inhibitors) are stable at every half-life",
          all(grid[(g, t)] == "S" for g in gs if g < 0 for t in ths), "rows with g < 0")
    claim("C", "Immune-recruiting / cytokine payloads stay safe if expression is transient (half-life <= 24 h)",
          all(grid[(g, t)] == "S" for g in gs if g > 0 for t in ths if t <= 24),
          "cells with g > 0 and half-life <= 24 h that latch or run away: "
          + str(sum(grid[(g, t)] != "S" for g in gs if g > 0 for t in ths if t <= 24)))


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="smaller Monte Carlo (fast smoke test)")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any claim check fails")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    test_decoy(args.out)
    test_fatigue(args.out, args.quick, args.seed)
    test_feedback(args.out)

    failed = [c for c in CLAIMS if not c[2]]
    md = ["# Stress-test summary", "", "| Test | Claim | Result | Detail |", "|---|---|---|---|"]
    md += [f"| {t} | {c} | {'PASS' if ok else '**FAIL**'} | {d} |" for t, c, ok, d in CLAIMS]
    text = "\n".join(md) + "\n"
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)
    print(f"\n{len(CLAIMS) - len(failed)}/{len(CLAIMS)} claim checks passed. Output in ./{args.out}/")
    if not HAVE_PLT:
        print("(matplotlib not installed: plots skipped)")
    sys.exit(1 if (args.strict and failed) else 0)


if __name__ == "__main__":
    main()
--quick