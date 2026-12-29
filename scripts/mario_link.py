"""Do the measured level-design features predict the frustration index?

    python scripts/mario_link.py

Pedersen et al.'s claim is not only that frustration is predictable from
behaviour, but that it is reachable from the *controllable* features a designer
sets --- gap count, gap width, gap-placement entropy. Their generator set those
directly; here they are measured off the ROM, so the same question can be asked
of levels nobody generated.

Six levels is a very small n. Spearman on six points is reported with that
stated, and is a direction rather than a test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TABLES = Path("results/tables")


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    # Check for a constant input BEFORE ranking. argsort(argsort(x)) on a
    # constant array returns 0..n-1, which is not constant, so a guard placed
    # after the ranking never fires -- and the result is a correlation against
    # an arbitrary tie order. Gap entropy is identically zero on all six of
    # these levels, and that bug reported rho = +0.657 for it.
    if a[ok].std() < 1e-12 or b[ok].std() < 1e-12:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    d = json.loads((TABLES / "mario_metrics.json").read_text())
    levels = d["rows"].keys() if "levels" not in d else d["levels"]
    levels = list(levels)
    frust = d["frustration"]
    geom = d["geometry"]
    rows = d["rows"]

    design = ["G", "gap_width_mean", "Hg", "linearity", "density", "leniency",
              "enemy_col_share", "enemy_compression"]
    behav = ["ts", "tll", "Jd", "dj", "tr", "tj", "J", "death_rate", "mean_x"]

    f = [frust[l] for l in levels]
    print(f"frustration index by level: "
          f"{ {l: round(frust[l], 3) for l in levels} }\n")

    print("Spearman against the frustration index (n = %d levels)" % len(levels))
    print(f"{'feature':<22}{'rho':>8}   source")
    print("-" * 46)
    out = {}
    for k in design:
        v = [geom[l].get(k, float("nan")) for l in levels]
        r = spearman(v, f)
        out[k] = r
        tag = "constant -- not computable" if r != r else "design (measured from ROM)"
        rs = "   --  " if r != r else f"{r:>+8.3f}"
        print(f"{k:<22}{rs}   {tag}")
    for k in behav:
        v = [rows[l].get(k, float("nan")) for l in levels]
        r = spearman(v, f)
        out[k] = r
        rs = "   --  " if r != r else f"{r:>+8.3f}"
        print(f"{k:<22}{rs}   behaviour")

    strongest = max(out, key=lambda k: abs(out[k]) if out[k] == out[k] else -1)
    print(f"\nstrongest association: {strongest} (rho = {out[strongest]:+.3f})")
    print("\nFour of these features are the index's own inputs (ts, tll, Jd, dj),")
    print("so their correlations are not evidence of anything. The design")
    print("features are the ones worth reading.")

    (TABLES / "mario_link.json").write_text(
        json.dumps({"levels": levels, "frustration": frust, "spearman": out},
                   indent=2, default=float), encoding="utf-8")
    print(f"\nwritten to {TABLES}/mario_link.json")


if __name__ == "__main__":
    main()
