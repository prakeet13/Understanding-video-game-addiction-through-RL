"""Run the six proposed retention metrics across builds and score them.

    python scripts/metrics6.py --run results/runs/bc500-mid --episodes 60

"Which works best" is not a matter of taste, and this script answers it with
three tests every candidate metric has to pass:

  discriminability  Does it separate builds by more than its own error bar?
                    Reported as between-build spread over mean bootstrap
                    spread -- the same ratio the null-band test uses. Below
                    about 1 the metric cannot tell two builds apart.

  redundancy        Is it already in the index under another name? Reported
                    as the largest absolute correlation with any other metric
                    in the set, and separately with score dispersion, which
                    is what every retention rule in this project has so far
                    collapsed into.

  interpretability  Does its value move in the direction its definition
                    claims? Checked by hand against builds whose design is
                    known -- `flat` should look dull, `gap80` should look
                    lethal.

A fixed trained policy plays every build, so a difference between rows is a
property of the build and not of the agent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.config import PRESETS
from flappy.metrics6 import all_six, cache_entropy, verdict
from flappy.trainer import rollout_policy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_brain                      # noqa: E402

TABLES = Path("results/tables")

#: The metrics that go into the scoring. The diagnostic breakdowns
#: (shares, supports, the curve itself) are reported but not scored.
SCORED = ["churn_games", "tail_ratio", "cv_step", "cv_payout", "clutch_px",
          "clutch_frac", "hazard_early_excess", "hazard_flatness",
          "flow_bits", "flow_share", "behav_bits", "behav_share"]


def build_set() -> dict:
    v = PRESETS["vanilla"]
    return {
        "flat (dull)":    PRESETS["flat"],
        "gap150 (roomy)": v.variant(pipe_gap=150.0),
        "vanilla":        v,
        "maxed":          PRESETS["maxed"],
        "gap80 (tight)":  v.variant(pipe_gap=80.0),
        "ramp3.0":        v.variant(gap_shrink_per_score=3.0),
        "vr_mult=5":      v.variant(reward_schedule="variable_ratio",
                                    vr_multiplier=5.0, vr_probability=0.5),
    }


def bootstrap(eps: list[dict], b: int, rng) -> dict:
    """Spread of each metric under resampling of the episodes."""
    draws = {k: [] for k in SCORED}
    n = len(eps)
    for _ in range(b):
        pick = [eps[i] for i in rng.integers(0, n, n)]
        m = all_six(pick, policy=None, rng=np.random.default_rng(0))
        for k in SCORED:
            v = m.get(k, np.nan)
            draws[k].append(float(v) if v == v else np.nan)
    return {k: float(np.nanstd(v)) for k, v in draws.items()}


def corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() < 1e-12 or b[ok].std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/runs/bc500-mid",
                    help="trained brain that plays every build")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--boot", type=int, default=40)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--max-steps", type=int, default=30000,
                    help="episode step cap; the default 10k censors easy "
                         "builds, pinning their score to a constant")
    args = ap.parse_args()

    policy, norm = load_brain(Path(args.run))
    builds = build_set()
    rng = np.random.default_rng(args.seed)

    print(f"{Path(args.run).name} plays {len(builds)} builds "
          f"x {args.episodes} episodes\n")

    rows, boots = {}, {}
    for name, game in builds.items():
        game = game.variant(max_steps=args.max_steps)
        eps, _ = rollout_policy(policy, game, episodes=args.episodes,
                                seed=args.seed, norm=norm)
        cache_entropy(policy, eps, norm=norm)
        rows[name] = all_six(eps, policy=policy, norm=norm,
                             rng=np.random.default_rng(0))
        boots[name] = bootstrap(eps, args.boot, rng)
        r = rows[name]
        print(f"  {name:<16} score {r['mean_score']:>7.1f}  "
              f"churn {r['churn_games']:>5.1f}  "
              f"clutch {r['clutch_frac']:.3f}  "
              f"flow {r['flow_bits']:.3f}  "
              f"censored {r['censored_share']:.2f}")

    names = list(builds)

    # ---------------------------------------------------------- the table
    print("\n" + "=" * 78)
    print("THE SIX METRICS")
    print("=" * 78)
    hdr = ["churn_games", "tail_ratio", "cv_payout", "clutch_frac",
           "hazard_flatness", "flow_bits", "censored_share"]
    print(f"{'build':<16}" + "".join(f"{h[:10]:>12}" for h in hdr))
    print("-" * (16 + 12 * len(hdr)))
    for n in names:
        print(f"{n:<16}" + "".join(f"{rows[n][h]:>12.3f}" for h in hdr))

    print("\nchurn: which arm fired")
    print(f"{'build':<16} {'games':>7} {'frustr':>8} {'bored':>7} "
          f"{'survive':>8} | {'absvar games':>13} {'absvar bored':>13}")
    print("-" * 80)
    for n in names:
        r = rows[n]
        print(f"{n:<16} {r['churn_games']:>7.1f} {r['churn_frustration']:>8.2f} "
              f"{r['churn_boredom']:>7.2f} {r['survived_share'] if 'survived_share' in r else 1 - r['churn_frustration'] - r['churn_boredom']:>8.2f} | "
              f"{r['churn_games_absvar']:>13.1f} {r['churn_boredom_absvar']:>13.2f}")

    print("\nhazard lambda(t), first 8 obstacles")
    print(f"{'build':<16} {'support':>8}  curve")
    print("-" * 78)
    for n in names:
        c = rows[n]["hazard_curve"][:8]
        print(f"{n:<16} {rows[n]['hazard_support']:>8}  "
              + " ".join(f"{x:.3f}" for x in c))

    # ------------------------------------------------- discriminability
    print("\n" + "=" * 78)
    print("TEST 1 -- DISCRIMINABILITY  (between-build spread / bootstrap spread)")
    print("=" * 78)
    disc = {}
    print(f"{'metric':<20} {'between sd':>11} {'boot sd':>9} {'ratio':>8}  verdict")
    print("-" * 66)
    for k in SCORED:
        vals = np.asarray([rows[n][k] for n in names], dtype=float)
        if not np.isfinite(vals).all():
            disc[k] = float("nan")
            print(f"{k:<20} {'--':>11} {'--':>9} {'--':>8}  not computable")
            continue
        between = float(vals.std())
        within = float(np.mean([boots[n][k] for n in names]))
        ratio = between / (within + 1e-12)
        disc[k] = ratio
        label = "separates" if ratio >= 2 else ("marginal" if ratio >= 1
                                                else "cannot separate")
        print(f"{k:<20} {between:>11.3f} {within:>9.3f} {ratio:>8.2f}  {label}")

    # ------------------------------------------------------- redundancy
    print("\n" + "=" * 78)
    print("TEST 2 -- REDUNDANCY  (|r| with score dispersion, and worst |r| in set)")
    print("=" * 78)
    cv = [rows[n]["score_cv"] for n in names]
    mat = {k: [rows[n][k] for n in names] for k in SCORED}
    print(f"{'metric':<20} {'r vs score_cv':>14} {'worst |r| in set':>18}  with")
    print("-" * 70)
    red = {}
    for k in SCORED:
        rcv = corr(mat[k], cv)
        worst, partner = 0.0, "-"
        for j in SCORED:
            if j == k:
                continue
            c = abs(corr(mat[k], mat[j]))
            if c > worst:
                worst, partner = c, j
        red[k] = {"r_score_cv": round(rcv, 3), "worst_r": round(worst, 3),
                  "partner": partner}
        print(f"{k:<20} {rcv:>+14.3f} {worst:>18.3f}  {partner}")

    # ------------------------------------------------------------ verdict
    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    keep, drop = verdict(disc, red)
    print("\nkeep:")
    for k, d, rcv in keep:
        print(f"  {k:<20} discriminability {d:>6.2f}   r vs dispersion {rcv:>+.2f}")
    print("\ndrop:")
    for k, why in drop:
        print(f"  {k:<20} {why}")

    TABLES.mkdir(parents=True, exist_ok=True)
    out = {"run": args.run, "episodes": args.episodes, "boot": args.boot,
           "builds": names,
           "rows": {n: {k: (v if not isinstance(v, (np.floating, np.integer))
                            else float(v)) for k, v in rows[n].items()}
                    for n in names},
           "bootstrap_sd": boots,
           "discriminability": {k: (None if disc[k] != disc[k] else round(disc[k], 3))
                                for k in SCORED},
           "redundancy": red,
           "keep": [k for k, _, _ in keep],
           "drop": {k: w for k, w in drop}}
    (TABLES / "metrics6.json").write_text(json.dumps(out, indent=2, default=float),
                                          encoding="utf-8")
    print(f"\nwritten to {TABLES}/metrics6.json")


if __name__ == "__main__":
    main()
