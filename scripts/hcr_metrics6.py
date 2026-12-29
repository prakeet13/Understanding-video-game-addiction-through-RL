"""The six retention metrics, run on Hill Climb Racing.

    python scripts/hcr_metrics6.py --episodes 30

The point of running them on a second game is to separate a property of the
metric from a property of Flappy Bird. A metric that discriminates builds in
one game and collapses in the other is measuring something about that game's
geometry, not about engagement.

Three things differ from the Flappy Bird pass and are worth stating plainly:

  * There is no trained Hill Climb brain, and the scripted drivers are
    deterministic, so policy entropy (metric 6) has nothing to read. The
    behavioural entropy of the realised action stream stands in, which is the
    form that would also apply to a human player.
  * Hill Climb has three actions to Flappy Bird's two, so both entropies are
    normalised by log2(n_actions) and land on a common 0-1 scale.
  * The lethal boundary is an angle, not a gap, so `margin` is degrees of
    pitch in hand rather than pixels of clearance. `margin_frac` makes the two
    comparable.

A fixed driving style plays every build, so a difference between rows is a
property of the build.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.metrics6 import (SCORED, all_six, discriminability, redundancy,
                             verdict)
from hcr.config import DEMO_SKILL, PRESETS
from hcr.drivers import scripted_run
from hcr.env import HillClimbEnv, N_ACTIONS

TABLES = Path("results/tables")

#: Builds spanning the three things the index cares about: how hard the
#: terrain is, whether fuel bites, and what the payout schedule looks like.
def build_set() -> dict:
    v = PRESETS["vanilla"]
    return {
        "flat (dull)":     PRESETS["flat"],
        "vanilla":         v,
        "maxed":           PRESETS["maxed"],
        "terrain -90":     v.variant(terrain_difficulty=-90.0),
        "terrain -210":    v.variant(terrain_difficulty=-210.0),
        "no fuel":         v.variant(fuel_burn_rate=0.0),
        "vr_mult=4":       v.variant(payout_schedule="variable_ratio",
                                     vr_multiplier=4.0, vr_probability=0.3),
    }


def play(cfg, episodes: int, style: str, noise: float, seed: int = 400,
         max_steps: int = 6000):
    """One Box2D world, rebuilt per config -- they are expensive to create."""
    env = HillClimbEnv(cfg, seed=seed)
    out = []
    for k in range(episodes):
        env._seed = seed + k
        env.rng = np.random.default_rng(seed + k)
        ep = scripted_run(env, style, np.random.default_rng(5000 + k),
                          noise=noise, max_steps=max_steps)
        # Policy entropy is unavailable here (no trained brain), so nothing
        # downstream reads `obs`. At 3000 steps x 20 runs x 7 builds the
        # per-step info dicts alone are the memory ceiling, and an earlier
        # attempt at a 6000-step cap died partway through the sweep without
        # raising -- dropping what is not read keeps the headroom.
        ep["obs"] = np.zeros((0, 0), dtype=np.float32)
        out.append(ep)
    env.close()
    return out


def bootstrap(eps: list[dict], b: int, rng) -> dict:
    draws = {k: [] for k in SCORED}
    n = len(eps)
    for _ in range(b):
        pick = [eps[i] for i in rng.integers(0, n, n)]
        m = all_six(pick, policy=None, rng=np.random.default_rng(0),
                    n_actions=N_ACTIONS)
        for k in SCORED:
            v = m.get(k, np.nan)
            draws[k].append(float(v) if v == v else np.nan)
    return {k: float(np.nanstd(v)) if np.isfinite(v).any() else float("nan")
            for k, v in draws.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--boot", type=int, default=12)
    ap.add_argument("--style", default="balanced")
    ap.add_argument("--skill", default="demo_1", choices=sorted(DEMO_SKILL))
    ap.add_argument("--seed", type=int, default=400)
    ap.add_argument("--max-steps", type=int, default=3000,
                    help="per-run truncation; on easy terrain a competent driver never flips, so this is what ends the run and censors the score")
    args = ap.parse_args()

    builds = build_set()
    noise = DEMO_SKILL[args.skill]
    rng = np.random.default_rng(args.seed)

    print(f"Hill Climb Racing -- six retention metrics\n"
          f"{len(builds)} builds x {args.episodes} runs, "
          f"'{args.style}' driver, {N_ACTIONS} actions\n")

    rows, boots = {}, {}
    for name, cfg in builds.items():
        eps = play(cfg, args.episodes, args.style, noise, seed=args.seed,
                   max_steps=args.max_steps)
        rows[name] = all_six(eps, policy=None, rng=np.random.default_rng(0),
                             n_actions=N_ACTIONS)
        boots[name] = bootstrap(eps, args.boot, rng)
        r = rows[name]
        del eps
        gc.collect()
        print(f"  {name:<16} coins {r['mean_score']:>6.1f}  "
              f"churn {r['churn_games']:>5.1f}  "
              f"clutch {r['clutch_frac']:.3f}  "
              f"behav {r['behav_bits']:.3f}  "
              f"censored {r['censored_share']:.2f}", flush=True)

    names = list(builds)

    print("\n" + "=" * 86)
    print("THE SIX METRICS -- HILL CLIMB RACING")
    print("=" * 86)
    hdr = ["churn_games", "tail_ratio", "cv_payout", "clutch_frac",
           "hazard_flatness", "behav_bits", "censored_share"]
    print(f"{'build':<16}" + "".join(f"{h[:11]:>13}" for h in hdr))
    print("-" * (16 + 13 * len(hdr)))
    for n in names:
        print(f"{n:<16}" + "".join(f"{rows[n][h]:>13.3f}" for h in hdr))

    print("\nchurn: which arm fired")
    print(f"{'build':<16} {'games':>7} {'frustr':>8} {'bored':>7} | "
          f"{'absvar games':>13} {'absvar bored':>13}")
    print("-" * 70)
    for n in names:
        r = rows[n]
        print(f"{n:<16} {r['churn_games']:>7.1f} {r['churn_frustration']:>8.2f} "
              f"{r['churn_boredom']:>7.2f} | {r['churn_games_absvar']:>13.1f} "
              f"{r['churn_boredom_absvar']:>13.2f}")

    print("\nhazard lambda(t), first 8 coins")
    print(f"{'build':<16} {'support':>8}  curve")
    print("-" * 78)
    for n in names:
        print(f"{n:<16} {rows[n]['hazard_support']:>8}  "
              + " ".join(f"{x:.3f}" for x in rows[n]["hazard_curve"][:8]))

    disc = discriminability(rows, boots, names)
    red = redundancy(rows, names)
    keep, drop = verdict(disc, red)

    print("\n" + "=" * 78)
    print("TEST 1 -- DISCRIMINABILITY  (between-build spread / bootstrap spread)")
    print("=" * 78)
    print(f"{'metric':<20} {'ratio':>8}  verdict")
    print("-" * 50)
    for k in SCORED:
        d = disc[k]
        if d != d:
            print(f"{k:<20} {'--':>8}  not computable")
        else:
            v = "separates" if d >= 2 else ("marginal" if d >= 1
                                            else "cannot separate")
            print(f"{k:<20} {d:>8.2f}  {v}")

    print("\n" + "=" * 78)
    print("TEST 2 -- REDUNDANCY")
    print("=" * 78)
    print(f"{'metric':<20} {'r vs score_cv':>14} {'worst |r|':>11}  with")
    print("-" * 62)
    for k in SCORED:
        r = red[k]
        print(f"{k:<20} {r['r_score_cv']:>+14.3f} {r['worst_r']:>11.3f}  "
              f"{r['partner']}")

    print("\n" + "=" * 78)
    print("VERDICT -- HILL CLIMB RACING")
    print("=" * 78)
    print("\nkeep:")
    for k, d, rcv in keep:
        print(f"  {k:<20} discriminability {d:>6.2f}   r vs dispersion {rcv:>+.2f}")
    print("\ndrop:")
    for k, why in drop:
        print(f"  {k:<20} {why}")

    TABLES.mkdir(parents=True, exist_ok=True)
    out = {"game": "hill_climb_racing", "episodes": args.episodes,
           "style": args.style, "builds": names,
           "rows": rows, "bootstrap_sd": boots,
           "discriminability": {k: (None if disc[k] != disc[k] else round(disc[k], 3))
                                for k in SCORED},
           "redundancy": red,
           "keep": [k for k, _, _ in keep],
           "drop": {k: w for k, w in drop}}
    (TABLES / "hcr_metrics6.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nwritten to {TABLES}/hcr_metrics6.json")


if __name__ == "__main__":
    main()
