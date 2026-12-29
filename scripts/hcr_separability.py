"""Can driving styles be told apart in Hill Climb Racing?

    python scripts/hcr_separability.py --runs 8

This is the question that decides whether the imitation half of the project is
worth continuing, and it is answered before any behavioural cloning is trained.

On Flappy Bird the answer was no: generic trajectory distances could not tell
which demonstrator an agent had copied even when copying was its only
objective, and the likely cause was the game -- a single viable line through
every gap, so all competent play looks the same. Hill Climb Racing gives the
driver throttle modulation, pitch control and airtime, so there should be more
than one way to get down the hill.

Two things are measured on exactly the same rollouts:

* **Purpose-built style features** -- airtime, pitch spread, throttle hold,
  near-flip rate and the rest (`hcr/style.py`).
* **The generic trajectory metrics** from the Flappy Bird work -- cosine,
  Euclidean, DTW and so on over raw state vectors (`flappy/similarity.py`).

If the style features separate and the generic metrics do not, the Flappy Bird
failure was the *measure*. If neither separates, it was the *game*, twice over.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from flappy import similarity as sim
from hcr.config import DEMO_SKILL, DRIVING_STYLES, PRESETS
from hcr.drivers import random_driver, scripted_run
from hcr.env import HillClimbEnv
from hcr.style import (FEATURES, confusion, separability, style_vector,
                       summarise)

TABLES = ROOT / "results" / "tables"


def collect(env, style: str, n_runs: int, noise: float | None, seed0: int):
    """One batch of runs for a style, each on its own terrain seed."""
    out = []
    for k in range(n_runs):
        env._seed = seed0 + k                    # a fresh hill per run
        env.rng = np.random.default_rng(seed0 + k)
        out.append(scripted_run(env, style, np.random.default_rng(9000 + seed0 + k),
                                noise=noise))
    return out


def random_runs(env, n_runs: int, seed0: int):
    out = []
    for k in range(n_runs):
        env._seed = seed0 + k
        env.rng = np.random.default_rng(seed0 + k)
        pol = random_driver(np.random.default_rng(7000 + k), p_gas=0.5)
        obs = env.reset()
        o_s, a_s, infos = [], [], []
        while not env.done and len(o_s) < 4000:
            a = pol(obs)
            o_s.append(obs)
            a_s.append(a)
            obs, _, _, info = env.step(a)
            infos.append(info)
        out.append({"obs": np.asarray(o_s, dtype=np.float32),
                    "actions": np.asarray(a_s, dtype=np.int64), "infos": infos})
    return out


def generic_separability(batches: dict[str, list[dict]], metric: str, cap: int = 600):
    """The Flappy Bird measure, applied to the same rollouts.

    Trajectories are truncated to a common length first: a competent driver runs
    far longer than a random one, and resampling different lengths onto a common
    time base biased the Flappy Bird scores by more than the effect being
    measured.
    """
    names = sorted(batches)
    traj = {n: [np.asarray(e["obs"])[:cap] for e in batches[n] if len(e["obs"]) >= 50]
            for n in names}
    within, between = [], []
    for n in names:
        t = traj[n]
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                within.append(sim.compare(t[i], t[j])[metric])
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for ta in traj[a]:
                for tb in traj[b]:
                    between.append(sim.compare(ta, tb)[metric])
    w, bt = float(np.mean(within)), float(np.mean(between))
    sd = float(np.std(within + between)) or 1.0
    return {"metric": metric, "within_style": round(w, 3),
            "between_style": round(bt, 3),
            "separation_d": round((w - bt) / sd, 3),   # similarity: within should be higher
            "n_within": len(within), "n_between": len(between)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=8, help="runs per style")
    ap.add_argument("--preset", default="vanilla", choices=sorted(PRESETS))
    ap.add_argument("--skill", default="demo_1", choices=sorted(DEMO_SKILL))
    args = ap.parse_args()

    env = HillClimbEnv(PRESETS[args.preset], seed=1)
    noise = DEMO_SKILL[args.skill]
    styles = sorted(DRIVING_STYLES)

    print(f"Hill Climb Racing -- style separability\n"
          f"{args.runs} runs per style on '{args.preset}', "
          f"mistiming rate {noise}\n")

    batches = {s: collect(env, s, args.runs, noise, seed0=200) for s in styles}
    batches_alt = {s: collect(env, s, args.runs, noise, seed0=600) for s in styles}
    rnd = random_runs(env, args.runs, seed0=200)
    env.close()

    # ---------------------------------------------------------- behaviour
    print("How each style actually drives")
    hdr = f"{'style':<10}{'distance':>10}{'gas':>8}{'airtime':>9}{'hold':>8}{'switch':>9}{'nearflip':>10}"
    print(hdr); print("-" * len(hdr))
    rows = []
    for s in styles + ["random"]:
        eps = rnd if s == "random" else batches[s]
        summ = summarise(eps)
        rows.append({"style": s, **{k: round(float(v), 4) for k, v in summ.items()
                                    if k != "vector" and k != "spread"}})
        print(f"{s:<10}{summ['mean_distance']:>10.1f}{summ['gas_fraction']:>8.2f}"
              f"{summ['airtime_ratio']:>9.2f}{summ['throttle_hold']:>8.2f}"
              f"{summ['action_switch_rate']:>9.2f}{summ['near_flip_rate']:>10.2f}")

    # ------------------------------------------------- purpose-built features
    groups = {s: [style_vector(e) for e in batches[s]] for s in styles}
    groups_all = {s: groups[s] + [style_vector(e) for e in batches_alt[s]] for s in styles}
    sep = separability(groups_all)
    names, mat, acc = confusion(groups_all)

    print("\nStyle features: within-style vs between-style distance")
    print(f"  within  {sep['within_style']:.3f}   between {sep['between_style']:.3f}"
          f"   ratio {sep['ratio']:.2f}   separation d {sep['separation_d']:+.2f}")
    print(f"\n  Leave-one-out nearest-centroid accuracy: {acc:.1%} "
          f"(chance {1/len(names):.1%})")
    print("  " + "".join(f"{'':<11}" if i == 0 else "" for i in [0])
          + "predicted ->  " + "  ".join(f"{n:>9}" for n in names))
    for i, n in enumerate(names):
        print(f"  actual {n:<10}" + "  ".join(f"{v:>9d}" for v in mat[i]))

    # ------------------------------------------- the Flappy Bird measures
    print("\nThe generic trajectory metrics, on the same rollouts")
    generic = [generic_separability(batches_all := {s: batches[s] + batches_alt[s]
                                                   for s in styles}, m)
               for m in ("cosine_similarity", "dice_coefficient", "pearson_corr",
                         "euclidean_distance")]
    print(f"  {'metric':<22}{'within':>10}{'between':>10}{'separation d':>15}")
    print("  " + "-" * 55)
    for g in generic:
        print(f"  {g['metric']:<22}{g['within_style']:>10.2f}"
              f"{g['between_style']:>10.2f}{g['separation_d']:>15.2f}")

    TABLES.mkdir(parents=True, exist_ok=True)
    out = {"runs_per_style": args.runs, "preset": args.preset, "skill": args.skill,
           "behaviour": rows, "style_features": sep,
           "classification": {"accuracy": round(acc, 4), "labels": names,
                              "confusion": mat.tolist()},
           "generic_metrics": generic,
           "feature_names": FEATURES}
    (TABLES / "hcr_separability.json").write_text(json.dumps(out, indent=2))
    print(f"\nwritten to {TABLES / 'hcr_separability.json'}")


if __name__ == "__main__":
    main()
