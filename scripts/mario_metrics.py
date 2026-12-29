"""The full metric suite on Super Mario Bros.

    python scripts/mario_metrics.py --episodes 40

Four families, run on one set of rollouts per condition:

  1. The Pedersen-Togelius-Yannakakis gameplay features, and their frustration
     model -- the only one of their three whose inputs we can all measure, and
     the most accurate of the three at 88.66%.
  2. Their controllable level features, measured from the tile map rather than
     generated: gap count, mean gap width, gap-placement entropy.
  3. The six candidate retention metrics scored on the other two games, so the
     keep/drop verdict can be compared across a third.
  4. The spatial hazard curve lambda(x) -- deaths per unit distance. Frustration
     in this literature attaches to repeated deaths in a narrow window, which a
     scalar death rate cannot express.

Conditions are the pinned power-up states, because that is the one intervention
this ROM allows and the one the risk result rests on.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.algos import ActorCritic, TrainerConfig
from flappy.metrics6 import (SCORED, all_six, cache_entropy,
                             discriminability, redundancy, verdict)
from mario.config import POWERUPS, PRESETS
from mario.env import OBS_DIM, MarioEnv
from mario.features import (frustration_index, gameplay_features,
                            level_geometry, level_structure)
from mario.rollout import rollout

TABLES = Path("results/tables")


def hazard_by_x(episodes: list[dict], bin_px: int = 128, max_x: int = 3200) -> dict:
    """lambda(x): P(die in this bin | reached this bin).

    The scalar death rate says a build is lethal; this says *where*. A spike
    confined to one or two bins is the spatial death cluster the player-
    experience literature ties to frustration, and it is invisible in an
    average.
    """
    reach, die = {}, {}
    for ep in episodes:
        infos = ep["infos"]
        if not infos:
            continue
        xs = [int(i.get("x_pos", 0)) for i in infos]
        far = max(xs)
        died = bool(infos[-1].get("died"))
        death_x = xs[-1] if died else None
        for b in range(0, min(far, max_x) + 1, bin_px):
            reach[b] = reach.get(b, 0) + 1
        if death_x is not None:
            b = (min(death_x, max_x) // bin_px) * bin_px
            die[b] = die.get(b, 0) + 1
    bins = sorted(reach)
    curve = [{"x": b, "reached": reach[b], "died": die.get(b, 0),
              "hazard": round(die.get(b, 0) / reach[b], 4)}
             for b in bins if reach[b] >= 5]
    if not curve:
        return {"curve": [], "peak_x": None, "peak_hazard": 0.0,
                "concentration": 0.0}
    haz = np.asarray([c["hazard"] for c in curve], dtype=float)
    peak = int(np.argmax(haz))
    tot = haz.sum()
    return {"curve": curve, "peak_x": curve[peak]["x"],
            "peak_hazard": float(haz[peak]),
            # Share of all hazard carried by the worst two bins: how clustered
            # the dying is, rather than how much of it there is.
            "concentration": float(np.sort(haz)[-2:].sum() / tot) if tot > 0 else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/runs/mario-ppo")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--boot", type=int, default=10)
    ap.add_argument("--base", default="vanilla", choices=sorted(PRESETS))
    # The six metrics are a between-build comparison and three power-up states
    # are too few rows to score them -- every correlation came back at 1.00.
    # Pedersen et al. varied levels, which is also where the gap geometry
    # genuinely differs, so levels are the conditions here. All overworld
    # stages: the floor-row assumption behind gap detection does not hold for
    # underground or athletic stages.
    ap.add_argument("--levels", nargs="+",
                    default=["1-1", "2-1", "3-1", "4-1", "5-1", "6-1"])
    ap.add_argument("--powerup", default="super", choices=sorted(POWERUPS))
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args()

    base = PRESETS[args.base].variant(max_steps=args.max_steps)
    probe = MarioEnv(base)
    action_list, n_act = probe.actions, len(probe.actions)
    probe.close()

    policy = ActorCritic(TrainerConfig(hidden_units=128, num_layers=2),
                         obs_dim=OBS_DIM, n_actions=n_act)
    policy.load_state_dict(torch.load(Path(args.run) / "policy.pt",
                                      map_location="cpu"))
    policy.eval()

    rows, boots, eps_by, haz_by, geom_by = {}, {}, {}, {}, {}
    rng = np.random.default_rng(args.seed)
    print(f"{Path(args.run).name} on {base.env_id()}, "
          f"{args.episodes} eps each\n")

    for name in args.levels:
        w, st = name.split("-")
        game = base.variant(world=int(w), stage=int(st),
                            forced_powerup=POWERUPS[args.powerup])
        eps, stats, maps = rollout(policy, game, episodes=args.episodes,
                                   seed=args.seed, with_geometry=True)
        geom = {**level_geometry(maps["floor"]),
                **level_structure(maps["tiles"], maps["enemies"])}
        eps_by[name] = eps
        geom_by[name] = geom
        gp = gameplay_features(eps, geometry=geom, action_list=action_list)
        # Pass the policy, not None: policy entropy was the best-separating
        # metric of the six on Flappy Bird, and leaving it out would make the
        # cross-game comparison the one thing it cannot be. `cache_entropy`
        # stores per-frame entropy once so the bootstrap does not re-run the
        # network on every resample.
        cache_entropy(policy, eps, norm=None)
        six = all_six(eps, policy=policy, rng=np.random.default_rng(0),
                      n_actions=n_act)
        rows[name] = {**gp, **six,
                      "mean_x": float(np.mean([s["x_pos"] for s in stats])),
                      "death_rate": float(np.mean([s["died"] for s in stats]))}
        draws = {k: [] for k in SCORED}
        for _ in range(args.boot):
            pick = [eps[i] for i in rng.integers(0, len(eps), len(eps))]
            m = all_six(pick, policy=policy, rng=np.random.default_rng(0),
                        n_actions=n_act)
            for k in SCORED:
                v = m.get(k, np.nan)
                draws[k].append(float(v) if v == v else np.nan)
        boots[name] = {k: (float(np.nanstd(v)) if np.isfinite(v).any()
                           else float("nan")) for k, v in draws.items()}
        haz_by[name] = hazard_by_x(eps)
        print(f"  {name:<6} x {rows[name]['mean_x']:>6.0f}  deaths "
              f"{rows[name]['death_rate']:.2f}  gaps found {geom['G']}  "
              f"ts {gp['ts']:.3f}  dj {gp['dj']:.2f}", flush=True)

    names = list(args.levels)

    print("\n" + "=" * 78)
    print("LEVEL GEOMETRY, measured from the tile map (their controllable features)")
    print("=" * 78)
    print(f"{'level':<8}{'G':>5}{'width':>8}{'Hg':>7}{'linear':>8}{'density':>9}"
          f"{'leniency':>10}{'en.share':>9}{'en.compr':>10}{'cols':>6}")
    print("-" * 82)
    for n in names:
        g = geom_by[n]
        print(f"{n:<8}{g['G']:>5}{g['gap_width_mean']:>8.2f}{g['Hg']:>7.3f}"
              f"{g['linearity']:>8.3f}{g['density']:>9.3f}{g['leniency']:>10.3f}"
              f"{g['enemy_col_share']:>9.3f}{g['enemy_compression']:>10.3f}"
              f"{g['columns']:>6}")

    print("\n" + "=" * 78)
    print("PEDERSEN ET AL. GAMEPLAY FEATURES")
    print("=" * 78)
    cols = ["ts", "tr", "tj", "tL", "tR", "tp", "tll", "J", "dg", "do", "dj",
            "Jd", "nm", "nr", "C"]
    print(f"{'level':<8}" + "".join(f"{c:>8}" for c in cols))
    print("-" * (8 + 8 * len(cols)))
    for n in names:
        print(f"{n:<8}" + "".join(f"{rows[n][c]:>8.3f}" for c in cols))

    scored = frustration_index([{"state": n, **rows[n]} for n in names])
    print("\nfrustration index (their 88.66% model: ts+, tll-, Jd-, dj+)")
    print(f"{'state':<8}{'ts':>8}{'tll':>8}{'Jd':>9}{'dj':>8}{'index':>9}")
    print("-" * 50)
    for r in sorted(scored, key=lambda r: -r["frustration_index"]):
        print(f"{r['state']:<8}{r['ts']:>8.3f}{r['tll']:>8.3f}{r['Jd']:>9.2f}"
              f"{r['dj']:>8.2f}{r['frustration_index']:>+9.3f}")

    print("\n" + "=" * 78)
    print("SPATIAL HAZARD lambda(x), 128px bins")
    print("=" * 78)
    for n in names:
        h = haz_by[n]
        print(f"\n  {n}:  peak at x={h['peak_x']} (hazard {h['peak_hazard']:.3f}), "
              f"top-2 bins carry {h['concentration']:.0%} of all hazard")
        top = sorted(h["curve"], key=lambda c: -c["hazard"])[:5]
        for c in top:
            print(f"    x {c['x']:>5}  reached {c['reached']:>3}  "
                  f"died {c['died']:>3}  hazard {c['hazard']:.3f}")

    disc = discriminability(rows, boots, names)
    red = redundancy(rows, names)
    keep, drop = verdict(disc, red)
    print("\n" + "=" * 78)
    print("THE SIX METRICS, scored on Mario")
    print("=" * 78)
    print(f"{'metric':<22}{'discrim':>9}{'r vs disp':>11}  verdict")
    print("-" * 56)
    kept = {k for k, _, _ in keep}
    for k in SCORED:
        d = disc.get(k, float("nan"))
        r = red.get(k, {})
        tag = "keep" if k in kept else dict(drop).get(k, "drop")
        ds = "--" if d != d else f"{d:.2f}"
        print(f"{k:<22}{ds:>9}{r.get('r_score_cv', 0.0):>+11.3f}  {tag}")

    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "mario_metrics.json").write_text(json.dumps(
        {"run": args.run, "level": base.env_id(), "episodes": args.episodes,
         "rows": rows, "geometry": geom_by, "hazard": haz_by,
         "frustration": {r["state"]: r["frustration_index"] for r in scored},
         "discriminability": {k: (None if disc[k] != disc[k] else disc[k])
                              for k in SCORED},
         "redundancy": red, "keep": sorted(kept),
         "drop": {k: v for k, v in drop}},
        indent=2, default=float), encoding="utf-8")
    print(f"\nwritten to {TABLES}/mario_metrics.json")


if __name__ == "__main__":
    main()
