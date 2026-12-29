"""Design-lever sweep for Hill Climb Racing.

    python scripts/hcr_probe.py --episodes 8

Runs the same machinery as the Flappy Bird probe -- `flappy.engagement` scores
the rollouts and `flappy.compare.sweep` standardises the index across builds --
because the Hill Climb wrapper emits the same per-step info keys. One engagement
module, two games.

Only the **physics** levers are swept here. The scripted driver does not read
reward, so it is blind to the economy levers (coin payout, the variable-ratio
schedule, the flip penalty) by construction, exactly as the Flappy Bird scripted
pass was blind to `death_penalty` and `step_reward`. Those need a trained agent.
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

from flappy.compare import render_table, write_table
from flappy.engagement import attribute, episode_metrics, population_index
from hcr.config import DEMO_SKILL, PRESETS
from hcr.drivers import scripted_run
from hcr.env import HillClimbEnv

TABLES = ROOT / "results" / "tables"

#: One lever at a time against the vanilla build. Every entry here is a
#: property of the upstream game, reachable on the Box2D world or on the
#: module constants it reads at build time.
PHYSICS_GRID: dict[str, list] = {
    "terrain_difficulty":    [-210, -180, -150, -120, -90],
    "gravity":               [7.0, 8.5, 10.0, 12.0, 14.0],
    # 250-900 was the wrong range: steady-state demand is about 12 N.m, so
    # every value in it was saturated and the lever read as dead. This span
    # runs from binding (5) to saturated (500) and shows where it stops
    # mattering.
    "motor_torque_rear":     [5, 15, 40, 120, 500],
    "suspension_frequency":  [2.0, 3.5, 5.0, 7.0, 9.0],
    "suspension_damping":    [0.05, 0.1, 0.2, 0.4],
    "wheel_friction":        [0.2, 0.35, 0.5, 0.8],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=8, help="runs scored per build")
    ap.add_argument("--style", default="balanced")
    ap.add_argument("--skill", default="demo_2", choices=sorted(DEMO_SKILL))
    ap.add_argument("--levers", nargs="*", help="restrict to these levers")
    args = ap.parse_args()

    grid = PHYSICS_GRID if not args.levers else {k: PHYSICS_GRID[k] for k in args.levers}
    base = PRESETS["vanilla"]
    noise = DEMO_SKILL[args.skill]
    n_builds = 1 + sum(len(v) for v in grid.values())
    print(f"Hill Climb Racing -- physics lever sweep\n"
          f"{len(grid)} levers / {n_builds} builds, {args.episodes} runs each, "
          f"'{args.style}' driver\n")

    # One env object, rebuilt per config: Box2D worlds are expensive to make.
    def play(cfg, episodes):
        env = HillClimbEnv(cfg, seed=400)
        out = []
        for k in range(episodes):
            env._seed = 400 + k
            env.rng = np.random.default_rng(400 + k)
            out.append(scripted_run(env, args.style,
                                    np.random.default_rng(5000 + k), noise=noise))
        env.close()
        return out

    rows = [{"lever": "baseline", "value": 0,
             **{k: round(v, 4) for k, v in episode_metrics(play(base, args.episodes)).items()}}]
    print(f"  {'baseline':<24} {'':>8} "
          f"score {rows[0]['mean_score']:>6.1f}  near-miss {rows[0]['near_miss_rate']:.2f}  "
          f"hazard {rows[0]['hazard_per_pipe']:.3f}")

    for lever, values in grid.items():
        for value in values:
            eps = play(base.variant(**{lever: value}), args.episodes)
            m = episode_metrics(eps)
            rows.append({"lever": lever, "value": value,
                         **{k: round(v, 4) for k, v in m.items()}})
            print(f"  {lever:<24} = {str(value):<6} "
                  f"score {m['mean_score']:>6.1f}  "
                  f"near-miss {m['near_miss_rate']:.2f}  "
                  f"hazard {m['hazard_per_pipe']:.3f}")

    rows = population_index(rows)
    att = [attribute(rows, lever) for lever in grid]
    att.sort(key=lambda r: -r.get("effect_size", 0.0))

    write_table(rows, TABLES / "hcr_lever_sweep.csv", index_name="lever")
    write_table(att, TABLES / "hcr_lever_attribution.csv", index_name="lever")

    print("\nLever attribution, ranked by how far it moves the index")
    print(render_table(att, ["lever", "effect_size", "best_value", "best_index",
                             "spearman_rho", "monotone", "interior_optimum"], width=16))
    print(f"\nwritten to {TABLES}/")
    print("\nPhysics levers only. The scripted driver ignores reward, so the "
          "economy levers\n(coin payout, variable-ratio schedule, flip penalty) "
          "need a trained agent.")


if __name__ == "__main__":
    main()
