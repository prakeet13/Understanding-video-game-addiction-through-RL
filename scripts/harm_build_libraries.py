"""Run libraries for Flappy Bird and Hill Climb Racing, in the Mario schema.

    python scripts/harm_build_libraries.py --runs 60

So that the same synthetic players can play three games, each game needs what
`scripts/mario_build_run_library.py` gives Mario: many real attempts per
(style, skill) cell, summarised as distance or score, death, duration, near
misses and reward opportunities. Both games already have scripted players with
three styles and the paper's two skill levels, so no training is needed.

  flappy  styles low / mid / high lane; skill = reaction noise 0.04, 0.22
          score = pipes passed; near-miss frame = inside a gap with <= 10 px
          to a lethal edge; opportunity = a pipe passed
  hcr     styles cautious / balanced / reckless; skill = noise 0.02, 0.14
          fuel on, so a run ends in a crash or an empty tank
          score = metres driven; near-miss frame = pitch beyond 25 degrees;
          opportunity = a coin collected
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def flappy_cells(runs: int, seed: int):
    from flappy.config import DEMO_SKILL, PLAY_STYLES, GameConfig
    from flappy.demos import style_policy
    from flappy.env import FlappyBirdEnv
    cfg = GameConfig()
    skills = [DEMO_SKILL["demo_1"], DEMO_SKILL["demo_2"]]
    cells = []
    for si, (name, style) in enumerate(PLAY_STYLES.items()):
        for ki, noise in enumerate(skills):
            rng = np.random.default_rng(seed + 10 * si + ki)
            env = FlappyBirdEnv(cfg, seed=seed + 10 * si + ki)
            pol = style_policy(style, rng, cfg, noise_override=noise)
            out = []
            for r in range(runs):
                obs = env.reset(seed=seed + 1000 * (10 * si + ki) + r)
                near = opps = 0
                info = None
                while not env.done and env.t < 6000:
                    obs, _, _, info = env.step(pol(obs))
                    near += bool(info.in_gap and info.margin <= 10.0)
                    opps += bool(info.scored)
                out.append({"x": int(env.score), "died": bool(info.died) if info else True,
                            "flag": False, "frames": int(env.t), "near_miss_frames": int(near),
                            "opportunities": int(opps)})
            cells.append({"level": "std", "powerup": "std", "style": name,
                          "skill": float(noise), "runs": out})
            print(f"  flappy {name:<5} noise {noise:.2f}  score {np.mean([o['x'] for o in out]):5.1f}"
                  f"  seconds {np.mean([o['frames'] for o in out]) / 60:5.1f}", flush=True)
    return cells, skills, list(PLAY_STYLES)


def hcr_cells(runs: int, seed: int):
    from hcr.config import DEMO_SKILL, DRIVING_STYLES, HCRConfig
    from hcr.drivers import scripted_run
    from hcr.env import HillClimbEnv
    skills = [DEMO_SKILL["demo_1"], DEMO_SKILL["demo_2"]]
    # Fuel on: a run ends in a crash or an empty tank, as in the real game.
    # With no fuel the scripted drivers almost never crash, so no attempt
    # would ever end in failure and "dying near your best" could not exist.
    env = HillClimbEnv(HCRConfig(fuel_burn_rate=0.0006), seed=seed)
    cells = []
    for si, name in enumerate(DRIVING_STYLES):
        for ki, noise in enumerate(skills):
            rng = np.random.default_rng(seed + 10 * si + ki)
            out = []
            for r in range(runs):
                env.reset(seed=seed + 1000 * (10 * si + ki) + r)
                tr = scripted_run(env, name, rng, noise=noise, max_steps=6000)
                infos = tr["infos"]
                out.append({"x": round(float(env.distance), 2),
                            "died": bool(infos[-1].get("died") or infos[-1].get("out_of_fuel")) if infos else True,
                            "flag": False, "frames": len(infos),
                            "near_miss_frames": int(sum(bool(i.get("near_miss")) for i in infos)),
                            "opportunities": int(sum(bool(i.get("scored")) for i in infos))})
            cells.append({"level": "std", "powerup": "std", "style": name,
                          "skill": float(noise), "runs": out})
            print(f"  hcr {name:<9} noise {noise:.2f}  metres {np.mean([o['x'] for o in out]):6.1f}"
                  f"  seconds {np.mean([o['frames'] for o in out]) / 60:5.1f}"
                  f"  crashed {np.mean([o['died'] for o in out]):.0%}", flush=True)
    env.close()
    return cells, skills, list(DRIVING_STYLES)


def write(name, cells, skills, styles, overhead):
    xs = [r["x"] for c in cells for r in c["runs"]]
    d = {"levels": ["std"], "powerups": ["std"], "styles": styles, "skills": skills,
         "level_length": {"std": float(max(np.percentile(xs, 99), 1.0))},
         "steps_per_s": 60.0, "overhead_s": overhead, "cells": cells}
    out = Path(f"results/tables/{name}_run_library.json")
    out.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"written {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=303)
    ap.add_argument("--games", default="flappy,hcr")
    args = ap.parse_args()
    t0 = time.time()
    if "flappy" in args.games:
        write("flappy", *flappy_cells(args.runs, args.seed), overhead=1.0)
    if "hcr" in args.games:
        write("hcr", *hcr_cells(args.runs, args.seed), overhead=2.0)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
