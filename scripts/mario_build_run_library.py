"""Build the run library that synthetic users draw their gameplay from.

    python scripts/mario_build_run_library.py --runs 20

A synthetic user has two halves. The *gameplay* half -- how far a run gets,
whether it ends in a pit, how many near misses it contains -- is real: it comes
from a trained policy playing the actual ROM in the emulator. The *decision*
half -- whether to play again, how quickly -- is the user model in
`mario.users`, and is an assumption.

Simulating a population of users over many sessions by running the emulator
for every single run would take hours per experiment. The gameplay half does
not depend on the user's decisions, only on the game settings and on who is
playing, so it is sampled once here and stored, and the session simulator draws
runs from it. Every number about gameplay in the user study therefore comes
from the emulator; only the choices between runs are simulated.

Cells are (level, starting power-up, play style, skill):
  level      1-1, 2-1, 4-1        -- the difficulty lever this ROM allows
  power-up   small, super          -- one free hit per life when super
  style      standard, cautious, collector
             -- the three trained policies that actually separate
                behaviourally; hunter and speedrunner collapse onto the
                standard policy, so they would add nothing
  skill      0.0, 0.2              -- probability of a random action per step
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.algos import ActorCritic, TrainerConfig
from mario.config import PRESETS
from mario.env import OBS_DIM, MarioEnv

TABLES = Path("results/tables")

STYLES = {"standard": "results/runs/mario-ppo",
          "cautious": "results/runs/mario-cautious",
          "collector": "results/runs/mario-collector"}
LEVELS = ["1-1", "2-1", "4-1"]
POWERUPS = {"small": 0, "super": 1}
SKILLS = [0.0, 0.2]


def load_policy(run_dir: str, n_act: int):
    pol = ActorCritic(TrainerConfig(hidden_units=128, num_layers=2),
                      obs_dim=OBS_DIM, n_actions=n_act)
    pol.load_state_dict(torch.load(Path(run_dir) / "policy.pt",
                                   map_location="cpu"))
    pol.eval()
    return pol


def play_run(env: MarioEnv, policy, eps: float, rng, seed: int) -> dict:
    """One life, summarised into the features the user model reads."""
    o = env.reset(seed=seed)
    near = 0
    min_margin = 999.0
    opportunities = 0
    coins0 = None
    info = env.last_info
    while not env.done:
        if rng.random() < eps:
            a = int(rng.integers(0, env.n_actions))
        else:
            with torch.no_grad():
                a, _, _ = policy.act_sample(o)
        o, _, _, info = env.step(int(a))
        if coins0 is None:
            coins0 = int(info.get("coins", 0))
        m = float(info.get("margin", 999.0))
        if m < 999.0:
            min_margin = min(min_margin, m)
            if m <= env.cfg.near_enemy_px:
                near += 1
        if info.get("scored"):
            opportunities += 1
    return {
        "x": int(env.x_pos),
        "died": bool(info.get("died")),
        "gap_death": bool(info.get("gap_death")),
        "flag": bool(info.get("flag_get")),
        "frames": int(env.t),
        "near_miss_frames": int(near),
        "min_margin": round(float(min_margin), 2),
        "coins": int(info.get("coins", 0)) - int(coins0 or 0),
        "opportunities": int(opportunities),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20, help="runs per cell")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--out", default="results/tables/mario_run_library.json")
    args = ap.parse_args()

    probe = MarioEnv(PRESETS["vanilla"])
    n_act = len(probe.actions)
    probe.close()
    policies = {k: load_policy(v, n_act) for k, v in STYLES.items()}

    cells = []
    t0 = time.time()
    total = len(LEVELS) * len(POWERUPS) * len(STYLES) * len(SKILLS)
    k = 0
    for level in LEVELS:
        w, st = (int(v) for v in level.split("-"))
        for pu_name, pu in POWERUPS.items():
            cfg = PRESETS["vanilla"].variant(
                world=w, stage=st, max_steps=args.max_steps,
                forced_powerup=pu if pu else None, powerup_once=True)
            env = MarioEnv(cfg, seed=args.seed)
            for style, pol in policies.items():
                for eps in SKILLS:
                    k += 1
                    rng = np.random.default_rng(args.seed + 7 * k)
                    runs = [play_run(env, pol, eps, rng, args.seed + 1000 * k + r)
                            for r in range(args.runs)]
                    cells.append({"level": level, "powerup": pu_name,
                                  "style": style, "skill": eps, "runs": runs})
                    xs = [r["x"] for r in runs]
                    print(f"  [{k:>2}/{total}] {level} {pu_name:<5} {style:<9} "
                          f"eps={eps:.1f}  x {np.mean(xs):>6.0f}  "
                          f"deaths {np.mean([r['died'] for r in runs]):.2f}  "
                          f"near-miss {np.mean([r['near_miss_frames'] for r in runs]):>5.1f}"
                          f"  ({time.time() - t0:.0f}s)", flush=True)
            env.close()

    # Level length for progress normalisation: the 99th percentile of reach
    # across every run on that level. Data-driven, because the ROM's flag
    # position is not exposed and is rarely reached by these agents anyway.
    lengths = {}
    for level in LEVELS:
        xs = [r["x"] for c in cells if c["level"] == level for r in c["runs"]]
        lengths[level] = float(max(np.percentile(xs, 99), 1.0))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"levels": LEVELS, "powerups": list(POWERUPS),
                               "styles": list(STYLES), "skills": SKILLS,
                               "level_length": lengths,
                               "max_steps": args.max_steps,
                               "cells": cells}, indent=1), encoding="utf-8")
    print(f"\n{len(cells)} cells x {args.runs} runs written to {out}")


if __name__ == "__main__":
    main()
