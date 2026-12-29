"""Replay our Mario agents with every button press logged, for the human comparison.

    python scripts/pinto_agents.py --runs 12

The run library keeps one summary per life. Comparing against a human needs
what happens inside the life too: which buttons are held, how fast Mario moves,
where he is when he dies. This plays each agent style at both skill levels on
the three library levels and records, per agent step (4 frames):

  buttons held      the NES buttons behind the agent's action (SIMPLE_MOVEMENT)
  x, y              Mario's position from RAM
  margin            distance to the nearest drawn enemy, as the env defines it

Output: results/tables/pinto_agent_runs.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mario.config import PRESETS
from mario.env import MarioEnv
from mario_build_run_library import STYLES, load_policy

LEVELS = ["1-1", "2-1", "4-1"]
SKILLS = [0.0, 0.2]


def play(env, pol, eps, rng, seed):
    o = env.reset(seed=seed)
    steps = []
    info = env.last_info
    while not env.done:
        if rng.random() < eps:
            a = int(rng.integers(0, env.n_actions))
        else:
            with torch.no_grad():
                a, _, _ = pol.act_sample(o)
        o, _, _, info = env.step(int(a))
        mx, my = env._mario_xy()
        steps.append([int(a), mx, my, round(float(info.get("margin", 999.0)), 1)])
    return {"steps": steps, "x": int(env.x_pos), "died": bool(info.get("died")),
            "gap_death": bool(info.get("gap_death")), "flag": bool(info.get("flag_get")),
            "frames": int(env.t) * env.cfg.frame_skip}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=515)
    args = ap.parse_args()
    probe = MarioEnv(PRESETS["vanilla"])
    actions = [list(a) for a in probe.actions]
    n_act = probe.n_actions
    probe.close()
    pols = {k: load_policy(v, n_act) for k, v in STYLES.items()}
    out = {"actions": actions, "frame_skip": 4, "cells": []}
    t0 = time.time()
    for level in LEVELS:
        w, s = (int(v) for v in level.split("-"))
        env = MarioEnv(PRESETS["vanilla"].variant(world=w, stage=s, max_steps=args.max_steps),
                       seed=args.seed)
        for style, pol in pols.items():
            for eps in SKILLS:
                rng = np.random.default_rng([args.seed, zlib.crc32(f"{level}{style}{eps}".encode())])
                runs = [play(env, pol, eps, rng, args.seed + r) for r in range(args.runs)]
                out["cells"].append({"level": level, "style": style, "skill": eps, "runs": runs})
                print(f"  {level} {style:<9} eps {eps:.1f}  x {np.mean([r['x'] for r in runs]):6.0f}"
                      f"  died {np.mean([r['died'] for r in runs]):.0%}  ({time.time() - t0:.0f}s)",
                      flush=True)
        env.close()
    Path("results/tables/pinto_agent_runs.json").write_text(json.dumps(out), encoding="utf-8")
    print("written results/tables/pinto_agent_runs.json")


if __name__ == "__main__":
    main()
