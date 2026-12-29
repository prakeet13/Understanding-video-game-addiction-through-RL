"""Curiosity on Pathak's own domain: Super Mario Bros with no score signal.

    python scripts/mario_curiosity.py --steps 100000

Pathak et al. report that an agent given no extrinsic reward still learned to
run right and clear obstacles in Super Mario Bros, because unexplored level was
the least predictable thing available. Tested on Flappy Bird the curiosity-only
arm failed to learn, and the diagnosis was that dying is the most surprising
event in that game -- masking terminal transitions doubled its survival. Mario
is the game the original claim was made about, so it is the fair test.

Progress here is x-position, not a score: the level is a corridor and distance
is what the agent is or is not learning to cover.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.algos import TrainerConfig
from flappy.metrics6 import empirical_action_entropy
from flappy.trainer import Trainer
from mario.config import PRESETS
from mario.env import OBS_DIM, MarioEnv
from mario.rollout import rollout

TABLES = Path("results/tables")

ARMS = {
    "extrinsic": {"strength": 1.0, "curiosity": {}},
    "curiosity": {"strength": 0.0,
                  "curiosity": {"strength": 0.05, "learning_rate": 1e-3,
                                "feature_dim": 32, "beta": 0.2,
                                "mask_terminal": True}},
    "both": {"strength": 1.0,
             "curiosity": {"strength": 0.05, "learning_rate": 1e-3,
                           "feature_dim": 32, "beta": 0.2,
                           "mask_terminal": True}},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["extrinsic", "curiosity"])
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    game = PRESETS["vanilla"].variant(max_steps=args.max_steps)
    n_act = len(MarioEnv(game).actions)
    out = {}
    for arm in args.arms:
        spec = ARMS[arm]
        cfg = TrainerConfig(trainer_type="ppo", batch_size=256, buffer_size=4096,
                            learning_rate=3e-4, epsilon=0.2, lambd=0.95,
                            num_epoch=4, hidden_units=128, num_layers=2,
                            gamma=0.99, normalize=False,
                            strength=spec["strength"],
                            curiosity=spec["curiosity"],
                            max_steps=args.steps,
                            summary_freq=args.steps + 1, seed=args.seed)
        print(f"\n=== {arm}: extrinsic {cfg.strength}, curiosity "
              f"{(cfg.curiosity or {}).get('strength', 0.0)}", flush=True)
        tr = Trainer(cfg, game=game, run_dir=Path(f"results/runs/mario-{arm}"),
                     env_factory=lambda g, seed: MarioEnv(g, seed=seed),
                     obs_dim=OBS_DIM, n_actions=n_act)
        tr.train(verbose=False)
        eps, stats = rollout(tr.policy, game, episodes=args.episodes,
                             seed=args.seed, norm=tr.norm)
        xs = [s["x_pos"] for s in stats]
        beh = empirical_action_entropy(eps, n_actions=n_act)
        frames = float(np.mean([s["frames"] for s in stats]))
        row = {"mean_x": float(np.mean(xs)), "max_x": int(np.max(xs)),
               # Distance alone flatters an agent that simply survives longer:
               # a curiosity arm can dwell for the whole episode and still
               # accumulate ground. Progress per frame is the comparable figure.
               "px_per_frame": float(np.mean(xs)) / max(frames, 1e-9),
               "mean_frames": float(np.mean([s["frames"] for s in stats])),
               "death_rate": float(np.mean([s["died"] for s in stats])),
               "behav_bits": beh["mean_bits"],
               "mean_intrinsic": float(getattr(tr, "last_intrinsic",
                                               float("nan")))}
        out[arm] = row
        print(f"  x {row['mean_x']:.0f} (max {row['max_x']})   frames "
              f"{row['mean_frames']:.0f}   deaths {row['death_rate']:.2f}   "
              f"behav-bits {row['behav_bits']:.3f}", flush=True)

    print("\n" + "=" * 66)
    print("CURIOSITY ON MARIO")
    print("=" * 66)
    print(f"{'arm':<12}{'mean x':>9}{'max x':>8}{'frames':>9}{'px/frame':>10}"
          f"{'deaths':>8}{'beh bits':>10}")
    print("-" * 66)
    for arm, r in out.items():
        print(f"{arm:<12}{r['mean_x']:>9.0f}{r['max_x']:>8}"
              f"{r['mean_frames']:>9.0f}{r['px_per_frame']:>10.2f}"
              f"{r['death_rate']:>8.2f}{r['behav_bits']:>10.3f}")
    if "curiosity" in out and "extrinsic" in out:
        c, e = out["curiosity"], out["extrinsic"]
        print(f"\ncuriosity-only reached {c['mean_x']:.0f} px against "
              f"{e['mean_x']:.0f} with the reward "
              f"({100 * c['mean_x'] / max(e['mean_x'], 1):.0f}% of it).")

    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "mario_curiosity.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nwritten to {TABLES}/mario_curiosity.json")


if __name__ == "__main__":
    main()
