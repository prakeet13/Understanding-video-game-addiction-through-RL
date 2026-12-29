"""The addictive-feature probe: sweep the design levers, score each build.

    # fast pass with the scripted play-style controller (seconds)
    python scripts/probe.py --agent scripted --episodes 60

    # the real experiment: retrain an agent for every build (hours)
    python scripts/probe.py --agent trained --config configs/ppo.yaml \
                            --brain brain_2 --train-steps 150000 --episodes 60

Writes results/tables/lever_sweep.csv (one row per build) and
results/tables/lever_attribution.csv (one row per lever, ranked by effect).

Which agent you sweep with matters, and they answer different questions. The
scripted controller has fixed skill, so it isolates what the lever does to the
*game*. A retrained agent adapts to each build, so it shows what the lever does
to the game once a player has adjusted to it -- which is the closer analogue to
a returning human player, and the reason the slow mode exists.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.algos import TrainerConfig
from flappy.compare import (LEVER_GRID, REWARD_LEVERS, render_table, sweep,
                            write_table)
from flappy.config import PLAY_STYLES, PRESETS, GameConfig
from flappy.demos import Demonstration, style_policy
from flappy.env import FlappyBirdEnv
from flappy.trainer import Trainer, rollout_policy

TABLES = Path("results/tables")


def scripted_player(style: str = "mid", seed: int = 11):
    """Fixed-skill player: the same controller on every build."""
    def play(game: GameConfig, episodes: int):
        rng = np.random.default_rng(seed)
        env = FlappyBirdEnv(game, seed=seed)
        policy = style_policy(PLAY_STYLES[style], rng, game)
        out = []
        for ep in range(episodes):
            o = env.reset(seed=seed + ep)
            obs_seq, act_seq, infos = [], [], []
            while not env.done:
                a = policy(o)
                obs_seq.append(o)
                act_seq.append(a)
                o, _, _, info = env.step(a)
                infos.append(info)
            out.append({"obs": np.asarray(obs_seq), "actions": np.asarray(act_seq),
                        "infos": infos})
        return out
    return play


def trained_player(trainer_cfg: TrainerConfig, steps: int, seed: int = 11,
                   demo=None):
    """Adaptive player: a fresh agent trained on each build before it is scored.

    `demo` is optional but changes what the sweep measures. Without it the agent
    is a pure reward optimiser. With it, the BC term anchors the agent to
    recorded human play, which both trains far faster and matches the premise of
    the probe -- a person who already knows the game, meeting a new build of it.
    The anchor is the *vanilla* demonstration on every build, so lever effects
    are measured against a fixed behavioural prior rather than a fresh one.
    """
    def play(game: GameConfig, episodes: int):
        cfg = TrainerConfig(**{**trainer_cfg.__dict__})
        cfg.max_steps = steps
        cfg.summary_freq = steps + 1          # stay quiet inside a sweep
        cfg.seed = seed
        trainer = Trainer(cfg, game=game, demo=demo,
                          run_dir=Path("results/runs/_probe_tmp"))
        trainer.train(verbose=False)
        eps, _ = rollout_policy(trainer.policy, game, episodes=episodes, seed=seed,
                                norm=trainer.norm)
        return eps
    return play


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="scripted", choices=("scripted", "trained"))
    ap.add_argument("--episodes", type=int, default=60, help="rollouts scored per build")
    ap.add_argument("--style", default="mid", choices=sorted(PLAY_STYLES))
    ap.add_argument("--config", default="configs/ppo.yaml")
    ap.add_argument("--brain", default="brain_2")
    ap.add_argument("--train-steps", type=int, default=150_000)
    ap.add_argument("--demo", help="a .npz demonstration; with a BC config this "
                                   "anchors the swept agent to human play")
    ap.add_argument("--levers", nargs="*", help="restrict to these levers")
    ap.add_argument("--base", default="vanilla", choices=sorted(PRESETS))
    args = ap.parse_args()

    if args.agent == "scripted":
        play = scripted_player(args.style)
    else:
        blocks = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        demo = Demonstration.load(args.demo) if args.demo else None
        play = trained_player(TrainerConfig.from_dict(blocks[args.brain]),
                              args.train_steps, demo=demo)

    grid = LEVER_GRID if not args.levers else {k: LEVER_GRID[k] for k in args.levers}
    base = PRESETS[args.base]

    if args.agent == "scripted":
        blind = sorted(set(grid) & REWARD_LEVERS)
        if blind:
            print("NOTE: the scripted player ignores reward entirely, so these "
                  "levers cannot move it:")
            print("      " + ", ".join(blind))
            print("      Their rows will show near-zero effect. Re-run with "
                  "--agent trained to measure them.\n")

    n_builds = 1 + sum(len(v) for v in grid.values())
    print(f"probing {len(grid)} levers / {n_builds} builds with the "
          f"{args.agent} agent, {args.episodes} episodes each\n")

    # The index needs the whole sweep before it can be computed, so progress
    # shows the raw behaviour instead.
    def progress(lever, value, row):
        print(f"  {lever:<22} = {str(value):<6} "
              f"score {row['mean_score']:>6.1f}  "
              f"near-miss {row['near_miss_rate']:.2f}  "
              f"payout-cv {row['payout_cv']:.2f}  "
              f"hazard {row['hazard_per_pipe']:.3f}")

    rows, attribution = sweep(play, grid, base=base, episodes=args.episodes,
                              progress=progress)

    write_table(rows, TABLES / "lever_sweep.csv", index_name="lever")
    write_table(attribution, TABLES / "lever_attribution.csv", index_name="lever")

    print("\nLever attribution, ranked by how far it moves the index")
    print(render_table(attribution, ["lever", "effect_size", "best_value",
                                     "best_index", "spearman_rho", "monotone",
                                     "interior_optimum"], width=16))
    print(f"\nwritten to {TABLES}/")
    print("\nReminder: the index is a relative structural proxy for addictive "
          "potential, not a measurement of addiction. See src/flappy/engagement.py.")


if __name__ == "__main__":
    main()
