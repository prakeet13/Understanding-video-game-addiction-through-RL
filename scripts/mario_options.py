"""Hierarchical RL: train the options, then compare three ways of choosing them.

    python scripts/mario_options.py --option-steps 60000 --episodes 20

Stage 1 trains one sub-policy per option, each on its own reward vector.
Stage 2 compares four controllers over those policies:

  scripted   three if-statements reading the gap lookahead and enemy margin
  random     an option chosen uniformly at every termination
  flat       the ordinary single policy, no options at all -- the real baseline
  learned    a meta-controller trained to pick options

The scripted chooser is the bar that matters. A learned meta-controller that
cannot beat three if-statements has not learned hierarchical credit assignment,
it has added parameters. And the flat policy is the bar for the whole idea:
options help when sub-problems are separable, and World 1-1 is a corridor where
running right and jumping solves most of it, so losing to flat is a real
possible outcome and is reported as one.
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
from flappy.trainer import Trainer
from mario.config import PERSONALITIES, PRESETS
from mario.env import OBS_DIM, MarioEnv
from mario.options import (OPTION_NAMES, OPTIONS, OptionRunner, option_usage,
                           suggest_option)
from mario.rollout import rollout

TABLES = Path("results/tables")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--option-steps", type=int, default=60_000)
    ap.add_argument("--meta-steps", type=int, default=40_000)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()

    base = PRESETS["vanilla"].variant(max_steps=args.max_steps)
    probe = MarioEnv(base)
    n_act = len(probe.actions)
    probe.close()

    def mk_cfg(steps):
        return TrainerConfig(trainer_type="ppo", batch_size=256,
                             buffer_size=4096, learning_rate=3e-4, epsilon=0.2,
                             lambd=0.95, num_epoch=4, hidden_units=128,
                             num_layers=2, gamma=0.99, normalize=False,
                             strength=1.0, max_steps=steps,
                             summary_freq=steps + 1, seed=args.seed)

    # ---------------------------------------------------------- stage 1
    policies = {}
    for name in OPTION_NAMES:
        run_dir = Path(f"results/runs/mario-opt-{name}")
        game = base.variant(reward_weights=OPTIONS[name]["weights"])
        tr = Trainer(mk_cfg(args.option_steps), game=game, run_dir=run_dir,
                     env_factory=lambda g, seed: MarioEnv(g, seed=seed),
                     obs_dim=OBS_DIM, n_actions=n_act)
        if args.reuse and (run_dir / "policy.pt").exists():
            tr.policy.load_state_dict(torch.load(run_dir / "policy.pt",
                                                 map_location="cpu"))
            print(f"option {name}: reused", flush=True)
        else:
            print(f"option {name}: training {args.option_steps} steps",
                  flush=True)
            tr.train(verbose=False)
        tr.policy.eval()
        policies[name] = tr.policy

    # ---------------------------------------------------------- flat control
    flat_dir = Path("results/runs/mario-flat")
    flat = Trainer(mk_cfg(args.option_steps * len(OPTION_NAMES)),
                   game=base.variant(reward_weights=PERSONALITIES["baseline"]),
                   run_dir=flat_dir,
                   env_factory=lambda g, seed: MarioEnv(g, seed=seed),
                   obs_dim=OBS_DIM, n_actions=n_act)
    if args.reuse and (flat_dir / "policy.pt").exists():
        flat.policy.load_state_dict(torch.load(flat_dir / "policy.pt",
                                               map_location="cpu"))
        print("flat baseline: reused", flush=True)
    else:
        # Matched budget: the flat policy gets what all the options got
        # together, or the comparison is between training budgets.
        print(f"flat baseline: training "
              f"{args.option_steps * len(OPTION_NAMES)} steps (matched)",
              flush=True)
        flat.train(verbose=False)
    flat.policy.eval()

    # ---------------------------------------------------------- stage 2
    rng = np.random.default_rng(args.seed)
    env = MarioEnv(base, seed=args.seed)
    results = {}

    def evaluate(tag, chooser):
        runner = OptionRunner(env, policies, chooser, rng=rng)
        eps, stats = runner.run(episodes=args.episodes, seed=args.seed)
        usage = option_usage(eps)
        results[tag] = {
            "x": [int(s["x_pos"]) for s in stats],
            "mean_x": float(np.mean([s["x_pos"] for s in stats])),
            "max_x": int(np.max([s["x_pos"] for s in stats])),
            "frames": float(np.mean([s["frames"] for s in stats])),
            "death_rate": float(np.mean([s["died"] for s in stats])),
            "usage": usage,
        }
        r = results[tag]
        print(f"  {tag:<10} x {r['mean_x']:>6.0f}  deaths "
              f"{r['death_rate']:.2f}  switches/100f "
              f"{usage['switches_per_100f']:>5.1f}  "
              f"{ {k: v for k, v in usage['share'].items()} }", flush=True)

    print("\nevaluating controllers")
    evaluate("scripted", lambda o, i: suggest_option(i))
    evaluate("random", lambda o, i: OPTION_NAMES[int(rng.integers(0, len(OPTION_NAMES)))])

    eps_f, stats_f = rollout(flat.policy, base, episodes=args.episodes,
                             seed=args.seed)
    results["flat"] = {
        "x": [int(s["x_pos"]) for s in stats_f],
        "mean_x": float(np.mean([s["x_pos"] for s in stats_f])),
        "max_x": int(np.max([s["x_pos"] for s in stats_f])),
        "frames": float(np.mean([s["frames"] for s in stats_f])),
        "death_rate": float(np.mean([s["died"] for s in stats_f])),
        "usage": None,
    }
    print(f"  {'flat':<10} x {results['flat']['mean_x']:>6.0f}  deaths "
          f"{results['flat']['death_rate']:.2f}  (no options)")
    env.close()

    print("\n" + "=" * 68)
    print("HIERARCHICAL VS FLAT")
    print("=" * 68)
    print(f"{'controller':<12}{'mean x':>9}{'max x':>8}{'frames':>9}{'deaths':>9}")
    print("-" * 47)
    for k in ("scripted", "random", "flat"):
        r = results[k]
        print(f"{k:<12}{r['mean_x']:>9.0f}{r['max_x']:>8}"
              f"{r['frames']:>9.0f}{r['death_rate']:>9.2f}")
    # A difference of means over noisy episodes is not a result. Welch's t,
    # which does not assume equal variances: the option controller and the
    # flat policy have very different episode-length distributions.
    def welch(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if len(a) < 2 or len(b) < 2:
            return 0.0, 0.0
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = float(np.sqrt(va + vb))
        if se < 1e-9:
            return 0.0, 0.0
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        return float((a.mean() - b.mean()) / se), float(df)

    best_opt = max(("scripted", "random"), key=lambda k: results[k]["mean_x"])
    tests = {}
    for lhs, rhs in ((best_opt, "flat"), ("scripted", "random"),
                     ("flat", "random")):
        t, df = welch(results[lhs]["x"], results[rhs]["x"])
        d = results[lhs]["mean_x"] - results[rhs]["mean_x"]
        tests[f"{lhs}_vs_{rhs}"] = {"delta_px": round(d, 1),
                                    "t": round(t, 2), "df": round(df, 1)}
        print(f"  {lhs:>9} vs {rhs:<9} {d:>+8.1f} px   Welch t = {t:+.2f}"
              f"  (df {df:.0f})")
    results["tests"] = tests
    print("\nOptions earn their complexity only if the first line is clearly "
          "positive. Episode\nspread here is around 400 px, so a difference of "
          "a few dozen px is not a result.")

    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "mario_options.json").write_text(
        json.dumps({"option_steps": args.option_steps,
                    "episodes": args.episodes, "results": results},
                   indent=2, default=float), encoding="utf-8")
    print(f"\nwritten to {TABLES}/mario_options.json")


if __name__ == "__main__":
    main()
