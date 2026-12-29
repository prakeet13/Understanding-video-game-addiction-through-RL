"""Reproduce the paper's comparison tables from trained brains.

    python scripts/evaluate.py --runs results/runs/bc-low results/runs/bc-mid \
                               --demos results/demos/demo_1_low.npz results/demos/demo_1_mid.npz

Writes three tables into results/tables/:
  table13_action_vectors.csv  -- every demo x brain pair, action vectors
  table14_state_vectors.csv   -- the same pairs, state vectors
  metric_reliability.csv      -- which metrics actually separate matched pairs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.algos import ActorCritic, RunningNorm, TrainerConfig
from flappy.compare import (metric_reliability, render_table, similarity_table,
                            write_table)
from flappy.config import PRESETS
from flappy.demos import Demonstration
from flappy.trainer import rollout_policy

TABLES = Path("results/tables")


def load_brain(run_dir: Path):
    """Rebuild a policy and its observation normaliser from a run directory.

    Returns `(policy, norm)`, where `norm` is None unless the run was trained
    with `normalize: true`. Both halves matter: a network trained on normalised
    observations behaves badly when replayed on raw ones, and the resulting
    trajectories would quietly poison every similarity table downstream. Of the
    configs here only `a2c.yaml` sets the flag, so this is latent rather than
    visible, which is exactly why it is worth wiring up.
    """
    cfg_path = run_dir / "trainer_config.json"
    if cfg_path.exists():
        cfg = TrainerConfig(**json.loads(cfg_path.read_text()))
    else:
        # Fall back to inferring the width from the checkpoint itself.
        state = torch.load(run_dir / "policy.pt", map_location="cpu")
        hidden = state["pi.weight"].shape[1]
        layers = sum(1 for k in state if k.startswith("body.") and k.endswith(".weight")) - 1
        cfg = TrainerConfig(hidden_units=hidden, num_layers=max(layers, 1))
    # The observation width is a property of the build, not of the trainer
    # config: the risk-buffer lever adds a ninth input. Read it back off the
    # first layer rather than assuming the default, or a 9-input checkpoint
    # fails to load with a shape mismatch.
    state = torch.load(run_dir / "policy.pt", map_location="cpu")
    obs_dim = state["body.0.weight"].shape[1]
    policy = ActorCritic(cfg, obs_dim=obs_dim)
    policy.load_state_dict(state)
    policy.eval()

    norm = None
    norm_path = run_dir / "obs_norm.json"
    if norm_path.exists():
        norm = RunningNorm.from_dict(json.loads(norm_path.read_text()))
    elif cfg.normalize:
        # A run from before the normaliser was persisted. Evaluating it would
        # silently produce garbage, so say so rather than carry on.
        print(f"  WARNING: {run_dir.name} was trained with normalize: true but has "
              f"no obs_norm.json.\n           Its observations cannot be reproduced; "
              f"retrain it before trusting its numbers.")
    return policy, norm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run directories to compare")
    ap.add_argument("--demos", nargs="+", required=True, help=".npz demonstrations")
    ap.add_argument("--episodes", type=int, default=10, help="rollouts per brain")
    ap.add_argument("--game", default="vanilla", choices=sorted(PRESETS))
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--repeats", type=int, default=1,
                    help="independent rollout batches per brain; raises the "
                         "matched/mismatched sample the separation test rests on")
    args = ap.parse_args()

    game = PRESETS[args.game]
    brains, brain_stats = {}, {}
    for run in args.runs:
        run_dir = Path(run)
        policy, norm = load_brain(run_dir)
        # Each repeat is an independent batch of rollouts on its own seed, and
        # becomes its own row in the similarity table. With one batch per brain
        # the separation test rests on three matched and six mismatched pairs,
        # where the pooled variance dominates the difference; `--repeats 4`
        # turns that into twelve and twenty-four.
        all_stats = []
        for r in range(args.repeats):
            eps, stats = rollout_policy(policy, game, episodes=args.episodes,
                                        seed=args.seed + 1000 * r, norm=norm)
            name = run_dir.name if args.repeats == 1 else f"{run_dir.name}#{r + 1}"
            brains[name] = eps
            all_stats += stats
        brain_stats[run_dir.name] = {
            "mean_score": round(sum(s["score"] for s in all_stats) / len(all_stats), 2),
            "best_score": max(s["score"] for s in all_stats),
            "mean_return": round(sum(s["return"] for s in all_stats) / len(all_stats), 2),
        }

    demos = {Path(d).stem: Demonstration.load(d) for d in args.demos}

    print("\nbrains")
    for name, s in brain_stats.items():
        print(f"  {name:<28} {s}")

    t13 = similarity_table(brains, demos, vector="actions")
    t14 = similarity_table(brains, demos, vector="obs")
    rel = metric_reliability(t14)

    write_table(t13, TABLES / "table13_action_vectors.csv")
    write_table(t14, TABLES / "table14_state_vectors.csv")
    write_table(rel, TABLES / "metric_reliability.csv", index_name="metric")

    print("\nTable 13 -- action vectors")
    print(render_table(t13, ["pair", "euclidean_distance", "euclidean_distance_wNorm",
                             "cosine_distance", "dice_coefficient",
                             "values_similarity_short", "difference"]))
    print("\nTable 14 -- state vectors")
    print(render_table(t14, ["pair", "cosine_similarity", "euclidean_distance",
                             "dtw_distance", "dice_coefficient", "manhattan",
                             "pearson_corr", "mahalanobis_dist"]))
    if rel:
        print("\nMetric reliability (higher separation_d = better at telling "
              "a matched pair from a mismatched one)")
        print(render_table(rel, ["metric", "matched_mean", "mismatched_mean",
                                 "separation_d"], width=17))
    else:
        print("\nMetric reliability: skipped -- no matched pairs.")
        print("  The test needs brains that were each trained on a *named play "
              "style*, so that a\n  pair can be labelled matched or mismatched. "
              "Train one brain per style and name\n  the run directories after "
              "them, e.g.:")
        print("    python scripts/train.py --config configs/bc_ppo.yaml "
              "--brain bc_ppo \\\n         --demo results/demos/demo_1_low.npz "
              "--out results/runs/bc-low")
    print(f"\nwritten to {TABLES}/")


if __name__ == "__main__":
    main()
