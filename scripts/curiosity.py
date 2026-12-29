"""Can curiosity alone teach the agent to play? (Pathak et al., ICML 2017)

    python scripts/curiosity.py --arms extrinsic curiosity both

Pathak's Super Mario result is that an agent given no score signal at all still
learned to run right and jump over pits, because the unexplored parts of the
level were the least predictable ones. The intrinsic reward is the error of a
forward model predicting the next state, in a feature space learned by an
inverse model so that unpredictable-but-irrelevant detail cannot be farmed.

The Flappy Bird analogue: does resolving prediction error, with no points, make
an agent fly? Reported three ways, because "did it learn" and "did it explore"
are different questions:

  progress   mean and best pipes cleared
  coverage   occupied cells of a 20x20 grid over (height, vertical speed) --
             the state space this game actually has. An agent that plummets
             immediately visits a thin diagonal; one that holds altitude and
             manoeuvres fills the middle.
  entropy    policy entropy in bits, normalised. A curiosity agent with a
             collapsed policy is exploiting a quirk of its own forward model
             rather than exploring.

Coverage is the honest headline for the curiosity arm. Judging a no-reward
agent by score alone assumes the thing it was never told to optimise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.algos import TrainerConfig
from flappy.config import PRESETS
from flappy.engagement import episode_metrics
from flappy.metrics6 import empirical_action_entropy, flow_entropy
from flappy.trainer import Trainer, rollout_policy

TABLES = Path("results/tables")
GRID = 20


def coverage(episodes: list[dict], bins: int = GRID) -> dict:
    """Occupied fraction of a (height, vertical speed) grid.

    Both axes come straight from the observation: index 0 is height scaled to
    [-1, 1], index 1 is vertical speed clipped to the same range. So this is
    coverage of the state space the agent is actually handed, not of a
    reconstruction of it.
    """
    h, v = [], []
    for ep in episodes:
        o = np.asarray(ep["obs"], dtype=np.float32)
        if o.size == 0:
            continue
        h.append(o[:, 0])
        v.append(o[:, 1])
    if not h:
        return {"occupied": 0.0, "cells": 0, "frames": 0}
    h, v = np.concatenate(h), np.concatenate(v)
    hi = np.clip(((h + 1) / 2 * bins).astype(int), 0, bins - 1)
    vi = np.clip(((v + 1) / 2 * bins).astype(int), 0, bins - 1)
    grid = np.zeros((bins, bins), dtype=bool)
    grid[hi, vi] = True
    return {"occupied": float(grid.mean()), "cells": int(grid.sum()),
            "frames": int(len(h))}


def coverage_at(episodes: list[dict], budget: int, bins: int = GRID,
                reps: int = 20, seed: int = 0) -> float:
    """Cells reached from a fixed number of frames, averaged over draws.

    Raw coverage is not comparable between arms whose episodes differ in length
    by a factor of thirty: the reward-driven agent survives long enough to
    accumulate coverage by sheer exposure. Sampling a common frame budget asks
    the question that matters for an exploration bonus --- how much of the
    state space per unit of experience.
    """
    h, v = [], []
    for ep in episodes:
        o = np.asarray(ep["obs"], dtype=np.float32)
        if o.size:
            h.append(o[:, 0])
            v.append(o[:, 1])
    if not h:
        return 0.0
    h, v = np.concatenate(h), np.concatenate(v)
    if len(h) <= budget:
        return float(_cells(h, v, bins)) / (bins * bins)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        idx = rng.choice(len(h), budget, replace=False)
        out.append(_cells(h[idx], v[idx], bins))
    return float(np.mean(out)) / (bins * bins)


def _cells(h, v, bins: int) -> int:
    hi = np.clip(((h + 1) / 2 * bins).astype(int), 0, bins - 1)
    vi = np.clip(((v + 1) / 2 * bins).astype(int), 0, bins - 1)
    grid = np.zeros((bins, bins), dtype=bool)
    grid[hi, vi] = True
    return int(grid.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+",
                    default=["extrinsic", "curiosity", "both"])
    ap.add_argument("--config", default="configs/curiosity.yaml")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--game", default="vanilla", choices=sorted(PRESETS))
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    blocks = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    game = PRESETS[args.game].variant(max_steps=args.max_steps)

    out = {}
    for arm in args.arms:
        cfg = TrainerConfig.from_dict(blocks[arm])
        cfg.max_steps = args.steps
        cfg.summary_freq = args.steps + 1
        cfg.seed = args.seed
        print(f"\n=== {arm}: extrinsic strength {cfg.strength}, "
              f"curiosity {(cfg.curiosity or {}).get('strength', 0.0)}",
              flush=True)

        tr = Trainer(cfg, game=game, run_dir=Path(f"results/runs/cur-{arm}"))
        tr.train(verbose=False)

        eps, stats = rollout_policy(tr.policy, game, episodes=args.episodes,
                                    seed=args.seed, norm=tr.norm)
        m = episode_metrics(eps)
        cov = coverage(eps)
        ent = flow_entropy(tr.policy, eps, norm=tr.norm, n_actions=2)
        beh = empirical_action_entropy(eps, n_actions=2)
        scores = [s["score"] for s in stats]

        row = {
            "extrinsic_strength": cfg.strength,
            "curiosity_strength": (cfg.curiosity or {}).get("strength", 0.0),
            "mean_score": float(np.mean(scores)),
            "best_score": int(np.max(scores)),
            "mean_frames": m["mean_session_frames"],
            "coverage": cov["occupied"],
            "cells": cov["cells"],
            "policy_bits": ent["mean_bits"],
            "behav_bits": beh["mean_bits"],
            "mean_intrinsic": float(getattr(tr, "last_intrinsic", float("nan"))),
            "censored_share": m["censored_share"],
        }
        row["total_frames"] = int(sum(len(e["infos"]) for e in eps))
        row["_eps"] = eps          # kept for the frame-matched comparison
        out[arm] = row
        print(f"  score {row['mean_score']:.1f} (best {row['best_score']})   "
              f"frames {row['mean_frames']:.0f}   coverage "
              f"{row['coverage']:.3f} ({row['cells']}/{GRID * GRID})   "
              f"policy-bits {row['policy_bits']:.3f}", flush=True)

    print("\n" + "=" * 76)
    print("CURIOSITY VS REWARD")
    print("=" * 76)
    print(f"{'arm':<12}{'mean score':>12}{'best':>7}{'frames':>9}"
          f"{'coverage':>10}{'pol bits':>10}{'beh bits':>10}")
    print("-" * 76)
    for arm, r in out.items():
        print(f"{arm:<12}{r['mean_score']:>12.1f}{r['best_score']:>7}"
              f"{r['mean_frames']:>9.0f}{r['coverage']:>10.3f}"
              f"{r['policy_bits']:>10.3f}{r['behav_bits']:>10.3f}")

    # Frame-matched coverage, at the smallest total the arms share.
    budget = min(r["total_frames"] for r in out.values())
    print()
    print(f"frame-matched coverage (each arm sampled to {budget} frames)")
    print(f"{'arm':<12}{'total frames':>14}{'raw cov':>10}{'matched cov':>13}")
    print("-" * 50)
    for arm, r in out.items():
        r["matched_coverage"] = coverage_at(r.pop("_eps"), budget)
        print(f"{arm:<12}{r['total_frames']:>14}{r['coverage']:>10.3f}"
              f"{r['matched_coverage']:>13.3f}")

    if "curiosity" in out and "extrinsic" in out:
        c, e = out["curiosity"], out["extrinsic"]
        print(f"\ncuriosity-only vs extrinsic-only:")
        print(f"  score    {c['mean_score']:.1f} vs {e['mean_score']:.1f}")
        print(f"  coverage {c['coverage']:.3f} vs {e['coverage']:.3f} (raw)")
        print(f"  coverage {c['matched_coverage']:.3f} vs "
              f"{e['matched_coverage']:.3f} (frame-matched)")
        print("\nRead the score gap as the cost of removing the reward, and the "
              "coverage gap as\nwhat curiosity bought. A curiosity arm that "
              "scores near zero but covers more of\nthe state space did the "
              "thing it was asked to do.")

    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "curiosity.json").write_text(json.dumps(out, indent=2, default=float),
                                           encoding="utf-8")
    print(f"\nwritten to {TABLES}/curiosity.json")


if __name__ == "__main__":
    main()
