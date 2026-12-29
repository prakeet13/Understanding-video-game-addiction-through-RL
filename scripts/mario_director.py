"""The adversarial director: an agent that picks the conditions Mario plays under.

    python scripts/mario_director.py --rounds 120

Two objectives, run against the same trained player:

  adversarial  minimise progress -- the pure opponent
  flow         hold progress inside a target band -- the dynamic-difficulty
               controller, for which "too easy" is as much a failure as
               "too hard"

The comparison that matters is against a uniform-random director. A high mean
reward means nothing on its own: it could mean the director learned which
conditions hurt, or it could mean every condition hurts. Both are reported.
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
from mario.config import POWERUPS, PRESETS
from mario.director import Director
from mario.env import OBS_DIM, MarioEnv

TABLES = Path("results/tables")


def play_once(policy, game, seed: int) -> float:
    env = MarioEnv(game, seed=seed)
    o = env.reset(seed=seed)
    while not env.done:
        with torch.no_grad():
            a, _, _ = policy.act_sample(o)
        o, _, _, _ = env.step(int(a))
    x = env.x_pos
    env.close()
    return float(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/runs/mario-ppo")
    ap.add_argument("--rounds", type=int, default=120)
    ap.add_argument("--levels", nargs="+", default=["1-1", "2-1", "3-1", "4-1"])
    ap.add_argument("--max-steps", type=int, default=700)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    base = PRESETS["vanilla"].variant(max_steps=args.max_steps)
    probe = MarioEnv(base)
    n_act = len(probe.actions)
    probe.close()
    policy = ActorCritic(TrainerConfig(hidden_units=128, num_layers=2),
                         obs_dim=OBS_DIM, n_actions=n_act)
    policy.load_state_dict(torch.load(Path(args.run) / "policy.pt",
                                      map_location="cpu"))
    policy.eval()

    arms = [(lvl, pu) for lvl in args.levels for pu in POWERUPS]
    print(f"{len(arms)} conditions = {len(args.levels)} levels x "
          f"{len(POWERUPS)} power-up states, {args.rounds} rounds each "
          f"objective\n")

    def game_for(arm):
        lvl, pu = arm
        w, st = lvl.split("-")
        return base.variant(world=int(w), stage=int(st),
                            forced_powerup=POWERUPS[pu])

    results = {}
    for objective in ("adversarial", "flow"):
        d = Director(arms, objective=objective,
                     rng=np.random.default_rng(args.seed))
        for t in range(args.rounds):
            i = d.select()
            x = play_once(policy, game_for(arms[i]), seed=args.seed + t)
            d.update(i, x)

        # The control: the same number of episodes, conditions chosen at random.
        rng = np.random.default_rng(args.seed + 99)
        ctrl = Director(arms, objective=objective, rng=rng)
        ctrl_rewards = []
        for t in range(args.rounds):
            i = int(rng.integers(0, len(arms)))
            x = play_once(policy, game_for(arms[i]), seed=args.seed + 1000 + t)
            ctrl_rewards.append(ctrl.reward_for(x))

        learned = float(np.mean([h["reward"] for h in d.history]))
        random_ = float(np.mean(ctrl_rewards))
        # The oracle is the ceiling: always pulling the best arm. Without it
        # the advantage over random is unreadable -- a small gap can mean the
        # director failed, or that every condition is about equally good and
        # there was nothing to win. `captured` separates those.
        tab = d.table()
        oracle = max((r["mean_reward"] for r in tab), default=0.0)
        worst = min((r["mean_reward"] for r in tab), default=0.0)
        headroom = oracle - random_
        captured = (learned - random_) / headroom if headroom > 1e-6 else float("nan")
        # Second half only: by then UCB has stopped exploring, so this is the
        # advantage of the converged policy rather than of the whole run.
        half = d.history[len(d.history) // 2:]
        late = float(np.mean([h["reward"] for h in half])) if half else learned
        results[objective] = {
            "learned_mean_reward": round(learned, 4),
            "late_mean_reward": round(late, 4),
            "random_mean_reward": round(random_, 4),
            "oracle_mean_reward": round(oracle, 4),
            "worst_arm_reward": round(worst, 4),
            "arm_spread": round(oracle - worst, 4),
            "advantage": round(learned - random_, 4),
            "late_advantage": round(late - random_, 4),
            "headroom": round(headroom, 4),
            "captured": None if captured != captured else round(captured, 3),
            "best": d.best(), "table": tab,
        }
        print("=" * 72)
        print(f"OBJECTIVE: {objective}")
        print("=" * 72)
        print(f"{'condition':<22}{'pulls':>7}{'mean reward':>14}")
        print("-" * 44)
        for row in d.table()[:8]:
            lvl, pu = row["condition"]
            print(f"{lvl + '  ' + pu:<22}{row['pulls']:>7}"
                  f"{row['mean_reward']:>14.4f}")
        r = results[objective]
        print(f"\n  arm spread        best {oracle:.4f}  worst {worst:.4f}"
              f"  = {r['arm_spread']:.4f} of headroom to play for")
        print(f"  random control    {random_:.4f}")
        print(f"  director, all     {learned:.4f}   ({learned - random_:+.4f})")
        print(f"  director, late    {late:.4f}   ({late - random_:+.4f})"
              f"   <- after UCB stops exploring")
        cap = r["captured"]
        capstr = "n/a" if cap is None else f"{cap:.0%}"
        print(f"  captured headroom {capstr}"
              f"   (100% = matched the oracle, 0% = no better than random)")
        if objective == "adversarial":
            print("  (reward = 1 - progress/scale, so higher means the player "
                  "got less far)")
        else:
            print("  (reward = 1 inside the target progress band, falling off "
                  "outside it)")
        print()

    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "mario_director.json").write_text(
        json.dumps({"arms": [list(a) for a in arms], "rounds": args.rounds,
                    "results": results}, indent=2, default=float),
        encoding="utf-8")
    print(f"written to {TABLES}/mario_director.json")


if __name__ == "__main__":
    main()
