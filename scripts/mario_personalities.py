"""Goal-conditioned personalities: train one policy per reward-weight vector.

    python scripts/mario_personalities.py --steps 150000 --episodes 24

R(s, a) = w . r over named components (progress, coin, kill, hazard, death,
airtime, completion). Each personality is a different w on the same
environment, so any behavioural difference is attributable to the objective
rather than to the game.

The question is whether they separate. A reward vector states an intention; it
does not guarantee a distinct policy. If World 1-1 only pays for running right
and jumping, a hunter and a speedrunner may converge, and the weights will have
bought nothing. That is measured here with the same within-versus-between
distance statistic used on the Hill Climb driving styles, so the two games'
numbers can be compared.

Separation is also checked against a control: `baseline` is the weighting every
Mario result in this project already uses.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.algos import TrainerConfig
from flappy.trainer import Trainer
from mario.config import PERSONALITIES, PRESETS
from mario.env import OBS_DIM, MarioEnv
from mario.rollout import rollout
from mario.style import FEATURES, confusion, separability, style_vector

TABLES = Path("results/tables")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--who", nargs="+", default=list(PERSONALITIES))
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--batches", type=int, default=3,
                    help="independent rollout batches per personality; the "
                         "within-style distance needs more than one")
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()

    base = PRESETS["vanilla"].variant(max_steps=args.max_steps)
    probe = MarioEnv(base)
    actions, n_act = probe.actions, len(probe.actions)
    probe.close()
    run_actions = {i for i, combo in enumerate(actions) if "B" in combo}

    vectors, summary = {}, {}
    for name in args.who:
        weights = PERSONALITIES[name]
        game = base.variant(reward_weights=weights)
        run_dir = Path(f"results/runs/mario-{name}")
        cfg = TrainerConfig(trainer_type="ppo", batch_size=256,
                            buffer_size=4096, learning_rate=3e-4, epsilon=0.2,
                            lambd=0.95, num_epoch=4, hidden_units=128,
                            num_layers=2, gamma=0.99, normalize=False,
                            strength=1.0, max_steps=args.steps,
                            summary_freq=args.steps + 1, seed=args.seed)
        tr = Trainer(cfg, game=game, run_dir=run_dir,
                     env_factory=lambda g, seed: MarioEnv(g, seed=seed),
                     obs_dim=OBS_DIM, n_actions=n_act)
        if args.reuse and (run_dir / "policy.pt").exists():
            import torch
            tr.policy.load_state_dict(torch.load(run_dir / "policy.pt",
                                                 map_location="cpu"))
            print(f"\n=== {name}: reused {run_dir}", flush=True)
        else:
            print(f"\n=== {name}: training {args.steps} steps   w = {weights}",
                  flush=True)
            tr.train(verbose=False)

        vs, rows = [], []
        for b in range(args.batches):
            eps, stats = rollout(tr.policy, game, episodes=args.episodes,
                                 seed=args.seed + 500 * b)
            vs.append(style_vector(eps, run_actions=run_actions))
            rows.append({
                "x": float(np.mean([s["x_pos"] for s in stats])),
                "frames": float(np.mean([s["frames"] for s in stats])),
                "deaths": float(np.mean([s["died"] for s in stats])),
            })
        vectors[name] = vs
        v = np.mean(vs, axis=0)
        summary[name] = {
            "weights": weights,
            "mean_x": float(np.mean([r["x"] for r in rows])),
            "mean_frames": float(np.mean([r["frames"] for r in rows])),
            "death_rate": float(np.mean([r["deaths"] for r in rows])),
            "style": {k: round(float(x), 4) for k, x in zip(FEATURES, v)},
        }
        s = summary[name]
        print(f"  x {s['mean_x']:>6.0f}  deaths {s['death_rate']:.2f}  "
              f"kill/100f {s['style']['kill_rate']:.2f}  "
              f"coin/100f {s['style']['coin_rate']:.2f}  "
              f"hazard {s['style']['hazard_dwell']:.3f}  "
              f"back {s['style']['backtrack_share']:.3f}", flush=True)

    names = list(vectors)
    print("\n" + "=" * 92)
    print("STYLE VECTORS")
    print("=" * 92)
    show = ["forward_speed", "backtrack_share", "idle_share", "airtime_ratio",
            "jump_rate", "run_share", "kill_rate", "coin_rate",
            "hazard_dwell", "mean_margin", "gap_death_share"]
    print(f"{'personality':<13}" + "".join(f"{f[:9]:>9}" for f in show))
    print("-" * (13 + 9 * len(show)))
    for n in names:
        print(f"{n:<13}" + "".join(f"{summary[n]['style'][f]:>9.3f}" for f in show))

    sep = separability(vectors)
    con = confusion(vectors)
    print("\n" + "=" * 70)
    print("DO THE PERSONALITIES SEPARATE?")
    print("=" * 70)
    print(f"  within-style distance   {sep['within_style']:.4f}")
    print(f"  between-style distance  {sep['between_style']:.4f}")
    print(f"  ratio                   {sep['ratio']}   (1.0 = no style information)")
    print(f"  separation d            {sep['separation_d']}")
    print(f"\n  leave-one-out nearest-centroid accuracy: "
          f"{con['accuracy']:.1%}  (chance = {1 / len(names):.1%}, n = {con['n']})")
    print(f"\n  {'true / pred':<13}" + "".join(f"{l[:9]:>10}" for l in con["labels"]))
    for i, l in enumerate(con["labels"]):
        print(f"  {l:<13}" + "".join(f"{v:>10}" for v in con["matrix"][i]))

    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "mario_personalities.json").write_text(json.dumps(
        {"steps": args.steps, "episodes": args.episodes,
         "batches": args.batches, "summary": summary,
         "separability": sep, "confusion": con,
         "vectors": {k: [list(map(float, v)) for v in vs]
                     for k, vs in vectors.items()}},
        indent=2, default=float), encoding="utf-8")
    print(f"\nwritten to {TABLES}/mario_personalities.json")


if __name__ == "__main__":
    main()
