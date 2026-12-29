"""Does a buffered Mario take more risk? The experiment on the actual game.

    python scripts/mario_risk.py --train-steps 200000 --episodes 20

The health-buffer hypothesis was tested first on Flappy Bird, using a shield
lever invented for the purpose. Super Mario Bros has the mechanic natively --
small Mario dies to one hit, super and fire Mario lose the power-up instead --
which removes the main objection to that test: the buffer is the game's own, not
one added to create the effect.

The design is cleaner here too, in three ways.

**One policy, three conditions.** A single agent is trained with the power-up
left alone, so it experiences all three states, and is then evaluated with each
state pinned in RAM. Flappy Bird needed a separate training run per shield rate,
which left open whether the differences were between training runs.

**No selection effect.** In Flappy Bird "unbuffered" meant "just spent a
shield", so it selected for having recently crashed and produced an effect with
the wrong sign until a post-save cooldown was added. Pinning the state removes
that entirely: the buffer is a treatment, not a consequence.

**Matched on progress.** A buffered Mario survives longer and so reaches later
parts of the level. Frames are binned by x-position and only bins populated in
both conditions contribute, or the comparison would be between level sections.

The same caveat as before applies and is not dissolved by any of this: an RL
agent has no loss aversion. If it flies closer while buffered, that is the
buffer lowering the expected cost of contact. What is measured is whether the
mechanic creates the gradient.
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
from mario.config import POWERUPS, PRESETS, MarioConfig
from mario.env import OBS_DIM, MarioEnv
from mario.rollout import powerup_risk, rollout

TABLES = Path("results/tables")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-steps", type=int, default=200_000)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--base", default="vanilla", choices=sorted(PRESETS))
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--band", type=int, default=128)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--run", default="results/runs/mario-ppo")
    ap.add_argument("--reuse", action="store_true",
                    help="skip training and load the policy at --run")
    args = ap.parse_args()

    game = PRESETS[args.base].variant(max_steps=args.max_steps,
                                      forced_powerup=None)
    cfg = TrainerConfig(trainer_type="ppo", batch_size=256, buffer_size=4096,
                        learning_rate=3e-4, epsilon=0.2, lambd=0.95,
                        num_epoch=4, hidden_units=128, num_layers=2,
                        gamma=0.99, strength=1.0, normalize=False,
                        max_steps=args.train_steps,
                        summary_freq=args.train_steps + 1, seed=args.seed)

    run_dir = Path(args.run)
    tr = Trainer(cfg, game=game, run_dir=run_dir,
                 env_factory=lambda g, seed: MarioEnv(g, seed=seed),
                 obs_dim=OBS_DIM, n_actions=len(MarioEnv(game).actions))
    if args.reuse and (run_dir / "policy.pt").exists():
        import torch
        tr.policy.load_state_dict(torch.load(run_dir / "policy.pt",
                                             map_location="cpu"))
        print(f"reused {run_dir}/policy.pt")
    else:
        print(f"training {args.train_steps} steps on {game.env_id()} "
              f"(power-up left alone)", flush=True)
        tr.train(verbose=False)
        print(f"  episodes {len(tr.ep_returns)}   last returns "
              f"{[round(x, 1) for x in tr.ep_returns[-5:]]}", flush=True)

    by_state, summary = {}, {}
    for name, level in POWERUPS.items():
        pinned = game.variant(forced_powerup=level)
        eps, stats = rollout(tr.policy, pinned, episodes=args.episodes,
                             seed=args.seed, norm=tr.norm)
        by_state[name] = eps
        summary[name] = {
            "mean_x": float(np.mean([s["x_pos"] for s in stats])),
            "max_x": int(np.max([s["x_pos"] for s in stats])),
            "mean_frames": float(np.mean([s["frames"] for s in stats])),
            "death_rate": float(np.mean([s["died"] for s in stats])),
            "mean_score_events": float(np.mean([s["score"] for s in stats])),
        }
        s = summary[name]
        print(f"  {name:<6} x {s['mean_x']:>7.0f} (max {s['max_x']})   "
              f"frames {s['mean_frames']:>6.0f}   deaths "
              f"{s['death_rate']:.2f}", flush=True)

    risk = powerup_risk(by_state, near_px=game.near_enemy_px, band=args.band)

    print("\n" + "=" * 72)
    print("RISK BY POWER-UP STATE (matched on x-position)")
    print("=" * 72)
    print(f"{'state':<8}{'frames':>9}{'mean margin':>13}{'near-miss':>11}")
    print("-" * 44)
    for name in POWERUPS:
        print(f"{name:<8}{risk[f'n_frames_{name}']:>9}"
              f"{risk[f'mean_margin_{name}']:>13.2f}"
              f"{risk[f'near_rate_{name}']:>11.3f}")

    print("\nwithin-band differences against 'small' (the zero-buffer state)")
    print(f"{'pair':<14}{'bands':>7}{'margin':>10}{'t':>8}{'near':>10}{'t':>8}"
          f"{'vel':>9}{'t':>8}")
    print("-" * 74)
    for pair, r in risk["pairs"].items():
        if not r.get("bands_used"):
            print(f"{pair:<14}{'--':>7}  no shared bands with enough frames")
            continue
        print(f"{pair:<14}{r['bands_used']:>7}{r['margin_delta']:>+10.3f}"
              f"{r['margin_t']:>+8.2f}{r['near_delta']:>+10.4f}"
              f"{r['near_t']:>+8.2f}{r['vel_delta']:>+9.4f}{r['vel_t']:>+8.2f}")

    print("\nnegative margin / positive near-miss = the buffered state took more "
          "risk\nat the same point in the level.")

    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "mario_risk.json").write_text(
        json.dumps({"summary": summary, "risk": risk,
                    "train_steps": args.train_steps, "base": args.base,
                    "level": game.env_id()}, indent=2, default=float),
        encoding="utf-8")
    print(f"\nwritten to {TABLES}/mario_risk.json")


if __name__ == "__main__":
    main()
