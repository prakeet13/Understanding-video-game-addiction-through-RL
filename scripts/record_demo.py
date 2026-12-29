"""Produce the demonstrations the imitation algorithms learn from.

Two modes, matching the two things the paper records:

  # play it yourself -- this is how Demo_1 and Demo_2 are made
  python scripts/record_demo.py --human --episodes 5 --label demo_1

  # synthesise the three play styles so the pipeline runs without a human
  python scripts/record_demo.py --scripted --episodes 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.config import DEMO_SKILL, PLAY_STYLES, PRESETS
from flappy.demos import record_human, scripted_demo

OUT = Path("results/demos")


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--human", action="store_true", help="open a window and record you playing")
    mode.add_argument("--scripted", action="store_true", help="synthesise demos from play styles")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--label", default="demo_1", help="name for a human recording")
    ap.add_argument("--game", default="vanilla", choices=sorted(PRESETS))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    game = PRESETS[args.game]
    OUT.mkdir(parents=True, exist_ok=True)

    if args.human:
        print("SPACE or UP to flap, ESC to stop early.")
        demo = record_human(episodes=args.episodes, config=game, label=args.label)
        path = demo.save(OUT / f"{args.label}.npz")
        print(f"{path}  {demo.summary()}")
        return

    # Scripted: one demo per (skill level, play style), which gives the paper's
    # Demo_1/Demo_2 split and its three play styles in one pass.
    for skill, noise in DEMO_SKILL.items():
        for style in PLAY_STYLES:
            demo = scripted_demo(style, episodes=args.episodes, config=game,
                                 seed=args.seed, noise=noise)
            path = demo.save(OUT / f"{skill}_{style}.npz")
            s = demo.summary()
            print(f"{path.name:<22} episodes={s['episodes']:<4} "
                  f"mean_return={s['mean_return']:>8.2f} "
                  f"max_return={s['max_return']:>8.2f} flap_rate={s['flap_rate']:.3f}")


if __name__ == "__main__":
    main()
