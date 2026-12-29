"""Train one brain.

    python scripts/train.py --config configs/ppo.yaml --brain brain_2
    python scripts/train.py --config configs/bc_ppo.yaml --brain bc_ppo --demo results/demos/demo_1_mid.npz
    python scripts/train.py --config configs/gail_ppo.yaml --brain gail_ppo --demo results/demos/demo_1_mid.npz

`--max-steps` overrides the config so a brain can be smoke-tested in a minute
before it is committed to its full budget.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.algos import TrainerConfig
from flappy.config import PRESETS, GameConfig
from flappy.demos import Demonstration
from flappy.trainer import Trainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="a YAML file under configs/")
    ap.add_argument("--brain", required=True, help="which block of that file to run")
    ap.add_argument("--demo", help="a .npz demonstration; required for BC and GAIL")
    ap.add_argument("--game", default="vanilla", choices=sorted(PRESETS),
                    help="which build of the game to train on")
    ap.add_argument("--max-steps", type=int, help="override the config's step budget")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="run directory (default: results/runs/<config>-<brain>)")
    args = ap.parse_args()

    blocks = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.brain not in blocks:
        raise SystemExit(f"{args.brain!r} not in {args.config}; have {list(blocks)}")

    cfg = TrainerConfig.from_dict(blocks[args.brain])
    if args.max_steps:
        cfg.max_steps = args.max_steps
        cfg.summary_freq = max(args.max_steps // 10, 1)
    cfg.seed = args.seed

    demo = Demonstration.load(args.demo) if args.demo else None
    if (cfg.bc or cfg.gail) and demo is None:
        raise SystemExit("this config uses BC or GAIL, so --demo is required")

    run_dir = Path(args.out or f"results/runs/{Path(args.config).stem}-{args.brain}")
    game: GameConfig = PRESETS[args.game]

    label = cfg.trainer_type.upper()
    if cfg.bc:
        label += "+BC"
    if cfg.gail:
        label += "+GAIL"
    print(f"training {label} [{args.brain}] on '{args.game}' "
          f"for {cfg.max_steps:,} steps -> {run_dir}")
    if demo is not None:
        print(f"  demo: {demo.summary()}")

    trainer = Trainer(cfg, game=game, demo=demo, run_dir=run_dir)
    summary = trainer.train()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
