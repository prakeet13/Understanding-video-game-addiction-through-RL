"""Train an agent on a build with a risk buffer, then ask whether it takes
more risk while holding one.

    python scripts/risk_buffer.py --shield-every 4 --train-steps 150000

The Super Mario framing: does a health buffer make a player bolder? The test is
within-agent --- one policy, one build, frames split by whether a shield was in
hand --- and matched within score bands, because shields arrive on pipe
multiples and an unmatched contrast would measure progress rather than nerve.

An honest caveat, stated before the numbers. A reinforcement learner has no
loss aversion. If it flies closer while buffered, that is because the buffer
lowered the expected cost of a near miss, which is the *incentive* half of the
hypothesis and not the psychological half. What this measures is whether the
mechanic creates the gradient; whether a person then feels it is a question for
human play.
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
from flappy.config import PRESETS
from flappy.config import DEMO_SKILL
from flappy.demos import Demonstration, scripted_demo
from flappy.engagement import episode_metrics
from flappy.risk import risk_shift
from flappy.trainer import Trainer, rollout_policy

TABLES = Path("results/tables")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shield-every", type=int, nargs="+", default=[4],
                    help="grant a shield every N pipes; one run per value")
    ap.add_argument("--train-steps", type=int, default=150_000)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--config", default="configs/bc_ppo.yaml")
    ap.add_argument("--brain", default="bc_ppo")
    ap.add_argument("--demo-style", default="mid",
                    help="play style for the BC anchor, re-recorded on the "
                         "shielded build so its observations are the right width")
    ap.add_argument("--demo-episodes", type=int, default=20)
    ap.add_argument("--base", default="vanilla", choices=sorted(PRESETS))
    # A competent agent on the stock build almost never crashes, so it almost
    # never spends a shield: at shield_every=2 it holds one on 97.5% of frames
    # and the within-agent contrast has no unbuffered sample to compare
    # against. The buffer only becomes measurable on a build hard enough to
    # force saves, which is what these overrides are for.
    ap.add_argument("--pipe-gap", type=float, default=None)
    ap.add_argument("--gap-shrink", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=6000,
                    help="episode cap; kept low so easy runs do not censor")
    ap.add_argument("--cooldown", type=int, default=90,
                    help="frames excluded after a shield save, so that "
                         "'unbuffered' is not simply 'just crashed'")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    blocks = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    base_cfg = TrainerConfig.from_dict(blocks[args.brain])

    out = {}
    for every in args.shield_every:
        over = {"shield_every": every, "max_steps": args.max_steps}
        if args.pipe_gap is not None:
            over["pipe_gap"] = args.pipe_gap
        if args.gap_shrink is not None:
            over["gap_shrink_per_score"] = args.gap_shrink
        game = PRESETS[args.base].variant(**over)
        # The stock demonstrations were recorded on an 8-input build, and the
        # BC term would feed those straight into a 9-input network. Padding
        # them would invent a buffer state the demonstrator never held, so the
        # anchor is re-recorded on this exact build instead.
        demo = scripted_demo(args.demo_style, episodes=args.demo_episodes,
                             config=game, seed=args.seed,
                             noise=DEMO_SKILL["demo_1"])
        print(f"  BC anchor re-recorded on this build: {demo.summary()}",
              flush=True)

        cfg = TrainerConfig(**{**base_cfg.__dict__})
        cfg.max_steps = args.train_steps
        cfg.summary_freq = args.train_steps + 1
        cfg.seed = args.seed
        tag = f"shield{every}"
        if args.pipe_gap is not None:
            tag += f"g{int(args.pipe_gap)}"
        if args.gap_shrink is not None:
            tag += f"r{args.gap_shrink:g}"
        run_dir = Path(f"results/runs/{tag}")
        print(f"\n=== shield_every={every}: training {args.train_steps} steps "
              f"(obs width 9)", flush=True)
        tr = Trainer(cfg, game=game, demo=demo, run_dir=run_dir)
        tr.train(verbose=False)

        eps, stats = rollout_policy(tr.policy, game, episodes=args.episodes,
                                    seed=args.seed, norm=tr.norm)
        m = episode_metrics(eps)
        r = risk_shift(eps, cooldown=args.cooldown)

        print(f"  mean score {m['mean_score']:.1f}   near-miss "
              f"{m['near_miss_rate']:.3f}   censored {m['censored_share']:.2f}")
        print(f"  frames {r.get('n_frames', 0)}   buffered "
              f"{r.get('frac_buffered', float('nan')):.2f}   shield saves "
              f"{r.get('saves', 0)}   bands used {r.get('bands_used', 0)}")

        if r.get("bands_used", 0) == 0:
            print("  " + r.get("note", "not enough matched frames"))
        else:
            print(f"\n  {'band':>6} {'n on':>7} {'n off':>7} {'margin on':>10} "
                  f"{'margin off':>11} {'clutch on':>10} {'clutch off':>11}")
            print("  " + "-" * 70)
            for b in r["bands"]:
                print(f"  {b['band']:>6} {b['n_on']:>7} {b['n_off']:>7} "
                      f"{b['margin_on']:>10.4f} {b['margin_off']:>11.4f} "
                      f"{b['clutch_on']:>10.4f} {b['clutch_off']:>11.4f}")
            print(f"\n  paired within-band differences (buffered minus unbuffered)")
            print(f"    margin  {r['margin_delta']:+.4f}   t = {r['margin_t']:+.2f}"
                  f"   (negative = flew closer to death while buffered)")
            print(f"    clutch  {r['clutch_delta']:+.4f}   t = {r['clutch_t']:+.2f}"
                  f"   (positive = more frames on the edge while buffered)")
            print(f"    tap     {r['tap_delta']:+.4f}   t = {r['tap_t']:+.2f}")

        out[tag] = {"metrics": {k: round(float(v), 4)
                                                   for k, v in m.items()},
                                       "risk": r,
                                       "mean_score": m["mean_score"]}

    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "risk_buffer.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nwritten to {TABLES}/risk_buffer.json")


if __name__ == "__main__":
    main()
