"""Re-score the risk-buffer question from already-trained policies.

    python scripts/risk_reanalyse.py --runs results/runs/shield2 results/runs/shield4

The first pass of this experiment measured the wrong frames in two ways --- it
counted frames between pipes, where the nearest lethal edge is the floor and
the margin carries no risk information, and it treated the moments right after
a shield was spent as ordinary unbuffered flying when they are in fact moments
the agent had just crashed. Both are fixed in `flappy.risk`.

Retraining to re-measure would be wasteful: the policies are on disk and the
fault was in the analysis. This reloads them, rolls out fresh episodes, and
applies the corrected comparison. It also sweeps the post-save cooldown, since
the whole worry is that the answer depends on how much of the aftermath is
excluded --- if the sign flips with the cooldown, there is no effect to report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import load_brain                          # noqa: E402
from flappy.config import GameConfig, PRESETS             # noqa: E402
from flappy.engagement import episode_metrics            # noqa: E402
from flappy.risk import risk_shift                       # noqa: E402
from flappy.trainer import rollout_policy                # noqa: E402

TABLES = Path("results/tables")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--cooldowns", type=int, nargs="+", default=[0, 30, 90, 180])
    ap.add_argument("--seed", type=int, default=21)
    args = ap.parse_args()

    out = {}
    for run in args.runs:
        run_dir = Path(run)
        # Rebuild the exact build the policy was trained on. Reconstructing it
        # from the directory name is how this went wrong the first time: the
        # digits in "shield8g85" parsed as shield_every=885 at the default gap,
        # so a policy trained on an 85px gap was scored on a 100px one and its
        # near-miss rate read 0.025 against 0.229 in training. The trainer
        # writes the config out; use it.
        cfg_path = run_dir / "game_config.json"
        if not cfg_path.exists():
            raise SystemExit(f"{run_dir} has no game_config.json -- cannot "
                             f"reconstruct the build it was trained on")
        saved = json.loads(cfg_path.read_text())
        fields = set(GameConfig.__dataclass_fields__)
        game = GameConfig(**{k: v for k, v in saved.items() if k in fields})
        every = game.shield_every
        policy, norm = load_brain(run_dir)
        eps, stats = rollout_policy(policy, game, episodes=args.episodes,
                                    seed=args.seed, norm=norm)
        m = episode_metrics(eps)
        print(f"\n=== {run_dir.name}  (shield every {every} pipes)")
        print(f"  mean score {m['mean_score']:.1f}   near-miss "
              f"{m['near_miss_rate']:.3f}   censored {m['censored_share']:.2f}",
              flush=True)

        rows = {}
        print(f"\n  {'cooldown':>9} {'bands':>6} {'frac buf':>9} "
              f"{'margin d':>10} {'t':>7} {'clutch d':>10} {'t':>7} {'tap d':>8}")
        print("  " + "-" * 72)
        for cd in args.cooldowns:
            r = risk_shift(eps, cooldown=cd)
            rows[cd] = r
            if r.get("bands_used", 0) == 0:
                print(f"  {cd:>9} {'--':>6}  not enough matched frames")
                continue
            print(f"  {cd:>9} {r['bands_used']:>6} {r['frac_buffered']:>9.3f} "
                  f"{r['margin_delta']:>+10.4f} {r['margin_t']:>+7.2f} "
                  f"{r['clutch_delta']:>+10.4f} {r['clutch_t']:>+7.2f} "
                  f"{r['tap_delta']:>+8.4f}")

        signs = [np.sign(rows[cd].get("margin_delta", 0.0))
                 for cd in args.cooldowns if rows[cd].get("bands_used", 0)]
        stable = len(set(signs)) == 1 and len(signs) > 1
        print(f"\n  sign of the margin effect is "
              f"{'STABLE' if stable else 'NOT stable'} across the cooldown sweep")
        out[run_dir.name] = {
            "shield_every": every,
            "mean_score": m["mean_score"],
            "censored_share": m["censored_share"],
            "near_miss_rate": m["near_miss_rate"],
            "by_cooldown": {str(k): v for k, v in rows.items()},
            "sign_stable": bool(stable),
        }

    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "risk_buffer_corrected.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nwritten to {TABLES}/risk_buffer_corrected.json")


if __name__ == "__main__":
    main()
