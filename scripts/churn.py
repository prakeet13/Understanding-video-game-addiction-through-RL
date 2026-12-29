"""The synthetic playtester: a stand-in for human playtest telemetry.

    python scripts/churn.py --episodes 60

Nobody in this project is going to sit at the keyboard for the hundreds of
sessions it would take to calibrate the engagement index against real
retention, so the index is validated against a simulated player instead. This
script builds that player and, more importantly, checks whether it says
anything the index did not already say.

Two models are run side by side:

  score-only     quit hazard driven purely by how far a run fell below the
                 player's own running expectation
  multi-channel  the same, plus fatigue, and pushed back on by the three
                 "almost" channels -- near-miss passes, jackpot payouts, and
                 deaths that land immediately after a score

The score-only model is kept because its failure is the reason the second one
exists, and a reader should be able to see both numbers rather than take the
claim on trust. Writes results/tables/churn.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.config import PLAY_STYLES, PRESETS
from flappy.demos import style_policy
from flappy.engagement import (PLAYER_HAZARD, episode_metrics,
                               hazard_session_length, player_rank_envelope,
                               player_retention_curve, player_session_length,
                               retention_curve)
from flappy.env import FlappyBirdEnv

TABLES = Path("results/tables")

#: The builds the two models are asked to rank. They span the levers the index
#: cares about: difficulty, ramp, and the reinforcement schedule.
def build_set() -> dict:
    v = PRESETS["vanilla"]
    return {
        "flat (dull)":    PRESETS["flat"],
        "gap150 (roomy)": v.variant(pipe_gap=150.0),
        "vanilla":        v,
        "maxed":          PRESETS["maxed"],
        "gap80 (tight)":  v.variant(pipe_gap=80.0),
        "ramp3.0":        v.variant(gap_shrink_per_score=3.0),
        "vr_mult=5":      v.variant(reward_schedule="variable_ratio",
                                    vr_multiplier=5.0, vr_probability=0.5),
    }


def play(game, episodes: int, style: str = "mid", seed: int = 11) -> list[dict]:
    rng = np.random.default_rng(seed)
    env = FlappyBirdEnv(game, seed=seed)
    policy = style_policy(PLAY_STYLES[style], rng, game)
    out = []
    for ep in range(episodes):
        o = env.reset(seed=seed + ep)
        obs_seq, act_seq, infos = [], [], []
        while not env.done:
            a = policy(o)
            obs_seq.append(o)
            act_seq.append(a)
            o, _, _, info = env.step(a)
            infos.append(info)
        out.append({"obs": np.asarray(obs_seq), "actions": np.asarray(act_seq),
                    "infos": infos})
    return out


def pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return pearson(ra, rb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--style", default="mid", choices=sorted(PLAY_STYLES))
    args = ap.parse_args()

    builds = build_set()
    eps, metrics, scores = {}, {}, {}
    print(f"rolling out {len(builds)} builds x {args.episodes} episodes "
          f"with the {args.style} scripted player\n")
    for name, game in builds.items():
        e = play(game, args.episodes, style=args.style)
        eps[name] = e
        metrics[name] = episode_metrics(e)
        scores[name] = [sum(1 for i in ep["infos"]
                            if (i.get("scored") if isinstance(i, dict)
                                else getattr(i, "scored", False)))
                        for ep in e]
        m = metrics[name]
        print(f"  {name:<16} score {m['mean_score']:>7.1f}  "
              f"near-miss {m['near_miss_rate']:.3f}  "
              f"payout-cv {m['payout_cv']:.2f}  "
              f"near-death {m['near_death_ratio']:.2f}")

    names = list(builds)
    score_cv = [float(np.std(scores[n]) / (np.mean(scores[n]) + 1e-9)) for n in names]

    single = retention_curve(scores)
    multi = player_retention_curve(eps)

    print("\nsession length per build (games before the player stops)")
    print(f"{'build':<16} {'score cv':>9} | {'score-only k=3':>15} | "
          f"{'multi-channel':>14}")
    print("-" * 62)
    s3 = single["table"][3.0]
    m1 = multi["table"][1.0]
    for n, cv in zip(names, score_cv):
        print(f"{n:<16} {cv:>9.3f} | {s3[n]:>15.2f} | {m1[n]:>14.2f}")

    # The decisive number. A retention model whose output is a monotone
    # function of score dispersion is a variance statistic wearing a retention
    # unit, and `session_cv` already reports it at weight 0.5.
    print("\ncorrelation of session length with score dispersion")
    print(f"{'model':<24} {'Pearson r':>10} {'Spearman':>10}")
    print("-" * 46)
    corr = {}
    for k in single["sensitivities"]:
        v = [single["table"][k][n] for n in names]
        corr[f"score-only k={k:g}"] = (pearson(score_cv, v), spearman(score_cv, v))
    for sc in multi["scales"]:
        v = [multi["table"][sc][n] for n in names]
        corr[f"multi-channel x{sc:g}"] = (pearson(score_cv, v), spearman(score_cv, v))
    for k, (p, s) in corr.items():
        print(f"{k:<24} {p:>10.3f} {s:>10.3f}")

    # The coefficients are free parameters, and the weight of the "almost"
    # channels relative to disappointment decides the answer rather than
    # colouring it. Sweep it, and report only what survives the whole family.
    env = player_rank_envelope(eps)
    print()
    nset = len(env["settings"])
    print(f"rank envelope across the coefficient family ({nset} settings)")
    print(f"{'build':<16} {'best':>5} {'worst':>6} {'median':>7}")
    print("-" * 38)
    for n in sorted(names, key=lambda x: env["envelope"][x]["median_rank"]):
        e = env["envelope"][n]
        print(f"{n:<16} {e['best_rank']:>5} {e['worst_rank']:>6} "
              f"{e['median_rank']:>7.1f}")
    print()
    nrob, npair = len(env["robust_pairs"]), env["n_pairs"]
    print(f"orderings that never reverse: {nrob} of {npair} pairs "
          f"({env['robust_fraction']:.0%})")
    for a, b in env["robust_pairs"]:
        print(f"  {a} outlasts {b}")

    print(f"\nrank stability (Kendall tau between adjacent settings)")
    print(f"  score-only     {single['rank_tau']}   min {single['min_tau']}")
    print(f"  multi-channel  {multi['rank_tau']}   min {multi['min_tau']}")

    TABLES.mkdir(parents=True, exist_ok=True)
    out = {
        "episodes": args.episodes,
        "style": args.style,
        "builds": names,
        "score_cv": {n: round(c, 4) for n, c in zip(names, score_cv)},
        "metrics": {n: {k: round(float(v), 4) for k, v in metrics[n].items()}
                    for n in names},
        "score_only": {"sensitivities": single["sensitivities"],
                       "table": {str(k): {n: round(v, 3) for n, v in t.items()}
                                 for k, t in single["table"].items()},
                       "rank_tau": single["rank_tau"], "min_tau": single["min_tau"]},
        "multi_channel": {"scales": multi["scales"],
                          "coeffs": PLAYER_HAZARD,
                          "table": {str(k): {n: round(v, 3) for n, v in t.items()}
                                    for k, t in multi["table"].items()},
                          "rank_tau": multi["rank_tau"], "min_tau": multi["min_tau"]},
        "corr_with_score_cv": {k: {"pearson": round(p, 3), "spearman": round(s, 3)}
                               for k, (p, s) in corr.items()},
        "rank_envelope": {"settings": env["settings"],
                          "envelope": env["envelope"],
                          "robust_pairs": [list(t) for t in env["robust_pairs"]],
                          "n_pairs": env["n_pairs"],
                          "robust_fraction": env["robust_fraction"]},
    }
    (TABLES / "churn.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwritten to {TABLES}/churn.json")


if __name__ == "__main__":
    main()
