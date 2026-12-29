"""Null band for the similarity metrics, with the environment held fixed.

    python scripts/null_band.py
    python scripts/null_band.py --runs results/runs/bc500-low results/runs/bc500-mid

A similarity score means nothing on its own. Before reading anything into a
cosine of 75, you have to know what a *random* player scores and what a player
scores against *themselves*. This measures both, and places any trained brains
you name on the same scale.

Every arm plays the SAME pipe layouts (env seeds 1000..1023); only the
controller changes. Holding the environment fixed matters: the demos in
results/demos were all generated from one seed, so comparing two of them across
play styles compares trajectories through identical pipes, and the shared
geometry inflates the score far above what the behaviour alone would give.

The last block is the one that decides whether imitation happened. For each
brain it prints the margin between the style it was trained on and the best of
the other two. A positive margin means the brain resembles its own
demonstrator more than someone else's; zero or negative means the similarity
score carries no information about who it copied.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from flappy import similarity as sim
from flappy.config import DEMO_SKILL, GameConfig, PLAY_STYLES
from flappy.demos import style_policy
from flappy.env import FlappyBirdEnv

SEEDS = list(range(1000, 1024))
CFG = GameConfig()
STYLES = ["low", "mid", "high"]
METRIC = "cosine_similarity"
#: Cap on frames per episode when a trained brain is compared with a human.
#: A competent brain survives to the 10,000-frame limit while the demonstrator
#: dies around 700, and the metrics put both on a common time base by
#: resampling -- so without a cap you compare one frame in fourteen of the
#: brain's flight against every frame of the player's, which biases the score
#: upward by more than the whole effect being measured. Truncating to roughly
#: the player's own episode length removes that.
EPISODE_CAP = 700


def run(policy, cap: int | None = None) -> np.ndarray:
    env = FlappyBirdEnv(CFG, seed=0)
    out = []
    for sd in SEEDS:
        o = env.reset(seed=sd)
        seq = []
        while not env.done:
            seq.append(o)
            o, _, _, _ = env.step(policy(o))
            if cap and len(seq) >= cap:
                break
        out.append(np.asarray(seq))
    return np.concatenate(out, axis=0)


def scripted(style: str, noise: float, rng_seed: int):
    return style_policy(PLAY_STYLES[style], np.random.default_rng(rng_seed), CFG,
                        noise_override=noise)


def random_policy(p: float, rng_seed: int):
    rng = np.random.default_rng(rng_seed)
    return lambda o: int(rng.random() < p)


def brain_policy(run_dir: Path):
    from evaluate import load_brain
    policy, norm = load_brain(run_dir)

    def act(o):
        x = norm(o[None])[0] if norm is not None else o
        return policy.act_greedy(x)
    return act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[],
                    help="run directories to place on the scale; the style is taken "
                         "from the directory name (e.g. bc500-mid -> mid)")
    ap.add_argument("--metric", default=METRIC, choices=sorted(sim.METRICS))
    ap.add_argument("--json", dest="json_out",
                    help="also write the numbers here, so the report can be "
                         "rebuilt without repeating the rollouts")
    ap.add_argument("--replicates", type=int, default=6,
                    help="fresh draws of the reference players, for the "
                         "significance test; 0 or 1 skips it")
    args = ap.parse_args()

    d1, d2 = DEMO_SKILL["demo_1"], DEMO_SKILL["demo_2"]

    # The three reference players, one per lane.
    players = {s: run(scripted(s, d1, 10 + i)) for i, s in enumerate(STYLES)}

    # Reference arms, in order of what they tell you.
    arms = [("same player, another sitting",
             {s: run(scripted(s, d1, 20 + i)) for i, s in enumerate(STYLES)}),
            ("the weak player (Demo_2)",
             {s: run(scripted(s, d2, 30 + i)) for i, s in enumerate(STYLES)})]

    shared = [("random taps, matched rate", run(random_policy(0.086, 40))),
              ("never tap at all", run(lambda o: 0))]

    rows = []
    for label, per_style in arms:
        rows.append((label, {s: sim.compare(players[s], per_style[s])[args.metric]
                             for s in STYLES}, None))
    for label, traj in shared:
        rows.append((label, {s: sim.compare(players[s], traj)[args.metric]
                             for s in STYLES}, None))

    for rd in args.runs:
        rd = Path(rd)
        traj = run(brain_policy(rd), cap=EPISODE_CAP)
        scores = {s: sim.compare(players[s], traj)[args.metric] for s in STYLES}
        own = next((s for s in STYLES if rd.name.endswith(s)), None)
        rows.append((rd.name, scores, own))

    out = {"metric": args.metric, "styles": STYLES, "episode_cap": EPISODE_CAP,
           "band": {label: scores for label, scores, own in rows},
           "own_style": {label: own for label, scores, own in rows if own}}

    head = f"{'arm':<32}" + "".join(f"{('vs ' + s):>12}" for s in STYLES)
    print(f"metric: {args.metric}, environment held fixed across every arm\n")
    print(head)
    print("-" * len(head))
    for label, scores, own in rows:
        cells = ""
        for s in STYLES:
            mark = "*" if own == s else " "
            cells += f"{scores[s]:>11.2f}{mark}"
        print(f"{label:<32}{cells}")
    print("\n* = the style this brain was trained on")

    trained = [(l, sc, own) for l, sc, own in rows if own]
    if not trained:
        return

    print("\nDid each brain match its own demonstrator best?\n")
    print(f"{'brain':<24}{'own style':>11}{'best other':>12}{'margin':>10}")
    print("-" * 57)
    for label, scores, own in trained:
        mine = scores[own]
        other = max(scores[s] for s in STYLES if s != own)
        print(f"{label:<24}{mine:>11.2f}{other:>12.2f}{mine - other:>+10.2f}")

    # A single margin is worthless without knowing how much it moves between
    # runs. The demonstrator is one sample of a noisy process, so redraw it and
    # see how far the margin wanders.
    if args.replicates < 2:
        print("\n(pass --replicates 6 to test whether these margins differ from zero)")
        return

    print(f"\nSignificance over {args.replicates} fresh draws of the reference players\n")
    brains = {own: run(brain_policy(Path(rd)), cap=EPISODE_CAP)
              for rd, (_, _, own) in zip(args.runs, trained) if own}
    margins = {s: [] for s in brains}
    ceilings = []
    for rep in range(args.replicates):
        ref = {s: run(scripted(s, d1, 100 + rep * 10 + i)) for i, s in enumerate(STYLES)}
        alt = {s: run(scripted(s, d1, 500 + rep * 10 + i)) for i, s in enumerate(STYLES)}
        ceilings.append(np.mean([sim.compare(ref[s], alt[s])[args.metric] for s in STYLES]))
        for own, traj in brains.items():
            sc = {s: sim.compare(ref[s], traj)[args.metric] for s in STYLES}
            margins[own].append(sc[own] - max(sc[s] for s in STYLES if s != own))

    print(f"{'brain':<24}{'margin':>10}{'sd':>8}{'t':>8}   verdict")
    print("-" * 72)
    for own, vals in margins.items():
        m = np.asarray(vals)
        t = m.mean() / (m.std(ddof=1) / np.sqrt(len(m)) + 1e-9)
        ok = m.mean() > 0 and abs(t) > 2.5
        print(f"{'bc-' + own:<24}{m.mean():>+10.2f}{m.std(ddof=1):>8.2f}{t:>8.2f}   "
              f"{'imitates its own demonstrator' if ok else 'not distinguishable from zero'}")
    out["replicates"] = args.replicates
    out["ceiling"] = round(float(np.mean(ceilings)), 3)
    out["margins"] = {
        own: {"mean": round(float(np.mean(v)), 3),
              "sd": round(float(np.std(v, ddof=1)), 3),
              "t": round(float(np.mean(v) / (np.std(v, ddof=1) / np.sqrt(len(v)) + 1e-9)), 3)}
        for own, v in margins.items()}
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2))
        print(f"\nnumbers written to {args.json_out}")

    print(f"\nfor scale: a player against another sitting of themselves scores "
          f"{np.mean(ceilings):.2f};")
    print("           random taps score ~72 and never tapping ~68, so the whole")
    print("           usable band is about 8 points wide.")


if __name__ == "__main__":
    main()
