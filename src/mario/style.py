"""Behavioural style features for Super Mario, and whether personalities separate.

The Hill Climb Racing work showed that three *scripted* driving styles separate
at 97.2% on eleven behavioural features, where Flappy Bird's styles never did.
The question here is harder and more interesting: if the styles are **learned**
from different reward-weight vectors rather than hand-written, do they still
come out behaviourally distinct?

That is not guaranteed. A reward vector is an intention. Two different
objectives can produce the same policy when the environment only rewards one
thing in practice --- if the only way to make progress in World 1-1 is to run
right and jump, then a "hunter" and a "speedrunner" may converge on the same
behaviour and the weights will have bought nothing. Measuring the separation is
the test of whether goal conditioning did any work.
"""
from __future__ import annotations

import numpy as np

#: The feature names, in vector order. Each is a rate or a share, so the vector
#: is dimensionless and the components are comparable without rescaling.
FEATURES = [
    "forward_speed",     # mean vx, normalised
    "backtrack_share",   # frames moving left
    "idle_share",        # frames nearly stationary
    "airtime_ratio",     # frames off the ground
    "jump_rate",         # jump onsets per 100 frames
    "run_share",         # frames with B held
    "kill_rate",         # estimated kills per 100 frames
    "coin_rate",         # actual coins collected per 100 frames
    "hazard_dwell",      # frames inside the near-enemy buffer
    "mean_margin",       # mean distance to nearest enemy, scaled
    "gap_death_share",   # deaths attributable to pits
]


def style_vector(episodes: list[dict], run_actions=None) -> np.ndarray:
    """One vector summarising how this agent plays, from a batch of rollouts."""
    run_actions = run_actions or set()
    n = 0
    fwd, back, idle, air, runs, haz = 0.0, 0, 0, 0, 0, 0
    jumps, kills, coins = 0, 0.0, 0
    margins, gap_d, deaths = [], 0, 0
    for ep in episodes:
        obs = np.asarray(ep["obs"], dtype=np.float32)
        acts = np.asarray(ep["actions"]).ravel()
        prev_air = False
        prev_coins = None
        for k, info in enumerate(ep["infos"]):
            n += 1
            vx = float(obs[k, 0]) if k < len(obs) else 0.0
            fwd += vx
            if vx < -0.05:
                back += 1
            if abs(vx) < 0.05:
                idle += 1
            a = bool(info.get("airborne"))
            if a:
                air += 1
            if a and not prev_air:
                jumps += 1
            prev_air = a
            if k < len(acts) and int(acts[k]) in run_actions:
                runs += 1
            kills += float(info.get("kill_est", 0.0))
            # Count real coins, not "score events". The wrapper sets `scored`
            # on a coin OR on crossing a progress milestone, so counting it
            # made the coin channel mostly a progress measure -- which showed
            # up as the collector scoring LOWER than the speedrunner (1.93
            # against 9.95 per 100 frames) because backtracking for coins
            # means crossing fewer milestones.
            cnow = int(info.get("coins", 0))
            if prev_coins is not None and cnow > prev_coins:
                coins += cnow - prev_coins
            prev_coins = cnow
            m = float(info.get("margin", 999.0))
            if m < 999.0:
                margins.append(m)
                if m <= 24.0:
                    haz += 1
            if info.get("died"):
                deaths += 1
                if info.get("gap_death"):
                    gap_d += 1
    n = max(n, 1)
    return np.array([
        fwd / n,
        back / n,
        idle / n,
        air / n,
        100.0 * jumps / n,
        runs / n,
        100.0 * kills / n,
        100.0 * coins / n,
        haz / n,
        float(np.mean(margins)) / 128.0 if margins else 1.0,
        gap_d / deaths if deaths else 0.0,
    ], dtype=float)


def style_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def standardise(groups: dict[str, list[np.ndarray]]) -> dict:
    """Z-score each feature across every vector before distances are taken.

    The raw features are on wildly different scales -- `jump_rate` runs near 9
    and `coin_rate` near 6, while every share sits in [0, 1] -- so an unscaled
    Euclidean distance is dominated by whichever feature happens to have the
    largest units. Measured on an untrained pair, those two alone accounted for
    almost the whole distance, which would have made the separability statistic
    a statement about jumping rather than about style.
    """
    names = list(groups)
    stack = np.array([v for n in names for v in groups[n]], dtype=float)
    mu = stack.mean(axis=0)
    sd = stack.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return {n: [(np.asarray(v, dtype=float) - mu) / sd for v in groups[n]]
            for n in names}


def separability(groups: dict[str, list[np.ndarray]]) -> dict:
    """Mean within-group distance against mean between-group distance.

    Deliberately the same statistic used on Hill Climb Racing, so the numbers
    are comparable. A ratio near 1 means the features carry no style
    information.
    """
    groups = standardise(groups)
    names = sorted(groups)
    within, between = [], []
    for nm in names:
        vs = groups[nm]
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                within.append(style_distance(vs[i], vs[j]))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for va in groups[a]:
                for vb in groups[b]:
                    between.append(style_distance(va, vb))
    w = float(np.mean(within)) if within else 0.0
    bt = float(np.mean(between)) if between else 0.0
    sd = float(np.std(within + between)) or 1.0
    return {"within_style": round(w, 4), "between_style": round(bt, 4),
            "ratio": round(bt / w, 3) if w > 1e-9 else float("inf"),
            "separation_d": round((bt - w) / sd, 3),
            "n_within": len(within), "n_between": len(between)}


def confusion(groups: dict[str, list[np.ndarray]]) -> dict:
    """Leave-one-out nearest-centroid classification over the style vectors.

    Reported as accuracy plus the full matrix, because which personalities get
    confused with which is the informative part: two objectives collapsing onto
    one behaviour is a finding about the game, not a failure of the classifier.
    """
    groups = standardise(groups)
    names = sorted(groups)
    idx = {n: i for i, n in enumerate(names)}
    mat = np.zeros((len(names), len(names)), dtype=int)
    correct = total = 0
    for true_name in names:
        for i, v in enumerate(groups[true_name]):
            best, best_d = None, float("inf")
            for cand in names:
                others = [u for j, u in enumerate(groups[cand])
                          if not (cand == true_name and j == i)]
                if not others:
                    continue
                d = style_distance(v, np.mean(others, axis=0))
                if d < best_d:
                    best, best_d = cand, d
            if best is not None:
                mat[idx[true_name], idx[best]] += 1
                correct += int(best == true_name)
                total += 1
    return {"labels": names, "matrix": mat.tolist(),
            "accuracy": round(correct / total, 4) if total else 0.0,
            "n": total}
