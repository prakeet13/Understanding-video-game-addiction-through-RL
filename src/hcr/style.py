"""Driving-style features, and the separability test built on them.

This is the deliberate departure from the Flappy Bird side of the project.
There, style was compared with generic trajectory distances -- cosine,
Euclidean, DTW and the rest, computed on raw state vectors -- and none of them
could tell which demonstrator an agent had copied, even when copying was the
agent's only objective. Variation across agents was 0.17-0.41 points where
variation across reference players was 1.11: the score was reporting who you
compared against, not who was copied.

The diagnosis was that a raw state trajectory in a game with one viable line is
dominated by the game, not the player. The response here is to measure style
with features that are *about driving*: how much airtime, how much the chassis
pitches, how long the throttle is held, how often the driver comes near a flip.
Those are interpretable, they are bounded, and a difference in them is a
difference a person could describe.
"""
from __future__ import annotations

import numpy as np

#: Every feature is scaled to roughly [0, 1] so that a plain Euclidean distance
#: over the vector is not dominated by whichever channel happens to be largest.
FEATURES = [
    "gas_fraction", "idle_fraction", "reverse_fraction",
    "airtime_ratio", "mean_air_burst",
    "pitch_mean", "pitch_spread", "near_flip_rate",
    "throttle_hold", "action_switch_rate", "mean_speed",
]


def _runs(mask: np.ndarray) -> list[int]:
    """Lengths of consecutive True runs -- how long the throttle is held."""
    out, n = [], 0
    for m in mask:
        if m:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def style_vector(episode: dict) -> np.ndarray:
    """Reduce one episode to an interpretable driving-style vector."""
    acts = np.asarray(episode["actions"])
    infos = episode["infos"]
    if len(acts) == 0:
        return np.zeros(len(FEATURES), dtype=np.float64)

    pitch = np.asarray([i["pitch"] for i in infos], dtype=np.float64)
    airborne = np.asarray([i["airborne"] for i in infos], dtype=bool)
    obs = np.asarray(episode["obs"], dtype=np.float64)
    speed = np.abs(obs[:, 3]) if obs.ndim == 2 and obs.shape[1] > 3 else np.zeros(len(acts))

    gas = acts == 1
    air_bursts = _runs(airborne)
    gas_runs = _runs(gas)

    return np.array([
        gas.mean(),
        (acts == 0).mean(),
        (acts == 2).mean(),
        airborne.mean(),
        np.clip(np.mean(air_bursts) / 60.0, 0, 1) if air_bursts else 0.0,
        np.clip((pitch.mean() + 90) / 180.0, 0, 1),
        np.clip(pitch.std() / 90.0, 0, 1),
        float((np.abs(pitch) >= 60).mean()),
        np.clip(np.mean(gas_runs) / 20.0, 0, 1) if gas_runs else 0.0,
        float((np.diff(acts) != 0).mean()) if len(acts) > 1 else 0.0,
        float(np.clip(speed.mean(), 0, 1)),
    ], dtype=np.float64)


def style_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two style vectors."""
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def style_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Distance mapped to a 0-100 similarity so it reads like the paper's."""
    return float(100.0 / (1.0 + style_distance(a, b)))


def summarise(episodes: list[dict]) -> dict:
    """Mean style vector over a batch, plus the driving statistics worth quoting."""
    vecs = np.stack([style_vector(e) for e in episodes])
    dist = [e["infos"][-1]["distance"] for e in episodes if e["infos"]]
    return {
        "vector": vecs.mean(axis=0),
        "spread": vecs.std(axis=0),
        "mean_distance": float(np.mean(dist)) if dist else 0.0,
        "max_distance": float(np.max(dist)) if dist else 0.0,
        "episodes": len(episodes),
        **{f: float(v) for f, v in zip(FEATURES, vecs.mean(axis=0))},
    }


def separability(groups: dict[str, list[np.ndarray]]) -> dict:
    """Can these style vectors tell the groups apart?

    `groups` maps a style name to repeated style vectors for that style. Returns
    the mean within-style distance, the mean between-style distance, and their
    ratio. A ratio near 1 means the measure carries no style information, which
    is what every metric did on Flappy Bird.
    """
    names = sorted(groups)
    within, between = [], []
    for n in names:
        vs = groups[n]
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
    return {
        "within_style": round(w, 4),
        "between_style": round(bt, 4),
        "ratio": round(bt / w, 3) if w > 1e-9 else float("inf"),
        "separation_d": round((bt - w) / sd, 3),
        "n_within": len(within), "n_between": len(between),
    }


def confusion(groups: dict[str, list[np.ndarray]]) -> tuple[list[str], np.ndarray, float]:
    """Nearest-centroid classification of held-out runs.

    The blunt question behind the whole exercise: given one run, can you say
    which style drove it? Leave-one-out against the centroid of every style.
    """
    names = sorted(groups)
    idx = {n: i for i, n in enumerate(names)}
    mat = np.zeros((len(names), len(names)), dtype=int)
    correct = total = 0
    for true_name in names:
        vecs = groups[true_name]
        for k, v in enumerate(vecs):
            cents = {}
            for n in names:
                pool = [x for m, x in enumerate(groups[n]) if not (n == true_name and m == k)]
                if pool:
                    cents[n] = np.mean(pool, axis=0)
            pred = min(cents, key=lambda n: style_distance(v, cents[n]))
            mat[idx[true_name], idx[pred]] += 1
            correct += pred == true_name
            total += 1
    return names, mat, (correct / total if total else 0.0)
