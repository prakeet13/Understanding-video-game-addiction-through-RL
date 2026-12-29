"""Similarity measurement (paper Sec. 3.2, Tables 13 and 14).

The paper names ten measures -- Euclidean, Euclidean with normalisation, Dice,
cosine, DTW, Manhattan, Pearson and Mahalanobis, plus two composite "scores" --
but does not give the formulas behind its 0-100 numbers. The definitions below
are ours; every one of them is stated explicitly in its docstring so a reviewer
can check what a reported number means. Distances are reported raw, and each
distance also gets a bounded similarity score in [0, 100] via

    score = 100 / (1 + d)

so that identical trajectories score 100 and the scale is comparable across
metrics. Correlation-type measures are mapped from [-1, 1] to [0, 100].
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


# --------------------------------------------------------------------- helpers
def resample(seq: np.ndarray, length: int) -> np.ndarray:
    """Linearly resample a (T, D) trajectory onto `length` timesteps.

    Two players never take exactly the same number of frames to die, so every
    fixed-length metric needs a common time base first.
    """
    seq = np.atleast_2d(np.asarray(seq, dtype=np.float64))
    if seq.shape[0] == 1 and seq.shape[1] != 1:
        seq = seq.T
    t_old = np.linspace(0.0, 1.0, seq.shape[0])
    t_new = np.linspace(0.0, 1.0, length)
    return np.stack([np.interp(t_new, t_old, seq[:, d]) for d in range(seq.shape[1])], axis=1)


def align(a: np.ndarray, b: np.ndarray, length: int | None = None):
    """Put two trajectories on a common time base."""
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if length is None:
        length = min(len(a), len(b))
    return resample(a, length), resample(b, length)


def _score(distance: float) -> float:
    return float(100.0 / (1.0 + max(distance, 0.0)))


def zscore(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True) + EPS
    return (x - mu) / sd


# --------------------------------------------------------------------- metrics
def euclidean_distance(a, b) -> float:
    """Mean per-timestep L2 distance between aligned trajectories."""
    a, b = align(a, b)
    return float(np.linalg.norm(a - b, axis=1).mean())


def euclidean_distance_normalized(a, b) -> float:
    """Euclidean distance after per-feature z-scoring of both trajectories.

    This is the paper's `euclidian_distance_wNorm`: it removes the scale of each
    observation channel so that, e.g., the score channel cannot dominate the
    bird's y position.
    """
    a, b = align(a, b)
    both = np.vstack([a, b])
    mu, sd = both.mean(axis=0, keepdims=True), both.std(axis=0, keepdims=True) + EPS
    return float(np.linalg.norm((a - mu) / sd - (b - mu) / sd, axis=1).mean())


def manhattan_distance(a, b) -> float:
    """Mean per-timestep L1 distance."""
    a, b = align(a, b)
    return float(np.abs(a - b).sum(axis=1).mean())


def manhattan_distance_normalized(a, b) -> float:
    """L1 distance on z-scored channels (the paper's second Manhattan column)."""
    a, b = align(a, b)
    both = np.vstack([a, b])
    mu, sd = both.mean(axis=0, keepdims=True), both.std(axis=0, keepdims=True) + EPS
    return float(np.abs((a - mu) / sd - (b - mu) / sd).sum(axis=1).mean())


def cosine_similarity(a, b) -> float:
    """Mean cosine of the angle between aligned state vectors, as 0-100."""
    a, b = align(a, b)
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + EPS
    return float(((num / den).mean() + 1.0) / 2.0 * 100.0)


def cosine_distance(a, b) -> float:
    """100 - cosine_similarity."""
    return 100.0 - cosine_similarity(a, b)


def dice_coefficient(a, b) -> float:
    """Sorensen-Dice overlap, 0-100.

    For binary action sequences this is the textbook 2|A and B| / (|A| + |B|).
    For real-valued state vectors we use the continuous form
    2*sum(min(a, b)) / sum(a + b) on magnitude-shifted values, which reduces to
    the binary case when the inputs are 0/1.
    """
    a, b = align(a, b)
    shift = min(a.min(), b.min(), 0.0)
    a_, b_ = a - shift, b - shift
    return float(2.0 * np.minimum(a_, b_).sum() / (a_.sum() + b_.sum() + EPS) * 100.0)


def pearson_correlation(a, b) -> float:
    """Mean per-channel Pearson r, mapped from [-1, 1] onto 0-100."""
    a, b = align(a, b)
    rs = []
    for d in range(a.shape[1]):
        x, y = a[:, d], b[:, d]
        if x.std() < EPS or y.std() < EPS:
            continue
        rs.append(np.corrcoef(x, y)[0, 1])
    r = float(np.mean(rs)) if rs else 0.0
    return (r + 1.0) / 2.0 * 100.0


def mahalanobis_distance(a, b) -> float:
    """Mean Mahalanobis distance between aligned pairs.

    The covariance is pooled over both trajectories, so the metric measures how
    far apart the two play styles are *relative to the spread of play itself*.
    """
    a, b = align(a, b)
    both = np.vstack([a, b])
    cov = np.cov(both, rowvar=False)
    cov = np.atleast_2d(cov) + np.eye(both.shape[1]) * 1e-6
    inv = np.linalg.pinv(cov)
    diff = a - b
    d2 = np.einsum("ij,jk,ik->i", diff, inv, diff)
    return float(np.sqrt(np.maximum(d2, 0.0)).mean())


def dtw_distance(a, b, band: int | None = None, max_len: int = 400) -> float:
    """Dynamic Time Warping distance, length-normalised.

    Unlike the metrics above, DTW does not need the two trajectories to be on a
    common time base -- it finds the warping itself, which is what makes it the
    natural choice for players who are simply slower or faster. Sequences longer
    than `max_len` are resampled first to keep the O(n*m) table tractable, and a
    Sakoe-Chiba band can be supplied to constrain the warp.
    """
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if len(a) > max_len:
        a = resample(a, max_len)
    if len(b) > max_len:
        b = resample(b, max_len)
    n, m = len(a), len(b)
    if band is None:
        band = max(n, m)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        lo = max(1, i - band)
        hi = min(m, i + band)
        d = np.linalg.norm(a[i - 1] - b[lo - 1:hi], axis=1)
        for k, j in enumerate(range(lo, hi + 1)):
            cost[i, j] = d[k] + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m] / (n + m))


def values_similarity(a, b, tol: float = 0.1) -> float:
    """Percentage of aligned samples that agree to within `tol` (z-scored).

    This is our reading of the paper's `values_similarity_short_score`: a blunt
    agreement rate rather than a geometric distance. It answers "how often were
    the two players in the same situation?" instead of "how far apart were they
    on average?", which is why it can disagree with the distance metrics.
    """
    a, b = align(a, b)
    both = np.vstack([a, b])
    mu, sd = both.mean(axis=0, keepdims=True), both.std(axis=0, keepdims=True) + EPS
    agree = np.abs((a - mu) / sd - (b - mu) / sd) <= tol
    return float(agree.mean() * 100.0)


# --------------------------------------------------------------- metric bundle
#: Every metric, with a flag saying whether a bigger number means more similar.
METRICS = {
    "euclidean_distance":            (euclidean_distance, False),
    "euclidean_distance_wNorm":      (euclidean_distance_normalized, False),
    "manhattan":                     (manhattan_distance, False),
    "manhattan2":                    (manhattan_distance_normalized, False),
    "cosine_similarity":             (cosine_similarity, True),
    "cosine_distance":               (cosine_distance, False),
    "dice_coefficient":              (dice_coefficient, True),
    "pearson_corr":                  (pearson_correlation, True),
    "mahalanobis_dist":              (mahalanobis_distance, False),
    "dtw_distance":                  (dtw_distance, False),
    "values_similarity_short":       (values_similarity, True),
}


def compare(a, b, metrics=None) -> dict:
    """Run every metric on one pair of trajectories.

    Returns a dict of metric name -> value, plus `difference`, the gap between
    the two metrics the paper found most representative for action vectors
    (dice_coefficient and values_similarity_short).
    """
    names = metrics or list(METRICS)
    out = {}
    for name in names:
        fn, _ = METRICS[name]
        try:
            out[name] = round(float(fn(a, b)), 4)
        except Exception as exc:  # a degenerate trajectory should not kill a sweep
            out[name] = float("nan")
            out.setdefault("_errors", {})[name] = str(exc)
    if "dice_coefficient" in out and "values_similarity_short" in out:
        out["difference"] = round(abs(out["dice_coefficient"] - out["values_similarity_short"]), 4)
    return out


def similarity_scores(a, b) -> dict:
    """Same as `compare`, but every metric is converted to a 0-100 similarity
    so the columns of a results table can be read in one direction."""
    raw = compare(a, b)
    out = {}
    for name, value in raw.items():
        if name in ("difference", "_errors"):
            continue
        _, higher_is_better = METRICS[name]
        out[name] = round(value if higher_is_better else _score(value), 4)
    return out
