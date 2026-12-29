"""The learned parts: a session forecaster and an at-risk detector.

**Forecaster.** A discrete-time hazard model: after each attempt, the
probability that the player takes another, as a logistic function of what just
happened (progress, a new best, a near-the-best death, jackpots, near misses),
how long they have played, and the levers in force (cooldown, break prompt).
The cooldown enters both on its own and interacting with the compulsive
features, because the behavioural claim behind cooldowns is that they act on
the compulsive pull specifically.

It is hierarchical in the simplest way that works: a population model fitted
on a studio's historical data (sessions where the levers happened to vary), and
for each player a MAP refit with the population coefficients as the prior mean,
so a new player starts from the typical response and moves toward their own.

From the hazard, the probability that a session will run past an allowance
follows in closed form: the player must choose to continue at every one of the
decisions that fit in the time left. That is what the controller's chance
constraint is written in.

**Detector.** Logistic regression on a week of markers (`harm.markers`),
standardised. Its job is to produce *candidates* for at-risk review, and it is
judged by precision at a realistic prevalence, not by accuracy.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

HAZARD = ["bias", "session_min", "progress", "improved", "so_close", "jackpots",
          "near_miss", "delay", "delay_x_close", "delay_x_jackpots", "delay_x_nm",
          "prompt", "early", "late"]


def late_of(clock_h: float) -> float:
    return max(0.0, clock_h - 22.0) / 2.0


def hazard_row(session_min, progress, improved, so_close, jp_log, nm, delay,
               prompt, early, late) -> list[float]:
    d = delay / 10.0
    return [1.0, session_min / 10.0, progress, float(improved), float(so_close),
            jp_log, nm, d, d * so_close, d * jp_log, d * nm, float(prompt),
            min(early, 4) / 4.0, late]


def row_from_event(e: dict) -> list[float]:
    return hazard_row(e["session_min"], e["progress"], e["improved"], e["so_close"],
                      math.log1p(e["rewards"]), e["near_miss"], e["delay_s"],
                      e["prompt"], e["early"], late_of(e["clock_h"]))


def fit_logistic(X, y, m0=None, prec=1e-2, iters=30) -> np.ndarray:
    """MAP logistic regression with a Gaussian prior N(m0, diag(1/prec)), by
    Newton's method."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    p = X.shape[1]
    m0 = np.zeros(p) if m0 is None else np.asarray(m0, float)
    P = np.diag(np.broadcast_to(np.asarray(prec, float), (p,)).astype(float))
    b = m0.copy()
    for _ in range(iters):
        mu = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
        g = X.T @ (y - mu) - P @ (b - m0)
        H = (X * (mu * (1 - mu))[:, None]).T @ X + P
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-7:
            break
    return b


def attempt_tuple(e: dict) -> tuple:
    """What a future attempt is sampled as: progress, near-the-best death,
    near misses, early-death streak feature, reward opportunities."""
    return (e["progress"], float(e["so_close"]), e["near_miss"],
            min(e["early"], 4) / 4.0, float(e["opportunities"]))


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# ---------------------------------------------------------------- forecaster
class Population:
    """What a studio's historical logs say about the typical player."""

    def __init__(self, beta, pb_curve, defaults, sample=()):
        self.beta = np.asarray(beta, float)
        self.pb_curve = np.asarray(pb_curve, float)
        self.d = defaults
        self.sample = [tuple(r) for r in sample]

    @classmethod
    def fit(cls, events: list[dict]) -> "Population":
        """Shared slopes, with a random intercept per player.

        Without the per-player intercepts the fatigue slope came out
        *positive*: the players still playing at minute 20 are the ones with
        the strongest urge, so pooled data says long sessions make people more
        likely to continue. That is selection, not fatigue, and a forecaster
        built on it would expect nobody to ever stop. Estimating slopes within
        players removes it."""
        ev = [e for e in events if e["outcome"] != "cut"]
        dec = [e for e in ev if e["decided"]]
        X = np.array([row_from_event(e) for e in dec])
        y = np.array([e["continued"] for e in dec], float)
        uids = sorted({e["uid"] for e in dec})
        ui = {u: i for i, u in enumerate(uids)}
        U = np.zeros((len(dec), len(uids)))
        U[np.arange(len(dec)), [ui[e["uid"]] for e in dec]] = 1.0
        Xa = np.hstack([X, U])
        prec = np.r_[np.full(X.shape[1], 1e-2), np.full(len(uids), 0.5)]
        b = fit_logistic(Xa, y, prec=prec)
        beta = b[:X.shape[1]].copy()
        u = b[X.shape[1]:]
        beta[0] += float(u.mean())
        cls_intercept_sd = float(max(u.std(), 0.3))
        n_idx = 400
        cnt, hit = np.zeros(n_idx), np.zeros(n_idx)
        for e in ev:
            i = min(e["idx"], n_idx - 1)
            cnt[i] += 1
            hit[i] += e["improved"]
        curve = np.ones(n_idx)
        tail = hit[40:].sum() / max(cnt[40:].sum(), 1)
        for i in range(1, n_idx):
            curve[i] = (hit[i] + 5 * tail) / (cnt[i] + 5) if i < 40 else tail
        lat = [e["latency_s"] for e in ev if e["latency_s"] is not None]
        dur = [e["dur_s"] for e in ev]
        defaults = {
            "prog": float(np.mean([e["progress"] for e in ev])),
            "so_close": float(np.mean([e["so_close"] for e in ev if e["idx"] >= 1])),
            "nm": float(np.mean([e["near_miss"] for e in ev])),
            "opps": float(np.mean([e["opportunities"] for e in ev])),
            "dur": float(np.mean(dur)), "dur_q80": float(np.percentile(dur, 80)),
            "lat": float(np.mean(lat)) if lat else 3.0,
            "intercept_sd": cls_intercept_sd,
        }
        rs = np.random.default_rng(0)
        pick = rs.choice(len(ev), size=min(500, len(ev)), replace=False)
        sample = [attempt_tuple(ev[i]) for i in pick]
        return cls(beta, curve, defaults, sample)

    def to_dict(self) -> dict:
        return {"beta": dict(zip(HAZARD, map(float, self.beta))), "defaults": self.d}


class PlayerModel:
    """One player's forecaster: population prior plus their own data."""

    N0 = 20.0   # pseudo-observations behind each population default
    B = 32      # attempts each future decision is averaged over

    def __init__(self, pop: Population, prec: float = 2.0):
        self.pop, self.prec = pop, prec
        self.beta = pop.beta.copy()
        # Only the most recent decisions: players change, and last month's
        # behaviour should not outvote this week's.
        self.X, self.y = deque(maxlen=1500), deque(maxlen=1500)
        self.n = self.n_sc = 0
        self.s_prog = self.s_sc = self.s_nm = self.s_opps = 0.0
        self.durs = deque(maxlen=300)
        self.lats = deque(maxlen=300)
        self.sessions = self.followed = 0
        self.recent = deque(maxlen=200)
        self.rng = np.random.default_rng(0)
        self.refresh_sample(self.rng)

    def add(self, e: dict):
        if e["outcome"] == "cut":
            return
        self.n += 1
        self.s_prog += e["progress"]
        self.s_nm += e["near_miss"]
        self.s_opps += e["opportunities"]
        if e["idx"] >= 1:
            self.n_sc += 1
            self.s_sc += e["so_close"]
        self.durs.append(e["dur_s"])
        self.recent.append(attempt_tuple(e))
        if e["latency_s"] is not None:
            self.lats.append(e["latency_s"])
        if e["decided"]:
            self.X.append(row_from_event(e))
            self.y.append(float(e["continued"]))

    def refit(self):
        """MAP toward the population. The intercept is free to move as far as
        players actually differ; the slopes are held closer."""
        self.refresh_sample(self.rng)
        if len(self.y) >= 20:
            prec = np.full(len(HAZARD), self.prec)
            prec[0] = 1.0 / self.pop.d["intercept_sd"] ** 2
            self.beta = fit_logistic(list(self.X), list(self.y), m0=self.pop.beta,
                                     prec=prec, iters=12)

    def _shrunk(self, s, n, key):
        return (s + self.N0 * self.pop.d[key]) / (n + self.N0)

    def stats(self) -> dict:
        d = self.pop.d
        durs = np.array(self.durs) if len(self.durs) >= 10 else None
        return {"prog": self._shrunk(self.s_prog, self.n, "prog"),
                "so_close": self._shrunk(self.s_sc, self.n_sc, "so_close"),
                "nm": self._shrunk(self.s_nm, self.n, "nm"),
                "opps": self._shrunk(self.s_opps, self.n, "opps"),
                "dur": float(durs.mean()) if durs is not None else d["dur"],
                "dur_q80": float(np.percentile(durs, 80)) if durs is not None else d["dur_q80"],
                "lat": float(np.mean(self.lats)) if len(self.lats) >= 10 else d["lat"]}

    def future_sessions(self, k_today: int) -> float:
        """Expected further sessions today, from how often this player has
        come back after a session before."""
        p = (self.followed + 1.0) / (self.sessions + 3.0) * 0.6 ** k_today
        return min(p / max(1.0 - p, 1e-6), 2.0)

    def refresh_sample(self, rng):
        """The attempts future decisions are averaged over: this player's own
        recent attempts once there are enough, the population's before."""
        own = list(self.recent)
        src = own if len(own) >= 30 else own + list(self.pop.sample)
        idx = rng.choice(len(src), size=min(self.B, len(src)), replace=False)
        self.sample = np.array([src[i] for i in idx], float)

    def p_exceed(self, e: dict, ctx: dict, cands, remaining_min: float,
                 overhead_s: float, stats: dict | None = None) -> np.ndarray:
        """For each candidate (delay, vr, prompt): the probability the player
        will want an attempt that cannot finish inside `remaining_min`.

        The player has to choose to continue at every decision that fits in
        the time left, so the answer is a product over those decisions. Each
        future decision is averaged over a sample of this player's real
        attempts rather than evaluated at their average attempt: continuation
        probabilities sit high on the logistic curve, where plugging in the
        mean overstates them, and a product of a hundred overstated terms
        made every player look as if they would never stop.
        """
        s = stats or self.stats()
        b = self.beta
        m0, idx, clock = ctx["session_min"], e["idx"], ctx["clock_h"]
        cur = np.array(row_from_event({**e, "delay_s": 0, "prompt": False}))
        S = self.sample          # columns: progress, so_close, near_miss, early, opportunities
        out = np.empty(len(cands))
        for c, (d, v, pr) in enumerate(cands):
            dd = d / 10.0
            r0 = cur.copy()
            r0[7], r0[8], r0[9], r0[10], r0[11] = dd, dd * cur[4], dd * cur[5], dd * cur[6], float(pr)
            p_now = float(_sig(r0 @ b))
            g = overhead_s + d + s["lat"]
            cyc = g + s["dur"]
            room = remaining_min * 60.0 - g - s["dur_q80"]
            k_max = 0 if room < 0 else int(room // cyc) + 1
            K = min(k_max, 400)
            if K == 0:
                out[c] = p_now
                continue
            jp = np.log1p(S[:, 4] * v)
            a = (b[0] + b[2] * S[:, 0] + b[4] * S[:, 1] + b[5] * jp + b[6] * S[:, 2]
                 + b[7] * dd + b[8] * dd * S[:, 1] + b[9] * dd * jp + b[10] * dd * S[:, 2]
                 + b[12] * S[:, 3])
            j = np.arange(1, K + 1)
            cj = (b[1] * (m0 + j * cyc / 60.0) / 10.0
                  + b[13] * np.maximum(0.0, clock + j * cyc / 3600.0 - 22.0) / 2.0)
            pb = self.pop.pb_curve[np.minimum(idx + j, len(self.pop.pb_curve) - 1)]
            z = a[None, :] + cj[:, None]
            pj = (pb[:, None] * _sig(z + b[3]) + (1 - pb[:, None]) * _sig(z)).mean(1)
            out[c] = p_now * float(np.exp(np.log(np.clip(pj, 1e-12, 1.0)).sum()))
        return out


# ---------------------------------------------------------------- detector
class Detector:
    """Standardised logistic regression on window features."""

    def __init__(self, cols: list[int] | None = None, l2: float = 1.0):
        self.cols, self.l2 = cols, l2

    def _x(self, X):
        X = np.asarray(X, float)
        return X[:, self.cols] if self.cols is not None else X

    def fit(self, X, y):
        X = self._x(X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])
        prec = np.r_[1e-4, np.full(X.shape[1], self.l2)]
        self.beta = fit_logistic(Z, y, prec=prec)
        return self

    def score(self, X) -> np.ndarray:
        X = self._x(X)
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])
        return _sig(Z @ self.beta)


def threshold_at_recall(scores, y, recall: float = 0.8) -> float:
    pos = np.sort(np.asarray(scores)[np.asarray(y) > 0.5])
    return float(pos[int(math.floor((1 - recall) * len(pos)))]) if len(pos) else 0.5


def auc(scores, y) -> float:
    scores, y = np.asarray(scores, float), np.asarray(y) > 0.5
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(scores)) + 1.0
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ppv(tpr: float, fpr: float, prevalence: float) -> float:
    a = prevalence * tpr
    b = (1 - prevalence) * fpr
    return a / (a + b) if a + b > 0 else float("nan")
