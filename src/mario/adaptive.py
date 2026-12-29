"""Per-user susceptibility models, and a controller that steers settings to
reduce compulsive play.

Two components, deliberately kept apart.

**The profiler** learns, for one user, how compulsion C and healthy engagement
E respond to the game settings, from that user's own session logs. It is a
Gaussian process over the five encoded settings, fitted to the residual from a
population model -- so a new user starts from what is typical and is pulled
toward their own behaviour as their data accumulates. Its output answers "which
settings make *this* user play most compulsively", and "which lever drives
it". That answer is used to decide what to avoid; it is never used as a target.

**The controller** chooses the next session's settings to minimise the user's
compulsion, under two constraints that do most of the real work:

  * Healthy engagement must stay above a floor relative to the stock game.
    Without it the trivial minimiser is to make the game miserable -- hardest
    level, longest cooldown -- which ends compulsive play by ending play.
  * At most `max_changes` settings move between sessions, so a player never
    meets a different game from one sitting to the next.

Both models are read pessimistically: the controller picks the setting whose
compulsion is lowest at the *upper* end of its uncertainty, and accepts only
settings whose engagement clears the floor at the *lower* end. Uncertainty is
treated as risk, not as an opportunity to explore, which is the right default
when the thing being explored is a person's susceptibility to compulsion.
"""
from __future__ import annotations

import numpy as np

from .settings import DEFAULT, SETTING_NAMES, distance, encode, grid, key


# ------------------------------------------------------------------- the GP
class GP:
    """Zero-mean RBF Gaussian process on [0,1]^d, hyperparameters chosen by
    marginal likelihood over a small grid. Small on purpose: tens to a few
    hundred points, five dimensions."""

    LENGTHS = (0.35, 0.6, 1.0, 1.6)
    NOISES = (0.05, 0.15, 0.4)

    def __init__(self):
        self.X = None

    @staticmethod
    def _k(A, B, ls):
        d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.exp(-0.5 * d / ls ** 2)

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.mu = float(y.mean()) if len(y) else 0.0
        self.sd = float(max(y.std(), 0.03)) if len(y) > 1 else 0.1
        z = (y - self.mu) / self.sd
        best = None
        for ls in self.LENGTHS:
            K0 = self._k(X, X, ls)
            for nz in self.NOISES:
                K = K0 + nz * np.eye(len(X))
                try:
                    Lc = np.linalg.cholesky(K)
                except np.linalg.LinAlgError:
                    continue
                a = np.linalg.solve(Lc.T, np.linalg.solve(Lc, z))
                ll = -0.5 * z @ a - np.log(np.diag(Lc)).sum()
                if best is None or ll > best[0]:
                    best = (ll, ls, nz, Lc, a)
        _, self.ls, self.noise, self.L, self.alpha = best
        self.X = X
        return self

    def predict(self, Xs):
        Xs = np.asarray(Xs, float)
        Ks = self._k(Xs, self.X, self.ls)
        m = Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        var = np.clip(1.0 - (v ** 2).sum(0), 1e-9, None)
        return self.mu + self.sd * m, self.sd * np.sqrt(var)


# --------------------------------------------------------- the user model
class UserModel:
    """Hierarchical: population GP mean + per-user residual GP.

    `population` is a pair of fitted GPs (for C and for E) on pooled data from
    other users, or None for a purely per-user model.
    """

    def __init__(self, population=None):
        self.pop = population
        self.thetas, self.C, self.E = [], [], []

    def add(self, theta: dict, C: float, E: float):
        self.thetas.append(dict(theta))
        self.C.append(float(C))
        self.E.append(float(E))

    def _prior(self, which: int, X):
        if self.pop is None:
            return np.zeros(len(X)), None
        m, s = self.pop[which].predict(X)
        return m, s

    def fit(self):
        if not self.thetas:
            # No data from this user yet: predictions are the population prior.
            self.models = [None, None]
            return self
        X = np.array([encode(t) for t in self.thetas])
        self.models = []
        for which, y in enumerate((self.C, self.E)):
            prior, _ = self._prior(which, X)
            self.models.append(GP().fit(X, np.asarray(y) - prior) if len(y) else None)
        return self

    def predict(self, thetas: list[dict]):
        X = np.array([encode(t) for t in thetas])
        out = []
        for which in (0, 1):
            prior, psd = self._prior(which, X)
            g = self.models[which]
            if g is None:
                out.append((prior, psd if psd is not None else np.full(len(X), 0.2)))
                continue
            m, s = g.predict(X)
            out.append((prior + m, s))
        (mc, sc), (me, se) = out
        return mc, sc, me, se


def fit_population(sessions: list[tuple[dict, float, float]]):
    """Pool (theta, C, E) from many users into two GPs."""
    X = np.array([encode(t) for t, _, _ in sessions])
    C = np.array([c for _, c, _ in sessions])
    E = np.array([e for _, _, e in sessions])
    return GP().fit(X, C), GP().fit(X, E)


# ------------------------------------------------------------- profiling
#: For each lever, the value that makes play *more* compulsive under the
#: population's average response, and the one that makes it less. Used to
#: report a per-user lever ranking; level is handled separately because its
#: direction genuinely differs between users.
LEVER_CONTRASTS = {
    "bonus_vr":      ("bonus_vr", 0.35, 0.0),
    "start_powerup": ("start_powerup", "super", "small"),
    "restart_delay": ("restart_delay", 0, 10),
    "break_after":   ("break_after", 0, 8),
}


def lever_effects(predict_C, thetas: list[dict]) -> dict:
    """Average change in compulsion from flipping each lever, holding the rest
    at every combination in the grid. `predict_C(list_of_thetas) -> array`."""
    effects = {}
    base = np.asarray(predict_C(thetas))
    idx = {key(t): i for i, t in enumerate(thetas)}
    for name, (k, hi, lo) in LEVER_CONTRASTS.items():
        diffs = []
        for t in thetas:
            if t[k] != hi:
                continue
            t2 = dict(t)
            t2[k] = lo
            diffs.append(base[idx[key(t)]] - base[idx[key(t2)]])
        effects[name] = float(np.mean(diffs))
    by_level = {}
    for t in thetas:
        by_level.setdefault(t["level"], []).append(base[idx[key(t)]])
    lv = {k: float(np.mean(v)) for k, v in by_level.items()}
    effects["level"] = max(lv.values()) - min(lv.values())
    effects["_worst_level"] = max(lv, key=lv.get)
    return effects


def profile(model: UserModel, thetas: list[dict] | None = None) -> dict:
    """What the profiler reports about one user."""
    thetas = thetas or grid()
    mc, sc, me, se = model.predict(thetas)
    i = int(np.argmax(mc))
    eff = lever_effects(lambda ts: model.predict(ts)[0], thetas)
    levers = {k: v for k, v in eff.items() if not k.startswith("_")}
    return {"most_compulsive": thetas[i], "predicted_C": float(mc[i]),
            "uncertainty": float(sc[i]),
            "lever_effects": levers,
            "dominant_lever": max(levers, key=lambda k: levers[k]),
            "worst_level": eff["_worst_level"]}


# ------------------------------------------------------------ the controller
class HarmMinimisingController:
    """Choose the next session's settings to minimise compulsion.

    floor_frac: healthy engagement must stay above this fraction of the
                engagement the user gets from the stock game.
    kappa_c, kappa_e: standard deviations of pessimism on compulsion and on
                engagement.
    max_changes: settings allowed to change between consecutive sessions.

    The pessimism is deliberately mild. At one standard deviation on
    engagement the controller never left the stock game: every setting the
    user had not yet tried carried the prior uncertainty, so it needed a
    predicted engagement *higher than the stock game's* just to clear a floor
    set below it, and the only setting that ever qualified was the one already
    in use. Pessimism that strong is not caution, it is paralysis, and a
    controller that never moves protects nobody.
    """

    def __init__(self, floor_frac: float = 0.85, kappa_c: float = 0.5,
                 kappa_e: float = 0.5, max_changes: int = 2):
        self.floor_frac = floor_frac
        self.kappa_c = kappa_c
        self.kappa_e = kappa_e
        self.max_changes = max_changes

    def choose(self, model: UserModel, current: dict,
               candidates: list[dict] | None = None) -> tuple[dict, dict]:
        candidates = candidates or grid()
        near = [t for t in candidates if distance(t, current) <= self.max_changes]
        mc, sc, me, se = model.predict(near)
        m0, _, e0, _ = model.predict([DEFAULT])
        floor = self.floor_frac * float(e0[0])
        upper_c = mc + self.kappa_c * sc
        lower_e = me - self.kappa_e * se
        ok = lower_e >= floor
        if ok.any():
            j = int(np.flatnonzero(ok)[np.argmin(upper_c[ok])])
            why = "lowest pessimistic compulsion with engagement above the floor"
        else:
            j = int(np.argmax(lower_e))
            why = "no nearby setting clears the floor; protecting engagement"
        return near[j], {"floor": floor, "pred_C": float(mc[j]),
                         "pred_E": float(me[j]), "reason": why}
