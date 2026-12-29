"""Six proposed retention metrics, computed in one evaluation pass.

These were specified independently of `engagement.py`, and two of them turn out
to be statistics this project already computes under other names. That is
recorded here rather than quietly deduplicated, because knowing a metric is a
rename is part of knowing what the set measures.

    1. dual_churn        -- frustration OR boredom termination      (new)
    2. tail_ratio        -- P90/P50 of score        == score_tail_ratio
    3. payout_volatility -- CV of the step-reward stream   (cf. payout_cv)
    4. clutch_density    -- per-frame near-death density          (new)
    5. hazard_curve      -- lambda(t) per obstacle, not a scalar  (new)
    6. flow_entropy      -- policy entropy over the trajectory    (new)

Metric 6 is the only one of the six that does not read the score distribution
at all. Given that every retention rule tried in this project so far has
collapsed into score dispersion, that independence is the most interesting
property in the set, and `scripts/metrics6.py` tests whether it survives.
"""
from __future__ import annotations

import numpy as np

from .engagement import _f


# ----------------------------------------------------------------- 1. churn
#: Consecutive runs at or below `frustration_frac` of the player's peak before
#: they quit in frustration; consecutive flat-variance runs before they quit in
#: boredom. Free parameters, asserted not fitted, like everything else here.
K_FAIL = 5
K_FLAT = 5
FRUSTRATION_FRAC = 0.20
FLAT_WINDOW = 10
FLAT_EPS = 0.05          # scale-free: window CV below this counts as flatlined


def dual_churn(scores, k_fail: int = K_FAIL, k_flat: int = K_FLAT,
               frustration_frac: float = FRUSTRATION_FRAC,
               window: int = FLAT_WINDOW, flat_eps: float = FLAT_EPS,
               absolute_var: float | None = None,
               sessions: int = 400, rng=None) -> dict:
    """Expected runs per session under frustration-OR-boredom termination.

    The boredom threshold needs care. Specified as a raw variance cut-off,
    `Var(S) < eps_flat`, it is not scale-free: a build averaging 190 points
    with a standard deviation of 44 has a window variance near 2000, while a
    build averaging 10 has one near 9. A single absolute epsilon therefore
    labels every low-scoring build "boring" and every high-scoring one
    "varied", which is a statement about the score axis rather than about
    monotony. The default here is the scale-free form -- the window's
    coefficient of variation -- and `absolute_var` runs the literal version so
    the difference between the two can be seen rather than argued about.

    Returns both the session length and which arm fired, because a mean of 12
    means different things when it is frustration and when it is boredom.
    """
    scores = np.asarray(list(scores), dtype=float)
    if len(scores) < max(window, 4):
        # Fewer runs than the boredom window: the rule cannot fire, and
        # returning the run count would look like a measured session length.
        return {"session_games": float("nan"), "frustration_share": float("nan"),
                "boredom_share": float("nan"), "survived_share": float("nan")}
    rng = rng or np.random.default_rng(0)

    lengths, causes = [], []
    for _ in range(sessions):
        order = rng.permutation(scores)
        peak = 0.0
        c_fail = c_flat = 0
        cause = "survived"
        n = len(order)
        for t, s in enumerate(order, start=1):
            peak = max(peak, s)
            c_fail = c_fail + 1 if s <= frustration_frac * peak else 0

            if t >= window:
                w = order[t - window:t]
                if absolute_var is not None:
                    flat = float(w.var()) < absolute_var
                else:
                    flat = float(w.std() / (abs(w.mean()) + 1e-9)) < flat_eps
                c_flat = c_flat + 1 if flat else 0

            if c_fail >= k_fail:
                n, cause = t, "frustration"
                break
            if c_flat >= k_flat:
                n, cause = t, "boredom"
                break
        lengths.append(n)
        causes.append(cause)

    causes = np.asarray(causes)
    return {"session_games": float(np.mean(lengths)),
            "frustration_share": float((causes == "frustration").mean()),
            "boredom_share": float((causes == "boredom").mean()),
            "survived_share": float((causes == "survived").mean())}


# ------------------------------------------------------------ 2. tail ratio
def tail_ratio(scores) -> float:
    """P90 / P50 of the score distribution.

    Identical to `engagement.episode_metrics`' `score_tail_ratio`, which is
    already an index channel at weight 0.8. Kept under its own name so the
    six-metric table is complete, but it contributes nothing new.
    """
    s = np.asarray(list(scores), dtype=float)
    # Under ten episodes a P90 is not estimable. The index's own version
    # returns 1.0 here, which then reads downstream as a real measurement of
    # a perfectly flat distribution; NaN says "not computable", which is what
    # is actually true and what the scoring pass knows how to handle.
    if len(s) < 10:
        return float("nan")
    med = float(np.median(s))
    return float(np.percentile(s, 90) / med) if med > 0 else float("nan")


# ------------------------------------------------------ 3. payout volatility
def payout_volatility(episodes: list[dict]) -> dict:
    """CV of the reward stream, over steps and over episode totals.

    The per-step form is dominated by the survival drip: on the vanilla build
    the agent collects `step_reward` on every frame and a payout on roughly one
    frame in forty, so the mean is small, the distribution is a spike at
    `step_reward` with a sparse tail, and the CV mostly reports how often pipes
    are cleared. The per-payout form -- `engagement.payout_cv` -- is the one
    that isolates the reinforcement schedule. Both are returned.
    """
    steps, totals, payouts = [], [], []
    for ep in episodes:
        r = ep.get("rewards")
        if r is None:
            continue
        r = np.asarray(r, dtype=float)
        steps.append(r)
        totals.append(float(r.sum()))
        for info in ep["infos"]:
            if _f(info, "scored", False):
                payouts.append(float(_f(info, "payout", 0.0) or 0.0))
    if not steps:
        return {"cv_step": 0.0, "cv_episode": 0.0, "cv_payout": 0.0}
    allr = np.concatenate(steps)
    tot = np.asarray(totals, dtype=float)
    pay = np.asarray(payouts, dtype=float)
    cv = lambda x: float(x.std() / (abs(x.mean()) + 1e-9)) if len(x) else 0.0
    return {"cv_step": cv(allr), "cv_episode": cv(tot), "cv_payout": cv(pay)}


# -------------------------------------------------------- 4. clutch density
def clutch_density(episodes: list[dict], delta_px: float = 5.0,
                   delta_frac: float = 0.15) -> dict:
    """Fraction of frames spent within a hair of a lethal edge, and survived.

    Two thresholds, for the same reason the near-miss band is expressed as a
    fraction of the fatal margin: a fixed 5 px means something very different
    in a 150 px gap and an 80 px one, so a pixel threshold silently ranks
    builds by gap size. `delta_frac` is the scale-free version.

    Frames on which the bird actually dies are excluded --- the metric is about
    surviving the moment, not about dying in it.
    """
    near_px = near_fr = total = 0
    for ep in episodes:
        for info in ep["infos"]:
            if _f(info, "died", False):
                continue
            m = _f(info, "margin", None)
            if m is None:
                continue
            total += 1
            if 0.0 < float(m) <= delta_px:
                near_px += 1
            mf = _f(info, "margin_frac", 1.0)
            if 0.0 < float(mf) <= delta_frac:
                near_fr += 1
    if not total:
        return {"clutch_px": 0.0, "clutch_frac": 0.0, "frames": 0}
    return {"clutch_px": near_px / total, "clutch_frac": near_fr / total,
            "frames": total}


# --------------------------------------------------------- 5. hazard curve
def hazard_curve(scores, died=None, max_t: int = 30) -> dict:
    """lambda(t): P(die at obstacle t | reached obstacle t).

    `engagement.hazard_per_pipe` collapses this to one number, deaths over
    pipes cleared, which cannot distinguish a game that kills you at the first
    pipe from one that kills you uniformly. The shape is the point: a spike at
    t = 1, 2 is a frustration wall, a flat curve is the arcade ideal.

    `died` marks which episodes ended in a collision. An episode that hit the
    step limit instead is *right-censored*: the player reached obstacle t and
    did not die there, so it belongs in the denominator and must be kept out
    of the numerator. Without that distinction a strong agent timing out at
    the cap registers as a wall of deaths at exactly the cap, which is an
    artefact of `max_steps` and not a property of the build.

    Returned alongside the curve are the two summaries that make it usable in
    a table -- the early-to-late hazard ratio, and the flatness of the curve
    over its support.
    """
    s = np.asarray(list(scores), dtype=float)
    d = (np.ones(len(s), dtype=bool) if died is None
         else np.asarray(list(died), dtype=bool))
    if len(s) == 0:
        return {"curve": [], "early_ratio": float("nan"), "early_excess": 0.0,
                "flatness": 0.0, "support": 0}

    # Obstacle-by-obstacle is the natural unit only while scores are small.
    # A competent agent on an easy build dies around obstacle 600, so the
    # first thirty rates are all exactly zero and the curve says nothing. The
    # bins therefore span the range where deaths actually happen, which also
    # makes two builds with very different score scales comparable.
    top = float(np.percentile(s, 90)) if len(s) >= 4 else float(s.max())
    if top <= max_t:
        edges = np.arange(0, max(int(top) + 2, 5), 1.0)
    else:
        edges = np.linspace(0.0, top, 21)

    lam = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        reached = float((s >= lo).sum())
        if reached < 5:            # too few episodes to estimate a rate
            break
        deaths = float(((s >= lo) & (s < hi) & d).sum())
        lam.append(deaths / reached)
    lam = np.asarray(lam, dtype=float)
    if len(lam) < 4:
        return {"curve": [round(float(x), 4) for x in lam],
                "early_ratio": float("nan"), "early_excess": 0.0,
                "flatness": 0.0, "support": len(lam)}

    early = float(lam[:2].mean())
    late = float(lam[2:].mean())
    # The ratio is the intuitive form but it divides by a rate that is often
    # legitimately zero, and 1e-9 in the denominator turns that into 1e9 --
    # which is what made this the single noisiest number in the first pass
    # (bootstrap s.d. of 665,496 against a between-build spread of 4.7).
    # Report it only where the denominator is real, and carry the bounded
    # difference as the number that always means something.
    ratio = early / late if late > 1e-3 else float("nan")
    return {"curve": [round(float(x), 4) for x in lam],
            "early_ratio": ratio,
            "early_excess": early - late,
            # Flatness as the CV of the hazard over its support: 0 is the
            # perfectly uniform arcade curve, large is spiky.
            "flatness": float(lam.std() / (lam.mean() + 1e-9)),
            "support": len(lam)}


# ---------------------------------------------------------- 6. flow entropy
def cache_entropy(policy, episodes: list[dict], norm=None) -> None:
    """Attach per-frame policy entropy (bits) to each episode, in place."""
    import torch
    if policy is None:
        return
    with torch.no_grad():
        for ep in episodes:
            x = np.asarray(ep["obs"], dtype=np.float32)
            if len(x) == 0:
                ep["_ent"] = np.zeros(0)
                continue
            if norm is not None:
                x = norm(x)
            logits = policy(torch.as_tensor(x))[0]
            logp = torch.log_softmax(logits, dim=-1)
            h = -(logp.exp() * logp).sum(-1) / np.log(2.0)   # nats -> bits
            ep["_ent"] = h.numpy()


def empirical_action_entropy(episodes: list[dict], n_actions: int = 2,
                             window: int = 60, lo: float = 0.3,
                             hi: float = 0.7) -> dict:
    """Entropy of the *realised* action stream, in a sliding window.

    `flow_entropy` reads the policy's action distribution, which needs a
    trained network with probabilities to expose. Two situations here have
    neither: the scripted controllers are deterministic, and a human player
    has no distribution at all --- only a sequence of button presses. This
    version measures the same idea from what is actually observable.

    It is not the same quantity. Policy entropy is uncertainty at a decision;
    this is variability of behaviour over a window. A controller that
    alternates two actions in a rigid pattern scores high here and zero there.
    Both are reported where both exist, precisely so the gap can be seen.

    Normalised by log2(`n_actions`) so that a two-action game and a
    three-action game land on the same 0-1 scale.
    """
    norm_const = np.log2(max(n_actions, 2))
    vals = []
    for ep in episodes:
        a = np.asarray(ep["actions"], dtype=int).ravel()
        # Short episodes used to be skipped outright, which returned NaN for a
        # whole batch of them -- an untrained agent dies in forty frames, so
        # the metric silently vanished exactly where it was most needed. Fall
        # back to the episode's own length instead, down to a floor where an
        # entropy estimate still means something.
        w_len = min(window, len(a))
        if w_len < 10:
            continue
        for s in range(0, len(a) - w_len + 1, max(w_len // 2, 1)):
            w = a[s:s + w_len]
            counts = np.bincount(w, minlength=n_actions).astype(float)
            p = counts / counts.sum()
            p = p[p > 0]
            vals.append(float(-(p * np.log2(p)).sum() / norm_const))
    if not vals:
        return {"mean_bits": float("nan"), "flow_share": float("nan")}
    v = np.asarray(vals)
    return {"mean_bits": float(v.mean()),
            "flow_share": float(((v >= lo) & (v <= hi)).mean())}


def flow_entropy(policy, episodes: list[dict], norm=None, n_actions: int = 2,
                 lo: float = 0.3, hi: float = 0.7) -> dict:
    """Shannon entropy of the policy's action distribution, in bits.

    The one metric in the set that does not read the score distribution. It
    asks what the *decision* looked like: near 0 bits the action was never in
    doubt, near 1 bit (for two actions) the policy was indifferent. The claimed
    flow channel is the band between.

    Read the numbers with the obvious caveat attached: this is the agent's
    uncertainty, not a player's. A policy can be confident on a state a human
    would find agonising, and the mapping between the two is exactly the thing
    no synthetic method here can supply.
    """
    if policy is None and not any("_ent" in ep for ep in episodes):
        return {"mean_bits": float("nan"), "flow_share": float("nan"),
                "p10": float("nan"), "p90": float("nan")}
    ent = []
    # A bootstrap resamples the same episodes hundreds of times, and a forward
    # pass per resample would dominate the run. `cache_entropy` stores the
    # per-frame entropy on the episode once; this reads it back.
    todo = [ep for ep in episodes if "_ent" not in ep]
    if todo:
        cache_entropy(policy, todo, norm=norm)
    for ep in episodes:
        e = ep.get("_ent")
        if e is not None and len(e):
            ent.append(np.asarray(e, dtype=np.float64))
    if not ent:
        return {"mean_bits": float("nan"), "flow_share": float("nan"),
                "p10": float("nan"), "p90": float("nan")}
    h = np.concatenate(ent) / np.log2(max(n_actions, 2))
    return {"mean_bits": float(h.mean()),
            "flow_share": float(((h >= lo) & (h <= hi)).mean()),
            "p10": float(np.percentile(h, 10)),
            "p90": float(np.percentile(h, 90))}


# ------------------------------------------------------------- one pass
def all_six(episodes: list[dict], policy=None, norm=None, rng=None,
            n_actions: int = 2) -> dict:
    """Every metric above, from one batch of rollouts."""
    scores, died = [], []
    for ep in episodes:
        scores.append(sum(1 for i in ep["infos"] if _f(i, "scored", False)))
        # An episode that ended without a collision hit the step limit. On an
        # easy build a competent agent does this every time, which pins the
        # score to a constant set by `max_steps` and silently zeroes every
        # statistic computed from the score distribution.
        died.append(bool(ep["infos"] and _f(ep["infos"][-1], "died", False)))

    churn = dual_churn(scores, rng=rng)
    churn_abs = dual_churn(scores, absolute_var=25.0, rng=rng)
    vol = payout_volatility(episodes)
    clutch = clutch_density(episodes)
    haz = hazard_curve(scores, died)
    flow = flow_entropy(policy, episodes, norm=norm, n_actions=n_actions)
    beh = empirical_action_entropy(episodes, n_actions=n_actions)

    censored = 1.0 - (float(np.mean(died)) if died else 1.0)
    return {
        "mean_score": float(np.mean(scores)) if scores else 0.0,
        "score_cv": float(np.std(scores) / (np.mean(scores) + 1e-9)) if scores else 0.0,
        "censored_share": censored,
        # 1
        "churn_games": churn["session_games"],
        "churn_frustration": churn["frustration_share"],
        "churn_boredom": churn["boredom_share"],
        "churn_games_absvar": churn_abs["session_games"],
        "churn_boredom_absvar": churn_abs["boredom_share"],
        # 2
        "tail_ratio": tail_ratio(scores),
        # 3
        "cv_step": vol["cv_step"],
        "cv_episode": vol["cv_episode"],
        "cv_payout": vol["cv_payout"],
        # 4
        "clutch_px": clutch["clutch_px"],
        "clutch_frac": clutch["clutch_frac"],
        # 5
        "hazard_early_ratio": haz["early_ratio"],
        "hazard_early_excess": haz["early_excess"],
        "hazard_flatness": haz["flatness"],
        "hazard_support": haz["support"],
        "hazard_curve": haz["curve"],
        # 6
        "flow_bits": flow["mean_bits"],
        "flow_share": flow["flow_share"],
        "behav_bits": beh["mean_bits"],
        "behav_share": beh["flow_share"],
        "episodes": len(scores),
    }


# --------------------------------------------------------- scoring the set
#: The metrics that get scored. Diagnostic breakdowns -- which churn arm
#: fired, the hazard curve itself, censoring -- are reported but not ranked.
SCORED = ["churn_games", "tail_ratio", "cv_step", "cv_payout", "clutch_px",
          "clutch_frac", "hazard_early_excess", "hazard_flatness",
          "flow_bits", "flow_share", "behav_bits", "behav_share"]


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() < 1e-12 or b[ok].std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def discriminability(rows: dict, boots: dict, names: list, keys=None) -> dict:
    """Between-build spread over the metric's own bootstrap spread.

    The same ratio the null-band test uses, and for the same reason: a number
    that differs between two builds by less than its own error bar has not
    distinguished them. Below 1 the metric cannot separate the builds at all;
    2 or more is a usable instrument.
    """
    keys = keys or SCORED
    out = {}
    for k in keys:
        vals = np.asarray([rows[n].get(k, np.nan) for n in names], dtype=float)
        if not np.isfinite(vals).all():
            out[k] = float("nan")
            continue
        within = float(np.mean([boots[n].get(k, np.nan) for n in names]))
        out[k] = float(vals.std()) / (within + 1e-12)
    return out


def redundancy(rows: dict, names: list, keys=None, against: str = "score_cv") -> dict:
    """How much of each metric is already carried by another one.

    Two numbers per metric: its correlation with score dispersion, which is
    what every retention rule in this project has so far turned out to be, and
    its largest absolute correlation with any other metric in the set.
    """
    keys = keys or SCORED
    base = [rows[n].get(against, np.nan) for n in names]
    mat = {k: [rows[n].get(k, np.nan) for n in names] for k in keys}
    out = {}
    for k in keys:
        worst, partner = 0.0, "-"
        for j in keys:
            if j == k:
                continue
            c = abs(_corr(mat[k], mat[j]))
            if c > worst:
                worst, partner = c, j
        out[k] = {"r_score_cv": round(_corr(mat[k], base), 3),
                  "worst_r": round(worst, 3), "partner": partner}
    return out


def verdict(disc: dict, red: dict, keys=None,
            min_disc: float = 1.0, max_r_cv: float = 0.9,
            max_r_set: float = 0.95) -> tuple[list, list]:
    """Keep / drop, on the two tests above. Returns (keep, drop).

    A metric is dropped if it cannot separate the builds, if it restates score
    dispersion, or if it duplicates another metric in the set. Nothing here is
    a judgement about whether the *idea* is good --- only about whether this
    implementation of it, on these builds, measures anything the rest does not.
    """
    keys = keys or SCORED
    keep, drop = [], []
    for k in keys:
        d, r = disc.get(k, float("nan")), red.get(k, {})
        if d != d:
            drop.append((k, "not computable"))
        elif d < min_disc:
            drop.append((k, f"cannot separate builds (ratio {d:.2f})"))
        elif abs(r.get("r_score_cv", 0.0)) > max_r_cv:
            drop.append((k, f"restates score dispersion (r {r['r_score_cv']:+.2f})"))
        else:
            keep.append((k, d, r.get("r_score_cv", 0.0)))

    # Duplicate pairs are mutual, so testing each metric independently drops
    # *both* halves and loses the measurement entirely -- the first pass threw
    # away cv_step and cv_payout together at r = 0.999, and both clutch
    # variants at 0.974. A duplicated pair should cost one metric, not two:
    # keep whichever separates the builds better and drop the other.
    survivors = {k for k, _, _ in keep}
    for k, d, rcv in sorted(keep, key=lambda t: t[1]):
        r = red.get(k, {})
        partner = r.get("partner")
        if (k in survivors and r.get("worst_r", 0.0) > max_r_set
                and partner in survivors and disc.get(partner, 0.0) >= d):
            survivors.discard(k)
            drop.append((k, f"duplicate of {partner} (r {r['worst_r']:.2f}), "
                            f"which separates better"))
    keep = [t for t in keep if t[0] in survivors]
    keep.sort(key=lambda t: -t[1])
    return keep, drop
