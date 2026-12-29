"""The addictive-feature probe (our extension beyond the paper).

The paper stops at "does the agent play like the human?". This module asks the
next question: *given* an agent that plays like a human, what does changing a
design lever do to the shape of the experience?

One caveat up front, because it governs how any of these numbers may be
reported. An RL agent has no craving, no boredom and no free time. What it can
measure is the **structure of the risk-and-reward stream** a design produces --
how often a win arrives, how unpredictable it is, how close the near-misses
are, how abruptly a run ends. Those structural properties are the mechanisms
the behavioural literature associates with compulsive play (variable-ratio
reinforcement, near-miss effects, challenge-skill balance). So the index below
is a **proxy for addictive potential, not a measurement of addiction**, and it
is only meaningful as a *relative* comparison between builds of the same game.
Validating it against human session data is the obvious next study.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


#: Weights of the composite index. Each is signed so that a positive weight
#: means "more of this is associated with more compulsive play" in the
#: behavioural literature. They are deliberately exposed rather than baked in,
#: because the weighting is the most contestable part of the whole method.
DEFAULT_WEIGHTS: dict[str, float] = {
    "near_miss_rate":     1.0,   # near-misses recruit reward circuitry like wins
    "payout_cv":          1.0,   # variable-ratio reinforcement resists extinction
    "near_death_ratio":   0.8,   # "I was one tap away" drives the immediate retry
    "score_tail_ratio":   0.8,   # a rare huge run keeps the ceiling feeling open
    "session_cv":         0.5,   # unpredictable session length, same mechanism
    "mean_clearance":     0.5,   # play that lives on the edge is higher-arousal
    "hazard_per_pipe":   -0.4,   # too punishing and the player quits instead
    "progression_slope":  0.4,   # visible competence growth sustains engagement
}


@dataclass
class EngagementReport:
    metrics: dict
    index: float
    weights: dict

    def row(self) -> dict:
        return {**{k: round(v, 4) for k, v in self.metrics.items()},
                "addictiveness_index": round(self.index, 4)}


# --------------------------------------------------------------------- metrics
def _f(info, key, default=None):
    """Read a per-step field from either a Flappy Bird `StepInfo` dataclass or a
    Hill Climb Racing info dict. The two games emit the same field names; only
    the container differs, and this module is worth sharing between them."""
    if isinstance(info, dict):
        return info.get(key, default)
    return getattr(info, key, default)


def episode_metrics(episodes: list[dict], near_death_frames: int = 25) -> dict:
    """Raw behavioural statistics from a batch of rollouts.

    `episodes` is what `trainer.rollout_policy` returns: each entry carries the
    observation sequence, the action sequence, and the per-step `StepInfo`.
    """
    scores, frames, clearances, payouts = [], [], [], []
    near_misses = 0
    scored_events = 0
    near_deaths = 0
    deaths = 0
    censored = 0

    for ep in episodes:
        infos = ep["infos"]
        frames.append(len(infos))
        # An episode that ended without a collision hit `max_steps`. Its score
        # is then a property of the step cap rather than of the build, and
        # every statistic taken from the score distribution degenerates: an
        # easy build where a competent agent never dies reports zero variance,
        # a tail ratio of exactly 1.0 and a flat progression slope. Two rows
        # of the first trained sweep were censored this way. Counting them is
        # the difference between a dull build and an unloseable one.
        if not (infos and _f(infos[-1], "died", False)):
            censored += 1
        ep_score = 0
        for info in infos:
            if _f(info, "scored", False):
                scored_events += 1
                ep_score += 1
                clearances.append(_f(info, "clearance", 1.0))
                payouts.append(_f(info, "payout", 0.0))
                if _f(info, "near_miss", False):
                    near_misses += 1
            if _f(info, "died", False):
                deaths += 1
                # A death shortly after a score is the "so close" death: the
                # player had just been rewarded and lost it immediately.
                if _f(info, "frames_since_score", 10**9) <= near_death_frames:
                    near_deaths += 1
        scores.append(ep_score)

    scores = np.asarray(scores, dtype=float)
    frames = np.asarray(frames, dtype=float)
    payouts = np.asarray(payouts, dtype=float)
    clearances = np.asarray(clearances, dtype=float)

    total_pipes = float(scores.sum())
    mean_score = float(scores.mean()) if len(scores) else 0.0

    # Heavy tail: how much better the best decile is than the median run. A
    # game where the occasional run is far above typical keeps the ceiling
    # feeling reachable.
    if len(scores) >= 10 and np.median(scores) > 0:
        score_tail_ratio = float(np.percentile(scores, 90) / max(np.median(scores), 1e-6))
    else:
        score_tail_ratio = 1.0

    # Competence growth across the batch, normalised so it is comparable
    # between a build where players reach 5 and one where they reach 50.
    if len(scores) >= 4 and mean_score > 0:
        slope = float(np.polyfit(np.arange(len(scores)), scores, 1)[0])
        progression_slope = slope * len(scores) / mean_score
    else:
        progression_slope = 0.0

    retention = expected_session_games(scores)

    return {
        "mean_score": mean_score,
        "mean_session_games": retention["mean_session_games"],
        "retention_valid": float(retention["valid"]),
        "mean_session_frames": float(frames.mean()) if len(frames) else 0.0,
        "session_cv": float(frames.std() / (frames.mean() + 1e-9)) if len(frames) else 0.0,
        "near_miss_rate": near_misses / scored_events if scored_events else 0.0,
        "mean_clearance": float(clearances.mean()) if len(clearances) else 0.0,
        "payout_cv": float(payouts.std() / (abs(payouts.mean()) + 1e-9)) if len(payouts) else 0.0,
        "payout_entropy": _entropy(payouts),
        "hazard_per_pipe": deaths / total_pipes if total_pipes > 0 else 1.0,
        "near_death_ratio": near_deaths / deaths if deaths else 0.0,
        "score_tail_ratio": score_tail_ratio,
        "progression_slope": progression_slope,
        "censored_share": censored / len(scores) if len(scores) else 0.0,
        "episodes": int(len(scores)),
    }


# --------------------------------------------------------------- retention
#: A player is taken to quit after this many consecutive runs that fall to a
#: fraction `alpha` of their own best. Both numbers are asserted from the
#: frustration literature, not fitted -- they are free parameters exactly like
#: the index weights, and moving them moves the answer.
CHURN_ALPHA = 0.20
CHURN_STREAK = 5
#: The rule cannot fire before this many runs. Without it a session that opens
#: with one lucky run and then two zeros "churns" at episode 3, which says
#: nothing about the build.
CHURN_WARMUP = 3


#: How many recent runs the "recent" anchor averages over.
CHURN_WINDOW = 8


def session_length(scores, alpha: float = CHURN_ALPHA,
                   streak: int = CHURN_STREAK,
                   warmup: int = CHURN_WARMUP,
                   anchor: str = "recent",
                   window: int = CHURN_WINDOW) -> int:
    """How many runs a frustration-driven player plays before quitting.

    A run far below what the player expects is a disappointment; `streak` of
    them in a row and they stop. What they *expect* is the whole question, and
    the two options behave very differently:

    ``anchor="peak"``
        Expectation is the best run so far, as originally proposed. This ratchets
        monotonically and is set by the tail of the distribution, so a single
        lucky run permanently raises the bar. Measured on our builds it makes
        high-variance designs churn and uniformly-mediocre ones never churn --
        it is close to an inverted coefficient of variation, and it scores the
        deliberately-boring build as maximally retentive. Kept because it is
        the version in the literature-facing write-up, and because showing the
        failure needs the option.

    ``anchor="recent"`` (default)
        Expectation is the median of the last `window` runs. "Much worse than I
        have been doing lately" is both what the frustration literature
        describes and what survives contact with the data.
    """
    scores = [float(s) for s in scores]
    lows = 0
    for i, s in enumerate(scores, start=1):
        if anchor == "peak":
            bar = alpha * max(scores[:i])
        else:
            past = scores[max(0, i - 1 - window):i - 1]
            bar = alpha * float(np.median(past)) if past else 0.0
        if i > warmup and bar > 0 and s <= bar:
            lows += 1
            if lows >= streak:
                return i
        else:
            lows = 0
    return len(scores)


def hazard_session_length(scores, sensitivity: float = 3.0,
                          baseline_quit: float = 0.01, memory: float = 0.3,
                          rng=None, sessions: int = 400) -> float:
    """Expected games per session under a disappointment-driven quit hazard.

    The streak rule in `session_length` turned out to be close to an inverted
    coefficient of variation: it fires on a *sequence* of runs falling below a
    ratchet, so a player who is uniformly mediocre never triggers it while one
    who occasionally does very well always does. That is backwards, because
    occasional large wins are the canonical retention mechanism.

    This replaces the cliff with a survival model. The player holds an
    exponentially-weighted expectation of their own score; after each run,

        disappointment  d = max(0, (E - s) / (E + 1))
        quit hazard     h = baseline_quit + sensitivity * d

    and they stop with probability h. A run that meets or beats expectation
    contributes no disappointment, so a build that keeps delivering keeps the
    player. There is no ratchet and no streak counter, so a single lucky run
    cannot poison the rest of the session.

    `sensitivity` is still a free parameter that cannot be fitted without human
    data. It is not defended here -- `retention_curve` sweeps it and reports
    whether the *ranking* of builds survives the choice, which is the only claim
    that can be made without telemetry.
    """
    scores = np.asarray(list(scores), dtype=float)
    if len(scores) < 4:
        return float(len(scores))
    rng = rng or np.random.default_rng(0)
    out = []
    for _ in range(sessions):
        order = rng.permutation(scores)
        expectation = float(order[0])
        n = 0
        for s in order:
            n += 1
            d = max(0.0, (expectation - s) / (expectation + 1.0))
            h = min(1.0, baseline_quit + sensitivity * d)
            if rng.random() < h:
                break
            expectation = (1 - memory) * expectation + memory * float(s)
        out.append(n)
    return float(np.mean(out))


def retention_curve(builds: dict, sensitivities=(1.0, 2.0, 3.0, 5.0, 8.0),
                    rng=None) -> dict:
    """Session length per build across the free parameter, plus rank stability.

    `builds` maps a build name to its per-episode scores. A retention number is
    only worth reporting if the *order* it puts builds in does not depend on a
    constant nobody can fit, so this returns Kendall's tau between the ranking
    at each sensitivity and the ranking at the next one. Tau near 1 across the
    range means the ordering is a property of the builds; tau bouncing around
    means it is a property of the parameter.
    """
    rng = rng or np.random.default_rng(0)
    names = list(builds)
    table = {}
    for k in sensitivities:
        table[k] = {n: hazard_session_length(builds[n], sensitivity=k, rng=rng)
                    for n in names}

    def ranks(d):
        order = sorted(names, key=lambda n: -d[n])
        return {n: i for i, n in enumerate(order)}

    taus = []
    ks = list(sensitivities)
    for a, b in zip(ks, ks[1:]):
        ra, rb = ranks(table[a]), ranks(table[b])
        conc = disc = 0
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                s = (ra[x] - ra[y]) * (rb[x] - rb[y])
                conc += s > 0
                disc += s < 0
        taus.append((conc - disc) / max(conc + disc, 1))
    return {"table": table, "sensitivities": ks,
            "rank_tau": [round(t, 3) for t in taus],
            "min_tau": round(min(taus), 3) if taus else 1.0}


def expected_session_games(scores, sessions: int = 200, rng=None, **kw) -> dict:
    """Mean runs-per-session, bootstrapped from one batch of episode scores.

    The obvious implementation -- play 100 sessions of up to 100 runs each --
    costs 10,000 episodes per build, which at seven seconds an episode is
    nineteen hours for a single row of the sweep. Since the rule only reads the
    *sequence of scores*, resampling the scores we already have gives the same
    statistic for free, and the spread across resamples is the error bar the
    single-number version does not have.

    `valid` is False when the scores are too degenerate for the rule to mean
    anything: if a player almost never scores, every session churns at the
    warm-up and the number reports the rule rather than the build.
    """
    scores = np.asarray(list(scores), dtype=float)
    if len(scores) < 4:
        return {"mean_session_games": float(len(scores)), "sd_session_games": 0.0,
                "valid": False, "reason": "too few episodes"}
    rng = rng or np.random.default_rng(0)
    n = max(len(scores), 40)
    lengths = [session_length(rng.choice(scores, size=n, replace=True), **kw)
               for _ in range(sessions)]
    lengths = np.asarray(lengths, dtype=float)

    nonzero = float((scores > 0).mean())
    valid = nonzero >= 0.25 and float(scores.max()) >= 2
    return {
        "mean_session_games": round(float(lengths.mean()), 3),
        "sd_session_games": round(float(lengths.std()), 3),
        "churn_rate": round(float((lengths < n).mean()), 3),
        "valid": bool(valid),
        "reason": "" if valid else
                  f"only {nonzero:.0%} of runs score and the best is "
                  f"{scores.max():.0f}; the rule fires on failure, not on design",
    }


def _entropy(values: np.ndarray, bins: int = 12) -> float:
    """Shannon entropy of the payout distribution, in bits.

    A fixed schedule pays the same amount every time and scores 0; a
    variable-ratio schedule spreads its payouts and scores higher.
    """
    if len(values) < 2 or np.allclose(values, values[0]):
        return 0.0
    hist, _ = np.histogram(values, bins=bins)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


# ----------------------------------------------------------------- the index
def population_index(rows: list[dict], weights: dict | None = None,
                     index_key: str = "addictiveness_index") -> list[dict]:
    """Score every build in a sweep against the spread of the sweep itself.

    Each metric is z-scored across all the builds measured, then combined with
    the signed weights. Standardising against the population rather than
    against the baseline build matters: several of these metrics are legitimately
    *zero* in the stock game -- a fixed payout schedule has a payout CV of
    exactly 0 -- and a fractional change from zero saturates at whatever clip
    you pick, which made every variable-ratio setting score identically no
    matter how different they were.

    The index is therefore in units of sweep standard deviations, and is only
    comparable within one sweep. That is the honest scope of the measure.
    """
    w = weights or DEFAULT_WEIGHTS
    keys = [k for k in w if any(k in r for r in rows)]
    stats = {}
    for k in keys:
        vals = np.asarray([float(r.get(k, 0.0)) for r in rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        stats[k] = (float(vals.mean()), float(vals.std()) or 1.0)

    denom = sum(abs(w[k]) for k in keys) or 1.0
    out = []
    for r in rows:
        total = 0.0
        for k in keys:
            mu, sd = stats[k]
            total += w[k] * (float(r.get(k, mu)) - mu) / sd
        out.append({**r, index_key: round(total / denom, 4)})
    return out


def addictiveness_index(metrics: dict, baseline: dict | None = None,
                        weights: dict | None = None,
                        scale: dict | None = None) -> float:
    """Score a single build.

    Prefer `population_index` when scoring a whole sweep. This one is for the
    one-off case: comparing two named builds. With a `baseline` each metric is
    expressed as a change from baseline divided by `scale[metric]` -- the spread
    the metric is expected to have. `scale` defaults to the larger of the
    baseline value and a small floor, so a metric that is zero at baseline still
    produces a finite, non-saturating number.
    """
    w = weights or DEFAULT_WEIGHTS
    total = 0.0
    for key, weight in w.items():
        value = metrics.get(key, 0.0)
        if baseline is not None:
            base = baseline.get(key, 0.0)
            spread = (scale or {}).get(key) or max(abs(base), 0.1)
            value = float(np.clip((value - base) / spread, -3.0, 3.0))
        total += weight * value
    return total / sum(abs(x) for x in w.values())


def report(episodes: list[dict], baseline: dict | None = None,
           weights: dict | None = None) -> EngagementReport:
    m = episode_metrics(episodes)
    return EngagementReport(m, addictiveness_index(m, baseline, weights),
                            weights or DEFAULT_WEIGHTS)


# ------------------------------------------------------------------ attribution
def attribute(sweep_rows: list[dict], lever: str, index_key: str = "addictiveness_index") -> dict:
    """Effect size of one lever, from the rows of a one-lever-at-a-time sweep.

    Reports the range the lever moves the index over, the direction, and a rank
    correlation between the lever's value and the index -- which is what says
    whether the relationship is monotone or has an interior optimum. An interior
    optimum is the interesting case: it means the lever is tuned, not maximised.
    """
    rows = [r for r in sweep_rows if r.get("lever") == lever]
    if len(rows) < 2:
        return {"lever": lever, "n": len(rows)}
    xs = np.asarray([float(r["value"]) for r in rows])
    ys = np.asarray([float(r[index_key]) for r in rows])
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]

    rx = np.argsort(np.argsort(xs)).astype(float)
    ry = np.argsort(np.argsort(ys)).astype(float)
    rho = float(np.corrcoef(rx, ry)[0, 1]) if len(xs) > 2 and ry.std() > 0 else 0.0
    best = int(np.argmax(ys))

    return {
        "lever": lever,
        "n": len(rows),
        "effect_size": round(float(ys.max() - ys.min()), 4),
        "best_value": float(xs[best]),
        "best_index": round(float(ys[best]), 4),
        "spearman_rho": round(rho, 4),
        "monotone": abs(rho) > 0.8,
        "interior_optimum": 0 < best < len(xs) - 1,
    }


# ------------------------------------------------- the synthetic playtester
#: Coefficients of the synthetic player's quit hazard. They are asserted from
#: the behavioural literature, not fitted -- exactly like the index weights --
#: and `player_retention_curve` sweeps them to report whether the ranking they
#: produce is a property of the builds or of the coefficients.
#:
#: Sign convention: a positive coefficient makes the player MORE likely to
#: stop. Disappointment and fatigue push a session toward ending; the three
#: "almost" channels pull against it, which is why they are negative.
PLAYER_HAZARD = {
    "baseline":      0.010,   # h0: the chance of stopping for reasons outside the game
    "disappointment": 3.00,   # run fell below what this player had come to expect
    "fatigue":        0.004,  # per run played, the session gets harder to sustain
    "near_miss":     -0.180,  # passes taken within a whisker of the pipe
    "jackpot":       -0.220,  # a payout far above the run's typical one
    "near_death":    -0.250,  # died immediately after scoring: the "so close" loss
}


def episode_experience(episodes: list[dict], near_death_frames: int = 25) -> list[dict]:
    """Per-episode experience features, as a synthetic player would feel them.

    `episode_metrics` aggregates a batch into one row, which is the right unit
    for the index but the wrong one for a retention model: a player quits or
    continues after each individual run, on the strength of how *that* run
    went. This returns one record per run.

    The three "almost" channels are the ones that make this model something
    other than a restatement of score variance. A run can be short and still
    be gripping if it ended a frame after a payout, and long and still be dull
    if nothing in it came close to anything.
    """
    out = []
    for ep in episodes:
        infos = ep["infos"]
        score = 0
        near = 0
        payouts = []
        near_death = 0.0
        for info in infos:
            if _f(info, "scored", False):
                score += 1
                payouts.append(float(_f(info, "payout", 0.0) or 0.0))
                if _f(info, "near_miss", False):
                    near += 1
            if _f(info, "died", False):
                if _f(info, "frames_since_score", 10**9) <= near_death_frames:
                    near_death = 1.0
        pay = np.asarray(payouts, dtype=float)
        # A jackpot is a payout well above what this run was otherwise paying,
        # which is what a variable-ratio schedule manufactures and a fixed one
        # cannot. On a flat schedule every payout equals the mean, so this is
        # zero by construction rather than by accident.
        if len(pay) >= 3 and pay.mean() > 0:
            jackpot = float((pay > 2.0 * pay.mean()).mean())
        else:
            jackpot = 0.0
        out.append({
            "score": float(score),
            "near_miss_rate": near / score if score else 0.0,
            "jackpot_rate": jackpot,
            "near_death": near_death,
            "frames": float(len(infos)),
        })
    return out


def player_session_length(episodes: list[dict], coeffs: dict | None = None,
                          memory: float = 0.3, rng=None,
                          sessions: int = 400) -> float:
    """Expected runs per session under the multi-channel synthetic playtester.

    The single-channel model this replaces -- quit hazard driven only by how
    far a run fell below the player's own expectation -- turned out to measure
    the coefficient of variation of the score distribution and nothing else
    (r = -0.92 against `session_cv`). That is structural: any rule that defines
    frustration purely as "worse than I expected of myself" has an expected
    disappointment proportional to score dispersion, so it can be read off the
    index rather than simulated.

    A stand-in for playtest telemetry has to carry information the index does
    not already hold, so this model lets the run's *texture* push back against
    its score. The hazard after run i is

        h = h0 + a*disappointment + f*i - n*near_miss - j*jackpot - c*near_death

    clipped to [0, 1]. The last three terms are the behavioural near-miss
    effect: an outcome that fell just short is more motivating than a
    comfortable one, not less. A build that manufactures those moments holds
    the player through runs that a score-only model would have them quit on.
    """
    coeffs = {**PLAYER_HAZARD, **(coeffs or {})}
    feats = episode_experience(episodes)
    if len(feats) < 4:
        return float(len(feats))
    rng = rng or np.random.default_rng(0)

    out = []
    idx = np.arange(len(feats))
    for _ in range(sessions):
        order = rng.permutation(idx)
        expectation = float(feats[order[0]]["score"])
        n = 0
        for k in order:
            f = feats[k]
            s = f["score"]
            n += 1
            d = max(0.0, (expectation - s) / (expectation + 1.0))
            h = (coeffs["baseline"]
                 + coeffs["disappointment"] * d
                 + coeffs["fatigue"] * (n - 1)
                 + coeffs["near_miss"] * f["near_miss_rate"]
                 + coeffs["jackpot"] * f["jackpot_rate"]
                 + coeffs["near_death"] * f["near_death"])
            h = min(1.0, max(0.0, h))
            if rng.random() < h:
                break
            expectation = (1 - memory) * expectation + memory * s
        out.append(n)
    return float(np.mean(out))


def player_retention_curve(builds: dict, scales=(0.5, 1.0, 1.5, 2.0),
                           rng=None) -> dict:
    """Session length per build across a scaling of the whole hazard, with
    rank stability.

    `builds` maps a build name to its list of rollout episodes. `scales`
    multiplies every coefficient except the baseline, which is the crudest
    honest sensitivity analysis available without telemetry: if the ordering of
    builds survives halving and doubling the player's reactivity, the ordering
    is about the builds.
    """
    rng = rng or np.random.default_rng(0)
    names = list(builds)
    table = {}
    for sc in scales:
        c = {k: (v if k == "baseline" else v * sc) for k, v in PLAYER_HAZARD.items()}
        table[sc] = {n: player_session_length(builds[n], coeffs=c, rng=rng)
                     for n in names}

    def ranks(d):
        order = sorted(names, key=lambda n: -d[n])
        return {n: i for i, n in enumerate(order)}

    taus = []
    ks = list(scales)
    for a, b in zip(ks, ks[1:]):
        ra, rb = ranks(table[a]), ranks(table[b])
        conc = disc = 0
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                sgn = (ra[x] - ra[y]) * (rb[x] - rb[y])
                conc += sgn > 0
                disc += sgn < 0
        taus.append((conc - disc) / max(conc + disc, 1))
    return {"table": table, "scales": ks,
            "rank_tau": [round(t, 3) for t in taus],
            "min_tau": round(min(taus), 3) if taus else 1.0}


def player_rank_envelope(builds: dict, gains=(1, 3, 6, 10, 15, 25),
                         scales=(0.5, 1.0, 2.0), rng=None) -> dict:
    """What the synthetic playtester can say without anyone fitting it.

    `player_session_length` returns a number, and that number is not
    trustworthy on its own: the hazard coefficients cannot be fitted without
    the human telemetry this whole model exists to avoid needing, and sweeping
    the weight of the "almost" channels against the disappointment term moves
    the answer from "the dull build retains best" to "the dull build is fifth".
    Reporting one session length would be reporting one arbitrary point on that
    curve as though it were a measurement.

    The claims that survive are the ones that hold at *every* point of the
    family. This runs the model across the grid and returns, per build, the
    best and worst rank it ever takes, plus the set of pairwise orderings that
    never once reverse. Those orderings are the output: not "build A retains
    players for 7.2 games" but "build A outlasts build B under every setting of
    a player model we cannot calibrate".
    """
    rng = rng or np.random.default_rng(0)
    names = list(builds)
    settings, cells = [], []
    for gain in gains:
        for sc in scales:
            c = {}
            for k, v in PLAYER_HAZARD.items():
                if k == "baseline":
                    c[k] = v
                elif k in ("near_miss", "jackpot", "near_death"):
                    c[k] = v * gain * sc
                else:
                    c[k] = v * sc
            vals = {n: player_session_length(builds[n], coeffs=c, rng=rng)
                    for n in names}
            order = sorted(names, key=lambda n: -vals[n])
            settings.append({"gain": gain, "scale": sc,
                             "values": {n: round(vals[n], 2) for n in names}})
            cells.append({n: i for i, n in enumerate(order)})

    ranks = {n: [c[n] + 1 for c in cells] for n in names}
    envelope = {n: {"best_rank": min(r), "worst_rank": max(r),
                    "median_rank": float(np.median(r))} for n, r in ranks.items()}

    # A pairwise ordering is robust only if it never reverses and never ties.
    robust = []
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            gaps = [c[y] - c[x] for c in cells]
            if all(g > 0 for g in gaps):
                robust.append((x, y))
            elif all(g < 0 for g in gaps):
                robust.append((y, x))
    n_pairs = len(names) * (len(names) - 1) // 2
    return {"settings": settings, "envelope": envelope, "robust_pairs": robust,
            "n_pairs": n_pairs,
            "robust_fraction": round(len(robust) / max(n_pairs, 1), 3)}
