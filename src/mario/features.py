"""The Pedersen-Togelius-Yannakakis gameplay features, and their affect models.

Their 2010 study logged 40 statistical features from 480 Super Mario sessions
and fitted single-neuron preference models to reported emotion. The headline is
an asymmetry worth taking seriously: frustration was predictable at 88.66%,
challenge at 77.77%, and fun at only 69.18%. Our own engagement index asserts
its weights from the literature and has no labels at all, so a published model
with a stated accuracy is a strictly better instrument where it can be applied.

What can and cannot be reproduced here:

  frustration  **fully computable.** Their best model uses four features --
               time standing still (+), proportion of time on the last life
               (-), jump difficulty (-), and proportion of deaths due to gaps
               (+) -- and every one of them is measurable from our RAM wrapper.
               It is also the most accurate of the three.

  challenge    partly. Needs proportion of coin blocks pressed, cannonballs
               killed and the stomp-kill ratio. Coin-block presses and
               cannonballs are not tracked by our wrapper, and kill attribution
               is unreliable (see below), so this model is not reported.

  fun          partly. Needs the stomp-kill ratio and the share of the level
               played leftward. The second is available; the first is not.

Kill attribution is the gap. Telling a stomp from a fireball kill means
watching an enemy slot empty and deciding why, and the honest options are a
brittle heuristic or nothing. Nothing is reported rather than a number that
looks like the paper's and is not.

Their controllable features -- gap count, mean gap width, gap-placement
entropy -- were known to them because they generated the levels. Here they are
measured from the tile map as the agent traverses it, which is what
`MarioEnv.floor_map` accumulates.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------- level geometry
def level_geometry(floor_map: dict, segments: int | None = None) -> dict:
    """Gap count G, mean gap width E{Gw}, and placement entropy Hg.

    `Hg` follows their equation (1): the level is cut into G equally-spaced
    segments, the gaps are histogrammed over them, and the entropy is
    normalised into [0, 1]. One gap in every segment gives 1; all gaps in one
    segment gives 0. They read it as a measure of how unpredictable the jumps
    are, and it correlated positively with both challenge and frustration.
    """
    if not floor_map:
        return {"G": 0, "gap_width_mean": 0.0, "Hg": 0.0, "gaps": []}
    cols = sorted(floor_map)
    missing = [c for c in cols if floor_map[c] is False]
    runs: list[list[int]] = []
    for c in missing:
        if runs and c == runs[-1][-1] + 1:
            runs[-1].append(c)
        else:
            runs.append([c])
    G = len(runs)
    widths = [len(r) for r in runs]
    if G < 2:
        return {"G": G, "gap_width_mean": float(np.mean(widths)) if widths else 0.0,
                "Hg": 0.0, "gaps": [(r[0], len(r)) for r in runs]}

    n_seg = segments or G
    lo, hi = cols[0], cols[-1]
    span = max(hi - lo, 1)
    counts = np.zeros(n_seg, dtype=float)
    for r in runs:
        idx = int(np.clip((r[0] - lo) / span * n_seg, 0, n_seg - 1))
        counts[idx] += 1
    p = counts / counts.sum()
    nz = p[p > 0]
    Hg = float(-(nz * np.log(nz)).sum() / np.log(n_seg)) if n_seg > 1 else 0.0
    return {"G": G, "gap_width_mean": float(np.mean(widths)), "Hg": Hg,
            "gaps": [(r[0], len(r)) for r in runs]}


# ------------------------------------------------------- gameplay features
def gameplay_features(episodes: list[dict], geometry: dict | None = None,
                      action_list=None, still_px: float = 0.5,
                      run_px: float = 2.0, lives_per_session: int = 3) -> dict:
    """The computable subset of their five feature categories.

    Names follow the paper: `ts` time standing still, `tr` running, `tj`
    jumping, `tL`/`tR` moving left/right, `tl`/`tf`/`tp` the power-up modes,
    `tll` share of time on the last life, `dg`/`do` gap and opponent deaths,
    `dj` gap deaths as a share of all deaths, `Jd` the jump-difficulty
    heuristic, `nm` mode shifts, `nr` run-button presses, `C` completion.

    Two of their features do not survive the move to this setup unchanged.

    `tll` is the share of time spent on the last life, which presumes several
    lives inside one level attempt. Our environment terminates on death, so an
    episode *is* a life and the naive reading gives exactly 1.0 for every
    condition -- a constant, carrying nothing. Episodes are therefore grouped
    into sessions of `lives_per_session` (three, as the game grants) and the
    feature is the final life's share of its session.

    `tl`, `tf` and `tp` are the time spent in each power-up mode. When the mode
    is pinned in RAM for an experiment they are constants by construction, and
    should be read as a check that the pinning held rather than as behaviour.
    """
    geometry = geometry or {}
    jump_idx, run_idx = set(), set()
    if action_list is not None:
        for i, combo in enumerate(action_list):
            if "A" in combo:
                jump_idx.add(i)
            if "B" in combo:
                run_idx.add(i)

    tot = still = run = air = left = right = 0
    large = fire = 0
    jumps = mode_shifts = run_press = 0
    gap_d = enemy_d = 0
    completed = 0
    last_life_frames, ep_frames = [], []

    for ep in episodes:
        obs = np.asarray(ep["obs"], dtype=np.float32)
        acts = np.asarray(ep["actions"]).ravel()
        infos = ep["infos"]
        n = len(infos)
        ep_frames.append(n)
        prev_air = False
        prev_mode = None
        lives_seen = []
        life_start = 0
        for k, info in enumerate(infos):
            tot += 1
            vx = float(obs[k, 0]) * 8.0 if k < len(obs) else 0.0
            if abs(vx) < still_px:
                still += 1
            if abs(vx) >= run_px:
                run += 1
            if vx < -still_px:
                left += 1
            if vx > still_px:
                right += 1
            a = bool(info.get("airborne"))
            if a:
                air += 1
            if a and not prev_air:
                jumps += 1
            prev_air = a
            lvl = int(info.get("powerup_level", 0))
            if lvl == 1:
                large += 1
            elif lvl == 2:
                fire += 1
            if prev_mode is not None and lvl != prev_mode:
                mode_shifts += 1
            prev_mode = lvl
            if k < len(acts) and int(acts[k]) in run_idx:
                run_press += 1
            lives_seen.append(int(info.get("lives", 2)))
            if info.get("gap_death"):
                gap_d += 1
            if info.get("enemy_death"):
                enemy_d += 1
            if info.get("flag_get"):
                completed += 1
        last_life_frames.append(n)

    # Sessions of `lives_per_session` consecutive episodes, so that "last
    # life" means something. A trailing partial session still counts.
    tll_vals = []
    for i in range(0, len(ep_frames), max(lives_per_session, 1)):
        chunk = ep_frames[i:i + max(lives_per_session, 1)]
        if len(chunk) >= 2 and sum(chunk) > 0:
            tll_vals.append(chunk[-1] / sum(chunk))
    deaths = gap_d + enemy_d
    f = {
        "tc": float(np.mean(ep_frames)) if ep_frames else 0.0,
        "tll": float(np.mean(tll_vals)) if tll_vals else float("nan"),
        "ts": still / max(tot, 1),
        "tr": run / max(tot, 1),
        "tj": air / max(tot, 1),
        "tL": left / max(tot, 1),
        "tR": right / max(tot, 1),
        "tl": large / max(tot, 1),
        "tf": fire / max(tot, 1),
        "tp": (large + fire) / max(tot, 1),
        "J": jumps / max(len(episodes), 1),
        "dg": gap_d / max(len(episodes), 1),
        "do": enemy_d / max(len(episodes), 1),
        "dj": gap_d / deaths if deaths else 0.0,
        "nm": mode_shifts / max(len(episodes), 1),
        "nr": run_press / max(tot, 1),
        "C": completed / max(len(episodes), 1),
        "frames": tot,
        "episodes": len(episodes),
    }
    G = float(geometry.get("G", 0) or 0)
    Gw = float(geometry.get("gap_width_mean", 0.0) or 0.0)
    f["G"] = G
    f["gap_width_mean"] = Gw
    f["Hg"] = float(geometry.get("Hg", 0.0) or 0.0)
    # Their jump-difficulty heuristic is "proportional to the number of deaths
    # due to gaps, the number of gaps and the average gap width". On a fixed
    # ROM level G and E{Gw} are constants, so within one level Jd is a scaled
    # gap-death count -- worth stating, because it means Jd carries no extra
    # information over dg unless levels are compared.
    f["Jd"] = f["dg"] * G * Gw
    f["J_minus_G"] = f["J"] - G
    return f


# ------------------------------------------------------------ affect model
#: Their best frustration perceptron, 88.66% accuracy, four inputs. Signs are
#: as reported; the fitted magnitudes are not published in a form we can reuse,
#: so each feature enters at unit weight. That is the same compromise the
#: engagement index makes, with one difference worth noting: here the feature
#: set and the signs come from a model validated against human reports rather
#: than from our reading of the literature.
FRUSTRATION_SIGNS = {"ts": +1.0, "tll": -1.0, "Jd": -1.0, "dj": +1.0}


def frustration_index(rows: list[dict], signs: dict | None = None,
                      key: str = "frustration_index") -> list[dict]:
    """Z-score the four features across the population and combine by sign.

    Standardising across the rows being compared rather than against a baseline
    is deliberate, for the reason `engagement.population_index` documents: some
    of these features are legitimately zero in some conditions, and a
    proportional change from zero saturates.

    The result is in units of population standard deviations and is comparable
    only within one table. It is a ranking instrument, not a frustration
    measurement, and no human reported anything here.
    """
    signs = signs or FRUSTRATION_SIGNS
    keys = [k for k in signs if any(k in r for r in rows)]
    stats = {}
    for k in keys:
        v = np.asarray([float(r.get(k, 0.0)) for r in rows], dtype=float)
        v = v[np.isfinite(v)]
        stats[k] = (float(v.mean()), float(v.std()) or 1.0)
    denom = sum(abs(signs[k]) for k in keys) or 1.0
    out = []
    for r in rows:
        total = 0.0
        for k in keys:
            mu, sd = stats[k]
            total += signs[k] * (float(r.get(k, mu)) - mu) / sd
        out.append({**r, key: round(total / denom, 4)})
    return out


# ------------------------------------------------- static level structure
def level_structure(tile_map: dict, enemy_cols: dict | None = None) -> dict:
    """Leniency, linearity and density (Horn et al., FDG 2014).

    These are level-generator evaluation metrics, used to describe the
    *expressive range* of a generator rather than a player's experience. They
    are computed here on the shipped ROM levels, which makes them a description
    of the designs the agent is being measured against -- the independent
    variable that Pedersen et al. had by construction and we have to recover.

    linearity  How well the surface height follows a straight line, as the
               R-squared of a linear fit over traversed columns. 1 is a flat or
               evenly-sloped level; low values mean broken-up terrain.
    density    Mean count of solid tiles per column. High density means stacked
               geometry -- platforms above platforms.
    leniency   Signed, higher is easier: minus the sum of gap-column share and
               enemy sightings per column. The original weights hazards by type
               against a hand-built table; the two hazard classes this wrapper
               can see are gaps and enemies, so only those are counted, and the
               number is comparable within this table rather than against the
               published scale.
    """
    if not tile_map:
        return {"linearity": 0.0, "density": 0.0, "leniency": 0.0,
                "enemy_per_col": 0.0, "enemy_compression": 0.0, "columns": 0}
    cols = sorted(tile_map)
    masks = [tile_map[c] for c in cols]

    # Surface height: the thickness of the contiguous solid stack rising from
    # the bottom row. Using the topmost solid tile instead counts floating
    # brick and coin blocks as terrain, which makes the height series jump
    # between 2 and 11 on flat ground and drove the linearity fit to R^2 = 0.004
    # on World 1-1. Linearity is about the shape of the ground.
    heights = []
    for m in masks:
        hgt = 0
        for row in range(12, -1, -1):
            if m & (1 << row):
                hgt += 1
            else:
                break
        heights.append(hgt)
    h = np.asarray(heights, dtype=float)
    x = np.arange(len(h), dtype=float)
    # Deviation from the best-fit line, not R-squared. On mostly-flat ground
    # the total variance is almost zero, so R-squared divides by nothing and
    # reported 0.001 for World 1-1 -- a level that is in fact highly linear. A
    # flat level has to score 1. Residuals are scaled by the 13-row playfield.
    if len(h) >= 3:
        fit = np.polyfit(x, h, 1)
        resid = np.abs(h - np.polyval(fit, x))
        linearity = float(1.0 - min(resid.mean() / 13.0, 1.0))
    else:
        linearity = 1.0

    density = float(np.mean([bin(m).count("1") for m in masks]))
    gap_share = float(np.mean([1.0 for c in cols
                               if not (tile_map[c] & ((1 << 11) | (1 << 12)))]
                              or [0.0])) if cols else 0.0
    gap_share = sum(1 for c in cols
                    if not (tile_map[c] & ((1 << 11) | (1 << 12)))) / len(cols)

    ec = enemy_cols or {}
    seen = np.asarray([ec.get(c, 0) for c in cols], dtype=float)
    # `enemy_cols` counts frame-sightings, so its mean is "enemy-frames per
    # column" and ran to 12.8 on a 40-column stretch -- not an enemy count, and
    # it swamped leniency. Density is the share of columns that ever contained
    # an enemy, which is bounded and comparable; the raw sighting counts are
    # kept only for the clustering measure.
    enemy_per_col = float((seen > 0).mean())
    # Compression: how concentrated the sightings are. The share carried by the
    # busiest tenth of columns, so 0.1 is uniform and 1.0 is one cluster.
    if seen.sum() > 0:
        k = max(1, len(seen) // 10)
        enemy_compression = float(np.sort(seen)[-k:].sum() / seen.sum())
    else:
        enemy_compression = 0.0

    return {"linearity": round(linearity, 4),
            "density": round(density, 4),
            # Both terms are shares in [0, 1], so leniency sits in [-2, 0]
            # and higher is easier.
            "leniency": round(-(gap_share + enemy_per_col), 4),
            "gap_share": round(gap_share, 4),
            "enemy_col_share": round(enemy_per_col, 4),
            "enemy_frames_per_col": round(float(seen.mean()), 4),
            "enemy_compression": round(enemy_compression, 4),
            "columns": len(cols)}
