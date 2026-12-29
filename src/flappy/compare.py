"""Brain-vs-demo comparison tables (paper Tables 13 and 14) and the lever sweep.

Table 13 compares *action* vectors -- the tap sequence -- and Table 14 compares
*state* vectors. The paper argues state vectors are the better unit for Flappy
Bird, because the same tap at two different moments means two different things,
and only the state carries that context. Both are produced here so the claim
can be checked rather than taken on trust.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import similarity as sim
from .config import GameConfig, PRESETS
from .demos import Demonstration
from .engagement import attribute, episode_metrics, population_index


# ------------------------------------------------------------------- utilities
def concat_episodes(episodes: list[dict], key: str, max_episodes: int | None = None):
    """Stack per-episode sequences into one trajectory for comparison."""
    eps = episodes[:max_episodes] if max_episodes else episodes
    return np.concatenate([np.atleast_2d(np.asarray(e[key]).reshape(len(e[key]), -1))
                           for e in eps], axis=0)


def write_table(rows: list[dict], path: str | Path, index_name: str = "pair") -> Path:
    """Write a results table as CSV next to a JSON copy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return path
    cols = list(dict.fromkeys(k for r in rows for k in r))
    if index_name in cols:
        cols.remove(index_name)
        cols = [index_name] + cols
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    path.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    return path


def render_table(rows: list[dict], cols: list[str] | None = None, width: int = 11) -> str:
    """Plain-text table, for printing a result straight into a report.

    The first column is sized to its longest value rather than to `width`, so
    that pair labels like "demo_1_mid/bc_ppo-low" stay readable instead of
    being cut to the point where two different pairs look identical.
    """
    if not rows:
        return "(empty)"
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    widths = [width] * len(cols)
    if cols:
        widths[0] = max(len(cols[0]), *(len(str(r.get(cols[0], ""))) for r in rows))

    head = " ".join(f"{c[:w]:>{w}}" for c, w in zip(cols, widths))
    lines = [head, "-" * len(head)]
    for r in rows:
        cells = []
        for c, w in zip(cols, widths):
            v = r.get(c, "")
            cells.append(f"{v:>{w}.3f}" if isinstance(v, float)
                         else f"{str(v)[:w]:>{w}}")
        lines.append(" ".join(cells))
    return "\n".join(lines)


# ------------------------------------------------------- Tables 13 and 14
def similarity_table(brains: dict[str, list[dict]], demos: dict[str, Demonstration],
                     vector: str = "obs", max_episodes: int = 5) -> list[dict]:
    """Every (player round, brain) pair, scored on every metric.

    `vector` selects "obs" for the state-vector table (paper Table 14) or
    "actions" for the action-vector table (Table 13).
    """
    rows = []
    for demo_name, demo in demos.items():
        demo_eps = [{"obs": o, "actions": a} for o, a in demo.episodes()]
        demo_traj = concat_episodes(demo_eps, vector, max_episodes)
        for brain_name, brain_eps in brains.items():
            brain_traj = concat_episodes(brain_eps, vector, max_episodes)
            rows.append({"pair": f"{demo_name}/{brain_name}",
                         **sim.compare(demo_traj, brain_traj)})
    return rows


def metric_reliability(rows: list[dict], matched_prefix: str = "self") -> list[dict]:
    """Which metrics actually separate a matched pair from a mismatched one?

    The paper eyeballs this. Here it is a number: for each metric, the gap
    between its mean on pairs where the brain was trained on that demo and its
    mean on pairs where it was not, divided by the pooled spread. A metric that
    cannot tell the two groups apart scores near zero and should not be used to
    claim the agent imitates anybody.
    """
    matched, mismatched = [], []
    for r in rows:
        left, _, right = r["pair"].partition("/")
        (matched if _same_source(left, right) else mismatched).append(r)
    if not matched or not mismatched:
        return []

    out = []
    for metric, (_, higher_is_better) in sim.METRICS.items():
        a = np.asarray([r[metric] for r in matched if metric in r], dtype=float)
        b = np.asarray([r[metric] for r in mismatched if metric in r], dtype=float)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 1 or len(b) < 1:
            continue
        pooled = np.sqrt((a.var() + b.var()) / 2) + 1e-9
        d = (a.mean() - b.mean()) / pooled
        if not higher_is_better:
            d = -d
        out.append({"metric": metric,
                    "matched_mean": round(float(a.mean()), 3),
                    "mismatched_mean": round(float(b.mean()), 3),
                    "separation_d": round(float(d), 3)})
    out.sort(key=lambda r: -r["separation_d"])
    return out


def _same_source(demo_name: str, brain_name: str) -> bool:
    """A brain and a demo match if they refer to the same play style."""
    brain_name = brain_name.split("#")[0]   # drop a repeat suffix, e.g. bc-mid#3
    for style in ("low", "mid", "high", "round1", "round2", "round3"):
        if style in demo_name and style in brain_name:
            return True
    return demo_name.split("_")[-1] == brain_name.split("_")[-1]


# ------------------------------------------------------------- the lever sweep
#: One-lever-at-a-time grids. Everything else stays at the vanilla value, so a
#: row's effect is attributable to the lever named in it.
#:
#: `near_miss_band` is deliberately absent. It is a *measurement* threshold --
#: how close a pass has to be before it counts as a near miss -- not something
#: a designer ships. Sweeping it made it look like the strongest lever in the
#: game when all it was doing was changing the counting rule.
LEVER_GRID: dict[str, list] = {
    "pipe_gap":             [80, 90, 100, 110, 130, 150],
    "gap_shrink_per_score": [0.0, 0.5, 1.0, 2.0, 3.0],
    "pipe_speed":           [3.0, 3.5, 4.0, 4.5, 5.0],
    "gap_jitter":           [0, 20, 40, 60, 80],
    "vr_probability":       [0.2, 0.35, 0.5, 0.65, 0.8],
    "vr_multiplier":        [1.5, 2.0, 3.0, 5.0],
    "combo_bonus":          [0.0, 0.1, 0.25, 0.5, 1.0],
    "death_penalty":        [-0.5, -1.0, -2.0, -4.0],
    "step_reward":          [0.0, 0.005, 0.01, 0.02],
}

#: Levers that only change the reward stream, never the physics. A fixed-skill
#: scripted player is blind to these by construction -- its behaviour does not
#: depend on the reward at all -- so sweeping them without a learning agent
#: measures nothing.
REWARD_LEVERS = {"vr_probability", "vr_multiplier", "combo_bonus",
                 "death_penalty", "step_reward"}


def sweep(play_fn, levers: dict | None = None, base: GameConfig | None = None,
          episodes: int = 40, weights: dict | None = None,
          progress=None) -> tuple[list[dict], list[dict]]:
    """Run one-lever-at-a-time and score each build.

    `play_fn(game_config, episodes) -> episodes` is whatever produces gameplay:
    a trained agent, or the scripted play-style policy for a quick pass.

    Scoring happens in a second pass, once every build has been measured, so
    that each metric can be standardised against the spread of the sweep rather
    than against the baseline build (see `engagement.population_index` for why
    that matters).

    `vr_probability` and `vr_multiplier` only mean anything under the
    variable-ratio schedule, so those rows switch the schedule on.
    """
    levers = levers or LEVER_GRID
    base = base or PRESETS["vanilla"]

    rows = [{"lever": "baseline", "value": 0,
             **{k: round(v, 4) for k, v in episode_metrics(play_fn(base, episodes)).items()}}]

    for lever, values in levers.items():
        for value in values:
            overrides = {lever: value}
            if lever in ("vr_probability", "vr_multiplier"):
                overrides["reward_schedule"] = "variable_ratio"
            eps = play_fn(base.variant(**overrides), episodes)
            rows.append({"lever": lever, "value": value,
                         **{k: round(v, 4) for k, v in episode_metrics(eps).items()}})
            if progress:
                progress(lever, value, rows[-1])

    rows = population_index(rows, weights)
    attribution = [attribute(rows, lever) for lever in levers]
    attribution.sort(key=lambda r: -r.get("effect_size", 0.0))
    return rows, attribution
