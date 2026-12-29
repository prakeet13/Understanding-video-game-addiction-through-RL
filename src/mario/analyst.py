"""A playstyle analyst: frame logs in, a described profile out.

The idea borrowed here is a language model reading gameplay telemetry and
saying what kind of player it is watching. Two things are worth separating
before any of it is built.

**This is a presentation layer, not a measurement.** Everything the analyst
says is derived from numbers `style.py`, `risk.py` and `features.py` already
compute. A sentence like "reckless spatial proximity under the mushroom buffer"
is `hazard_dwell` and `powerup_level` in prose. It can make a profile legible;
it cannot make it true, and it will happily narrate a broken channel as
confidently as a working one. Every claim it emits therefore carries the
statistic it came from.

**An external model is opt-in.** `describe()` runs a deterministic local
renderer by default and sends nothing anywhere. Passing a `backend` callable
hands the structured profile to whatever model you choose; that is a decision
about shipping your gameplay data off the machine, so it is never the default
and never implicit.

The structured profile is the real output. The prose is a view of it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .style import FEATURES, style_vector


#: Thresholds that turn a number into an adjective. They are asserted, not
#: fitted -- the same standing caveat as the engagement index weights -- and
#: they are collected here rather than buried in the text so that the one place
#: to argue with them is visible.
BANDS = {
    "forward_speed":    [(0.15, "barely advances"), (0.35, "advances steadily"),
                         (1e9, "pushes forward hard")],
    "backtrack_share":  [(0.04, "never turns back"), (0.12, "occasionally doubles back"),
                         (1e9, "frequently backtracks")],
    "idle_share":       [(0.15, "rarely pauses"), (0.33, "pauses to read the level"),
                         (1e9, "spends much of the level stationary")],
    "airtime_ratio":    [(0.35, "stays grounded"), (0.65, "jumps often"),
                         (1e9, "is airborne most of the time")],
    "kill_rate":        [(0.3, "ignores enemies"), (1.2, "deals with enemies as they come"),
                         (1e9, "actively hunts enemies")],
    "coin_rate":        [(2.0, "ignores pickups"), (6.0, "takes pickups on the way"),
                         (1e9, "detours for pickups")],
    "hazard_dwell":     [(0.02, "keeps a wide margin from enemies"),
                         (0.06, "accepts ordinary contact risk"),
                         (1e9, "crowds enemies closely")],
    "gap_death_share":  [(0.34, "mostly dies to enemies"), (0.67, "dies to both pits and enemies"),
                         (1e9, "dies almost entirely to pits")],
}


def _band(name: str, value: float) -> str:
    for cutoff, label in BANDS.get(name, []):
        if value < cutoff:
            return label
    return ""


@dataclass
class Profile:
    """The structured output. The prose is rendered from this, never instead of it."""
    name: str
    style: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)
    claims: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"name": self.name, "style": self.style,
                "context": self.context, "claims": self.claims}


def profile(episodes: list[dict], name: str = "agent", run_actions=None,
            context: dict | None = None) -> Profile:
    """Build the structured profile: every claim paired with its statistic."""
    v = style_vector(episodes, run_actions=run_actions or set())
    style = {k: round(float(x), 4) for k, x in zip(FEATURES, v)}

    ctx = dict(context or {})
    xs = [max((int(i.get("x_pos", 0)) for i in ep["infos"]), default=0)
          for ep in episodes]
    deaths = sum(1 for ep in episodes
                 if ep["infos"] and ep["infos"][-1].get("died"))
    powerups = [int(i.get("powerup_level", 0)) for ep in episodes
                for i in ep["infos"]]
    ctx.update({
        "episodes": len(episodes),
        "mean_x": round(float(np.mean(xs)), 1) if xs else 0.0,
        "max_x": int(max(xs)) if xs else 0,
        "death_rate": round(deaths / len(episodes), 3) if episodes else 0.0,
        "mean_powerup": round(float(np.mean(powerups)), 2) if powerups else 0.0,
    })

    claims = []
    for key in ("forward_speed", "backtrack_share", "idle_share",
                "airtime_ratio", "kill_rate", "coin_rate", "hazard_dwell",
                "gap_death_share"):
        label = _band(key, style.get(key, 0.0))
        if label:
            claims.append({"claim": label, "feature": key,
                           "value": style.get(key, 0.0)})
    return Profile(name=name, style=style, context=ctx, claims=claims)


# ------------------------------------------------------------------ rendering
def render_local(p: Profile) -> str:
    """Deterministic prose. No model, no network, no invented detail.

    Each sentence names the statistic behind it, which is the difference
    between a profile and a flourish.
    """
    c = p.context
    buffered = ("buffered" if c.get("mean_powerup", 0) >= 0.5
                else "unbuffered")
    head = (f"{p.name}: reaches x = {c.get('mean_x', 0):.0f} on average "
            f"(best {c.get('max_x', 0)}), dies in "
            f"{100 * c.get('death_rate', 0):.0f}% of runs, "
            f"playing {buffered}.")
    lines = [head, ""]
    for cl in p.claims:
        lines.append(f"  - {cl['claim']}  [{cl['feature']} = {cl['value']:.3f}]")
    lines.append("")
    lines.append("Every line above is a threshold applied to one measured "
                 "feature; the thresholds are asserted, not fitted.")
    return "\n".join(lines)


def describe(p: Profile, backend=None, instruction: str | None = None) -> str:
    """Render the profile as prose.

    With `backend` left as None this is `render_local` and nothing leaves the
    machine. `backend` is any callable taking (prompt: str) -> str; passing one
    sends the structured profile to it, which is a deliberate choice to send
    gameplay data to an external service rather than something that happens by
    default.
    """
    if backend is None:
        return render_local(p)
    ask = instruction or (
        "You are a game-analytics assistant. Below is a structured profile of "
        "an agent playing Super Mario Bros, where every claim is paired with "
        "the measured feature it came from. Write three sentences describing "
        "this player's style. Do not introduce any fact that is not in the "
        "profile, and do not restate the raw numbers."
    )
    return backend(ask + "\n\n" + json.dumps(p.to_dict(), indent=2))


def compare(profiles: list[Profile]) -> str:
    """What actually differs between several profiles, feature by feature.

    Reported as the spread across profiles relative to the feature's own range,
    so a feature every agent shares is not presented as a distinguishing trait
    -- which is the failure mode of this kind of narration.
    """
    if len(profiles) < 2:
        return "(need at least two profiles)"
    keys = [k for k in FEATURES if all(k in p.style for p in profiles)]
    rows = []
    for k in keys:
        vals = np.array([p.style[k] for p in profiles], dtype=float)
        rng = float(vals.max() - vals.min())
        mean = float(abs(vals.mean())) + 1e-9
        rows.append((rng / mean, k, vals))
    rows.sort(reverse=True)
    out = ["What separates these agents, most distinguishing first:", ""]
    for rel, k, vals in rows[:6]:
        detail = "  ".join(f"{p.name}={v:.3f}" for p, v in zip(profiles, vals))
        out.append(f"  {k:<18} spread/mean {rel:>5.2f}   {detail}")
    flat = [k for rel, k, _ in rows if rel < 0.1]
    if flat:
        out += ["", "Shared by all of them (carry no style information): "
                + ", ".join(flat)]
    return "\n".join(out)
