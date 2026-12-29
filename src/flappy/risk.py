"""Does a buffered player take more risk? The Mario power-up question.

The hypothesis borrowed from the player-experience literature is that a health
buffer shifts behaviour: small Mario plays cautiously because an error is
terminal, super Mario sprints through hazards because an error only costs the
mushroom. The nearest established evidence is Kelly and Nacke's wagering study
in a Zelda-style game, which found loss aversion does survive the move to
virtual stakes; the specific claim about power-up states is a hypothesis, not a
finding, which is why it is tested here rather than assumed.

Two design choices matter more than the measurement.

**Within-agent, not between-build.** Comparing a shielded build against an
unshielded one is confounded twice over: the shielded agent sees a ninth
observation the other does not, and the two are separate training runs. Instead
one agent plays one build, and frames are split by whether it was *holding* a
shield at the time. Same policy, same episode, same geometry.

**Matched on progress.** Shields arrive at pipe multiples, so holding one
correlates with having just scored, and losing one puts the agent later in the
run where the gap may have shrunk. An unmatched comparison would therefore
measure progression, not risk appetite. The comparison is made within score
bands and averaged across them, so each contrast is between frames at
comparable points in a run.
"""
from __future__ import annotations

import numpy as np

from .engagement import _f


#: Frames inside the post-hit grace window are excluded. The save teleports the
#: bird to the gap centre, which is the safest point in the game, so counting
#: those frames would manufacture the opposite of the effect being tested.
def _frames(episodes: list[dict], cooldown: int = 90,
            clutch_at: float = 0.25) -> dict:
    """Flatten to per-frame records with the buffer state attached.

    Two exclusions carry the design, and without them the comparison measures
    something else entirely.

    **Only frames inside a pipe's span count.** Elsewhere the nearest lethal
    edge is the floor or the ceiling, which is usually far off: measured on a
    trained agent, 51% of all frames have a margin exceeding the half-gap, and
    the mean over all frames is 2.20 against 0.53 inside the gap. Those frames
    are not decisions about how close to fly, so including them dilutes the
    contrast with distance-to-ground.

    **Frames shortly after a save are dropped, not just the grace window.**
    A shield is spent in a crash, so the moments just afterwards are moments
    the agent was in trouble. Since "unbuffered" is precisely the state that
    follows a save, a short exclusion makes the unbuffered group a sample of
    recently-botched flying and guarantees an apparent caution effect in the
    buffered group. `cooldown` holds the frames out until the situation has
    reset.
    """
    margin, buffered, score, tapped, clutch = [], [], [], [], []
    prev_used = 0
    for ep in episodes:
        infos = ep["infos"]
        acts = np.asarray(ep["actions"]).ravel()
        cool = 0
        running = 0
        for i, info in enumerate(infos):
            if _f(info, "shield_used", False):
                cool = cooldown
                prev_used += 1
            if _f(info, "scored", False):
                running += 1
            if cool > 0:
                cool -= 1
                continue
            if _f(info, "died", False):
                continue
            if not _f(info, "in_gap", False):
                continue
            m = _f(info, "margin_frac", None)
            if m is None:
                continue
            margin.append(float(m))
            buffered.append(int(_f(info, "shields", 0)) > 0)
            score.append(running)
            tapped.append(int(acts[i]) if i < len(acts) else 0)
            clutch.append(float(m) <= clutch_at)
    return {"margin": np.asarray(margin), "buffered": np.asarray(buffered, bool),
            "score": np.asarray(score), "tapped": np.asarray(tapped, float),
            "clutch": np.asarray(clutch, float), "saves": prev_used}


def risk_shift(episodes: list[dict], band: int = 5, min_frames: int = 40,
               cooldown: int = 90, clutch_at: float = 0.25) -> dict:
    """Buffered-minus-unbuffered risk, matched within score bands.

    Returns the paired difference for each measure. Negative `margin_delta`
    means the agent flew closer to the lethal edge while holding a shield,
    which is the direction the hypothesis predicts. `bands_used` is how many
    score bands had enough frames in both states to contribute; a result
    resting on one band is not a result.
    """
    f = _frames(episodes, cooldown=cooldown, clutch_at=clutch_at)
    if len(f["margin"]) == 0:
        return {"bands_used": 0, "n_frames": 0, "saves": f["saves"]}

    bands = f["score"] // band
    rows = []
    for b in np.unique(bands):
        sel = bands == b
        on, off = sel & f["buffered"], sel & ~f["buffered"]
        if on.sum() < min_frames or off.sum() < min_frames:
            continue
        rows.append({
            "band": int(b) * band,
            "n_on": int(on.sum()), "n_off": int(off.sum()),
            "margin_on": float(f["margin"][on].mean()),
            "margin_off": float(f["margin"][off].mean()),
            "clutch_on": float(f["clutch"][on].mean()),
            "clutch_off": float(f["clutch"][off].mean()),
            "tap_on": float(f["tapped"][on].mean()),
            "tap_off": float(f["tapped"][off].mean()),
        })
    if not rows:
        return {"bands_used": 0, "n_frames": int(len(f["margin"])),
                "saves": f["saves"],
                "note": "no score band had enough frames in both buffer states"}

    def paired(key):
        d = np.asarray([r[f"{key}_on"] - r[f"{key}_off"] for r in rows])
        # Paired t over bands. Bands are not fully independent -- they come
        # from the same episodes -- so this is an upper bound on confidence,
        # and is reported as such.
        sd = d.std(ddof=1) if len(d) > 1 else 0.0
        t = d.mean() / (sd / np.sqrt(len(d))) if sd > 1e-12 else 0.0
        return float(d.mean()), float(t)

    m_d, m_t = paired("margin")
    c_d, c_t = paired("clutch")
    p_d, p_t = paired("tap")
    return {"bands": rows, "bands_used": len(rows), "cooldown": cooldown,
            "clutch_at": clutch_at,
            "n_frames": int(len(f["margin"])),
            "frac_buffered": float(f["buffered"].mean()),
            "saves": f["saves"],
            "margin_delta": m_d, "margin_t": m_t,
            "clutch_delta": c_d, "clutch_t": c_t,
            "tap_delta": p_d, "tap_t": p_t}
