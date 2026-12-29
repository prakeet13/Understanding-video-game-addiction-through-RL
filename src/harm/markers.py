"""The six markers of harm, computed from a game-agnostic attempt log.

The log is one record per attempt, the same thing a GameAnalytics progression
event carries (start, fail or complete, a score), plus the enforced delay:

    t_start, t_end   hours since the start of day 0
    outcome          "fail" | "complete" | "timeout" | "cut"
    score            the game's own progress measure (distance, pipes, ...)
    delay_s          enforced cooldown before the next attempt was allowed
    day              calendar day of the attempt

Nothing below knows which game produced the log. Sessions are inferred from
gaps between attempts, latency from timestamps, near-the-best from scores. A
`GameProfile` holds the few numbers that do differ between games: the typical
attempt length, the dead time between attempts, and the thresholds.

**Tempo.** An impulsive restart is "faster than 12% of a typical attempt" in the
normalised form: 1.5 s in Super Mario, where a typical life is 12.4 s. The raw
form uses 1.5 s in every game, and exists so the two can be compared. Time
limits are never normalised: they stay in minutes, set by the regulator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURES = ["days_played", "daily_min_mean", "daily_min_max", "sessions_per_day",
            "session_min_mean", "impulsive", "chasing", "persistence",
            "rapid_returns", "late_share", "escalation"]
TIME_FEATURES = ["days_played", "daily_min_mean", "daily_min_max",
                 "sessions_per_day", "session_min_mean"]
ATTEMPT_FEATURES = ["impulsive", "chasing", "persistence"]


@dataclass
class GameProfile:
    name: str
    median_attempt_s: float
    overhead_s: float
    impulsive_frac: float = 0.12
    impulsive_raw_s: float = 1.5
    close_frac: float = 0.85
    session_gap_min: float = 10.0
    rapid_return_min: float = 30.0

    @classmethod
    def from_game(cls, game) -> "GameProfile":
        return cls(game.name, game.median_attempt_s, game.overhead_s)

    def impulsive_s(self, normalised: bool = True) -> float:
        return (self.impulsive_frac * self.median_attempt_s if normalised
                else self.impulsive_raw_s)


class ProfileEstimator:
    """Learn a GameProfile from attempt logs alone, for a game nobody has
    described to the engine.

    Feed it players' logs as they arrive (unlabelled: nobody needs to know who
    is at risk). Everything it estimates is read off timestamps:

      typical attempt   median attempt duration
      session gap       the valley in the distribution of gaps between
                        consecutive attempts: restarts take seconds, coming
                        back takes tens of minutes, and the emptiest stretch
                        between the two is where one session ends
      dead time         the 1st percentile of within-session gaps once any
                        enforced delay is removed: nobody restarts faster than
                        the game lets them, so the floor is the game's own
                        death-and-respawn time
      impulsive         faster than the fastest third of this game's restarts.
                        This replaces "12% of a typical attempt", which assumed
                        restart latency scales one-for-one with a game's pace
                        and over-flagged slow games when it does not

    The one universal constant is the percentile. Everything else is the
    game's own.
    """

    IMPULSIVE_PCT = 33.0

    def __init__(self):
        self.durs, self.gaps = [], []

    def add(self, events: list[dict]):
        ev = sorted(events, key=lambda e: e["t_start"])
        self.durs += [(e["t_end"] - e["t_start"]) * 3600.0 for e in ev if e["outcome"] != "cut"]
        self.gaps += [(b["t_start"] - a["t_end"]) * 3600.0 - a.get("delay_s", 0)
                      for a, b in zip(ev, ev[1:])]

    def profile(self, name: str = "unknown") -> GameProfile:
        med = float(np.median(self.durs))
        g = np.asarray(self.gaps)
        g = g[g > 0]
        lo, hi = np.log10(30.0), np.log10(4 * 3600.0)
        counts, edges = np.histogram(np.log10(g), bins=40, range=(lo, hi))
        smooth = np.convolve(counts, np.ones(3) / 3, mode="same")
        split_s = float(10 ** ((edges[np.argmin(smooth)] + edges[np.argmin(smooth) + 1]) / 2))
        within = g[g < split_s]
        dead = float(np.percentile(within, 1))
        thr = float(np.percentile(within - dead, self.IMPULSIVE_PCT))
        return GameProfile(name, med, dead, impulsive_frac=thr / med,
                           session_gap_min=split_s / 60.0,
                           rapid_return_min=max(30.0, 3 * split_s / 60.0))


def sessionise(events: list[dict], gap_min: float) -> list[list[dict]]:
    """Split a time-ordered log into sessions wherever play stops for longer
    than `gap_min`. A real engine sees only timestamps, so this is how it
    must find sessions -- and a player who returns within the gap counts as
    one session, which is the regulator's definition question in miniature."""
    out, cur, last_end = [], [], None
    for e in sorted(events, key=lambda e: e["t_start"]):
        if cur and (e["t_start"] - last_end) * 60.0 > gap_min:
            out.append(cur)
            cur = []
        cur.append(e)
        last_end = e["t_end"]
    if cur:
        out.append(cur)
    return out


def session_markers(s: list[dict], prof: GameProfile, normalised: bool = True) -> dict:
    thr = prof.impulsive_s(normalised)
    best, last_pb = 0.0, -1
    restarts = impulsive = close_n = close_imp = 0
    for i, e in enumerate(s):
        died = e["outcome"] == "fail"
        so_close = died and best > 0 and e["score"] >= prof.close_frac * best
        if e["score"] > best:
            best, last_pb = e["score"], i
        if i + 1 < len(s):
            restarts += 1
            gap_s = (s[i + 1]["t_start"] - e["t_end"]) * 3600.0
            lat = gap_s - prof.overhead_s - e.get("delay_s", 0)
            imp = lat < thr
            impulsive += imp
            if so_close:
                close_n += 1
                close_imp += imp
    R = len(s)
    return {"attempts": R,
            "minutes": (s[-1]["t_end"] - s[0]["t_start"]) * 60.0,
            "restarts": restarts, "impulsive_n": impulsive,
            "close_n": close_n, "chase_n": close_imp,
            "persistence": (R - 1 - last_pb) / R if R else 0.0,
            "start": s[0]["t_start"], "end": s[-1]["t_end"], "day": s[0]["day"]}


def window_features(events: list[dict], prof: GameProfile, d0: int, d1: int,
                    normalised: bool = True) -> np.ndarray:
    """The detector's input: markers over days [d0, d1)."""
    ev = [e for e in events if d0 <= e["day"] < d1]
    ndays = d1 - d0
    if not ev:
        return np.zeros(len(FEATURES))
    ss = [session_markers(s, prof, normalised) for s in sessionise(ev, prof.session_gap_min)]
    daily = np.zeros(ndays)
    for s in ss:
        daily[s["day"] - d0] += s["minutes"]
    played = daily > 0
    n_played = max(int(played.sum()), 1)
    restarts = sum(s["restarts"] for s in ss)
    close_n = sum(s["close_n"] for s in ss)
    gaps = [(b["start"] - a["end"]) * 60.0 for a, b in zip(ss, ss[1:])]
    late_min = tot_min = 0.0
    for e in ev:
        mins = e["dur_s"] / 60.0
        h = e["t_start"] % 24.0
        tot_min += mins
        late_min += mins * (h >= 22.0 or h < 6.0)
    slope = float(np.polyfit(np.arange(ndays), daily, 1)[0]) if ndays > 2 else 0.0
    f = {
        "days_played": played.mean(),
        "daily_min_mean": daily[played].mean() if played.any() else 0.0,
        "daily_min_max": daily.max(),
        "sessions_per_day": len(ss) / n_played,
        "session_min_mean": float(np.mean([s["minutes"] for s in ss])),
        "impulsive": sum(s["impulsive_n"] for s in ss) / restarts if restarts else 0.0,
        "chasing": sum(s["chase_n"] for s in ss) / close_n if close_n else 0.0,
        "persistence": float(np.mean([s["persistence"] for s in ss if s["attempts"] >= 3]
                                     or [0.0])),
        "rapid_returns": sum(g < prof.rapid_return_min for g in gaps) / n_played,
        "late_share": late_min / tot_min if tot_min else 0.0,
        "escalation": slope / 10.0,
    }
    return np.array([f[k] for k in FEATURES], dtype=float)


def pooled_markers(events: list[dict], prof: GameProfile, normalised: bool = True) -> dict:
    """Impulsive and chasing shares over a whole log, for policy comparisons."""
    ss = [session_markers(s, prof, normalised) for s in sessionise(events, prof.session_gap_min)]
    r = sum(s["restarts"] for s in ss)
    c = sum(s["close_n"] for s in ss)
    return {"impulsive": sum(s["impulsive_n"] for s in ss) / r if r else 0.0,
            "chasing": sum(s["chase_n"] for s in ss) / c if c else 0.0,
            "restarts": r, "close": c}


def from_session_log(session: dict, prof: GameProfile, t0_hours: float, day: int) -> list[dict]:
    """Adapter: a session JSON from the human recorder or `mario.users` (one
    record per life, no timestamps) to the attempt log, by laying the lives
    end to end with their durations, dead time, delay and latency."""
    out, t = [], t0_hours
    delay = session["settings"].get("restart_delay", 0)
    for r in session["runs"]:
        dur_h = r["frames"] / 15.0 / 3600.0
        out.append({"t_start": t, "t_end": t + dur_h, "day": day, "score": r["x"],
                    "outcome": "fail" if r["died"] else ("complete" if r.get("flag") else "timeout"),
                    "delay_s": delay, "dur_s": dur_h * 3600.0})
        lat = r.get("restart_latency_s") or 0.0
        t += dur_h + (prof.overhead_s + delay + lat) / 3600.0
    return out
