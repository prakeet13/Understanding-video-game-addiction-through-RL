"""The safe-limit controller, and the baselines it has to beat.

A policy is asked three things by the simulator (`harm.players.simulate`):

  session_start(ctx)   levers for the first attempt, or None to refuse the
                       session (the daily limit is used up)
  mid_run_cap(ctx)     minutes into the session at which a life is cut off
                       mid-run, or None. Only a plain timer does this
  between(ctx, ev)     after each attempt, before the player decides: the
                       levers for the next decision and attempt, and whether
                       to stop the session at this boundary

and is shown each attempt afterwards through observe(ev).

Levers: restart delay (0, 3, 10 s), bonus jackpot rate (0.15 stock, 0.05, 0),
and a break prompt. Each has an intervention cost, and the controller always
picks the cheapest combination that meets its chance constraint.

  StockGame        no limit, nothing changed: how often the limit would be broken
  HardTimer        stock game; the life is cut off the moment time is up
  BoundaryOnly     stock game; stops at the next life boundary, and never starts
                   a life that will not finish in time
  OneSizeSoft      BoundaryOnly plus the same soft restrictions for everyone
  SafeLimit        BoundaryOnly plus per-player soft levers, chosen from the
                   forecaster so that P(the player wants to play past the
                   limit) <= delta; the escalation ladder of the concept
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import PlayerModel, Population
from .players import STOCK_VR

STOCK = {"delay": 0, "vr": STOCK_VR, "prompt": False}
DELAYS = (0, 3, 10)
VRS = (STOCK_VR, 0.05, 0.0)
COST_DELAY = {0: 0, 3: 1, 10: 2}
COST_VR = {STOCK_VR: 0, 0.05: 1, 0.0: 2}


@dataclass
class Limits:
    session_cap: float = 30.0   # minutes
    daily_cap: float = 60.0     # minutes

    def allowance(self, ctx) -> float:
        """Minutes this session may last, from its start."""
        return min(self.session_cap, self.daily_cap - ctx["day_min_before"])


class StockGame:
    name = "stock game, no limit"

    def __init__(self, *a, **k):
        pass

    def start_day(self, uid, day):
        pass

    def end_day(self, uid, day):
        pass

    def session_start(self, ctx):
        return dict(STOCK)

    def mid_run_cap(self, ctx):
        return None

    def between(self, ctx, ev):
        return dict(STOCK), False

    def observe(self, ev):
        pass


class Randomised(StockGame):
    """A studio's A/B history: levers vary at random, no limit. This is the
    data the population forecaster is trained on."""
    name = "randomised levers (training data)"

    def __init__(self, rng):
        self.rng = rng
        self.vr = STOCK_VR

    def session_start(self, ctx):
        self.vr = VRS[int(self.rng.choice(3, p=[0.5, 0.25, 0.25]))]
        return {"delay": 0, "vr": self.vr, "prompt": False}

    def between(self, ctx, ev):
        d = DELAYS[int(self.rng.choice(3, p=[0.5, 0.25, 0.25]))]
        return {"delay": d, "vr": self.vr, "prompt": bool(self.rng.random() < 0.12)}, False


class HardTimer(StockGame):
    name = "hard timer"

    def __init__(self, limits: Limits, *a, **k):
        self.L = limits
        self.allow = {}

    def session_start(self, ctx):
        a = self.L.allowance(ctx)
        if a <= 0.05:
            return None
        self.allow[ctx["uid"]] = a
        return dict(STOCK)

    def mid_run_cap(self, ctx):
        return self.allow[ctx["uid"]]


class _Durations:
    """Per-player attempt durations and restart latencies, as observed."""

    def __init__(self, dur0, q80_0, lat0):
        self.d0, self.q0, self.l0 = dur0, q80_0, lat0
        self.durs, self.lats = {}, {}

    def add(self, ev):
        if ev["outcome"] == "cut":
            return
        self.durs.setdefault(ev["uid"], []).append(ev["dur_s"])
        if ev["latency_s"] is not None:
            self.lats.setdefault(ev["uid"], []).append(ev["latency_s"])

    def q80(self, uid):
        d = self.durs.get(uid, [])
        return float(np.percentile(d[-300:], 80)) if len(d) >= 10 else self.q0

    def lat(self, uid):
        x = self.lats.get(uid, [])
        return float(np.mean(x[-300:])) if len(x) >= 10 else self.l0


class BoundaryOnly(StockGame):
    """Never cut a life; never start one that will not finish in time."""
    name = "stop at life boundary"

    def __init__(self, limits: Limits, pop: Population, overhead_s: float, *a, **k):
        self.L, self.oh = limits, overhead_s
        self.D = _Durations(pop.d["dur"], pop.d["dur_q80"], pop.d["lat"])
        self.allow = {}

    def _fits(self, uid, used_min, delay):
        need = (self.oh + delay + self.D.lat(uid) + self.D.q80(uid)) / 60.0
        return used_min + need <= self.allow[uid]

    def session_start(self, ctx):
        a = self.L.allowance(ctx)
        self.allow[ctx["uid"]] = a
        if self.D.q80(ctx["uid"]) / 60.0 > a:     # not even one life fits
            return None
        return self._first_levers(ctx)

    def _first_levers(self, ctx):
        return dict(STOCK)

    def _levers(self, ctx, ev):
        return dict(STOCK)

    def between(self, ctx, ev):
        lev = self._levers(ctx, ev)
        stop = not self._fits(ctx["uid"], ctx["session_min"], lev["delay"])
        return lev, stop

    def observe(self, ev):
        self.D.add(ev)


class OneSizeSoft(BoundaryOnly):
    name = "one-size soft controls"
    LEVERS = {"delay": 3, "vr": 0.05}

    def _first_levers(self, ctx):
        return {"delay": 0, "vr": self.LEVERS["vr"], "prompt": False}

    def _levers(self, ctx, ev):
        return {**self.LEVERS, "prompt": (ctx["attempts"] % 10 == 0)}


class SafeLimit(BoundaryOnly):
    """The escalation ladder, per player.

    SAFE ZONE     forecast says the player will stop inside the limit with
                  probability >= 1 - delta: the stock game, untouched
    APPROACHING   otherwise: the cheapest cooldown / jackpot combination that
                  brings P(wanting to play past the limit) back under delta,
                  judged on this player's own fitted response
    NEAR LIMIT    within `margin` minutes of the soft target: break prompts
                  join the candidate set, at most one every five attempts
    AT LIMIT      stop at the life boundary (inherited from BoundaryOnly)

    A dead band avoids flapping between states: once engaged, the levers are
    released only when the stock game's forecast falls below delta / 2.

    `day_aware` spreads the daily allowance over the sessions this player
    usually plays in a day, so the last session of the day is not the one
    that ends at a closed door.
    """

    def __init__(self, limits: Limits, pop: Population, overhead_s: float,
                 delta: float = 0.1, margin: float = 5.0, day_aware: bool = True,
                 prec: float = 2.0):
        super().__init__(limits, pop, overhead_s)
        self.pop, self.delta, self.margin = pop, delta, margin
        self.day_aware, self.prec = day_aware, prec
        self.name = "safe-limit controller" + (" (day-aware)" if day_aware else " (session only)")
        self.models, self.soft, self.engaged, self.last_prompt = {}, {}, {}, {}
        self.base = [(d, v, False) for d in DELAYS for v in VRS]
        self.cost = np.array([COST_DELAY[d] + COST_VR[v] for d, v, _ in self.base])
        self.with_prompt = self.base + [(d, v, True) for d, v, _ in self.base]
        self.cost_p = np.r_[self.cost, self.cost + 1]
        self.choices = {"safe": 0, "approaching": 0, "near": 0}

    def model(self, uid) -> PlayerModel:
        if uid not in self.models:
            self.models[uid] = PlayerModel(self.pop, self.prec)
        return self.models[uid]

    def session_start(self, ctx):
        lev = super().session_start(ctx)
        uid = ctx["uid"]
        pm = self.model(uid)
        if ctx["k_today"] > 0:
            pm.followed += 1
        if lev is None:
            return None
        pm.sessions += 1
        a = self.allow[uid]
        if self.day_aware:
            day_left = self.L.daily_cap - ctx["day_min_before"]
            a = min(a, day_left / (1.0 + pm.future_sessions(ctx["k_today"])))
        self.soft[uid] = a
        self.engaged[uid] = False
        self.last_prompt[uid] = -10
        return lev

    def _levers(self, ctx, ev):
        uid = ctx["uid"]
        pm = self.model(uid)
        st = pm.stats()
        rem = self.soft[uid] - ctx["session_min"]
        near = rem <= self.margin and ctx["attempts"] - self.last_prompt[uid] >= 5
        cands, cost = (self.with_prompt, self.cost_p) if near else (self.base, self.cost)
        p0 = pm.p_exceed(ev, ctx, cands[:1], rem, self.oh, st)[0]   # the stock game
        if p0 <= (self.delta / 2 if self.engaged[uid] else self.delta):
            self.engaged[uid] = False
            self.choices["safe"] += 1
            return dict(STOCK)
        # Cheapest first; within a cost level, the combination that works
        # best for this player. Stop at the first level that meets delta.
        best_j, best_p = 0, p0
        j = None
        for c in sorted(set(cost[1:])):
            grp = [k for k in range(1, len(cands)) if cost[k] == c]
            P = pm.p_exceed(ev, ctx, [cands[k] for k in grp], rem, self.oh, st)
            k = int(np.argmin(P))
            if P[k] < best_p:
                best_j, best_p = grp[k], float(P[k])
            if P[k] <= self.delta:
                j = grp[k]
                break
        if j is None:
            j = best_j
        self.engaged[uid] = True
        d, v, pr = cands[j]
        if pr:
            self.last_prompt[uid] = ctx["attempts"]
        self.choices["near" if near else "approaching"] += 1
        tag = f"delay {d}s / jackpots {v} / prompt {int(pr)}"
        self.choices[tag] = self.choices.get(tag, 0) + 1
        return {"delay": d, "vr": v, "prompt": pr}

    def observe(self, ev):
        super().observe(ev)
        self.model(ev["uid"]).add(ev)

    def end_day(self, uid, day):
        if uid in self.models:
            self.models[uid].refit()
