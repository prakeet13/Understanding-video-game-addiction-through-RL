"""Synthetic players with a day-level life, for any game that has a run library.

Same two halves as `mario.users`. **Gameplay is real**: every attempt is a run a
trained or scripted agent played in the actual game, drawn from that game's run
library. **Decisions are modelled**: whether to play today, whether to take
another attempt, how fast, and when to come back.

Added here, because a daily limit and the risk analysis both need them:

  * a day-level layer: which days a player plays, when, and when they return
  * habit that builds with play, so heavy play escalates over weeks
  * three responses to intervention that the risk analysis flagged
      - an extinction burst: cutting a variable-ratio reward briefly raises
        the urge to continue, before the player adapts to the lower rate
      - habituation: break prompts lose their effect with repetition
      - rebound: after a hard stop the player comes back sooner

Every player has a hidden kind. The detector has to find the at-risk ones; the
enthusiasts are there because healthy heavy play is what a detector most easily
mistakes for harm (issue 5 in the risk analysis).

  casual       plays some days, stops on their own
  enthusiast   plays a lot and restarts fast, but is driven by progress
  at-risk      stronger compulsive pull, weaker fatigue, late nights, quick
               returns, and habit that escalates

Population-level assumptions live in a `World`, and each is drawn from a range,
so a result can be reported only if it holds across every world drawn.

Nothing in here is evidence about real players. It is a test bench: the system
can at best recover what this model encodes, which is why the study also runs a
deliberately different player model (`World.model = "habit"`).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

LIBRARIES = {"mario": "results/tables/mario_run_library.json",
             "flappy": "results/tables/flappy_run_library.json",
             "hcr": "results/tables/hcr_run_library.json"}
#: Agent steps per second of play, and dead time between attempts (death
#: animation, respawn, level intro), per game.
STEPS_PER_S = {"mario": 15.0, "flappy": 60.0, "hcr": 60.0}
OVERHEAD_S = {"mario": 3.0, "flappy": 1.0, "hcr": 2.0}

#: The study's stock game includes the designer's variable-ratio bonus, so that
#: there is something for the controller to turn down.
STOCK_VR = 0.15
MAX_ATTEMPTS = 400
#: Offset on the continuation logit. Calibrated so that a typical session
#: runs 10-20 minutes and an at-risk player's day often passes an hour.
C0 = 2.2


def sigmoid(z: float) -> float:
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


# ------------------------------------------------------------------ a game
class Game:
    """A run library, reduced to what the simulator draws per attempt."""

    def __init__(self, name: str, path: str | None = None,
                 level: str | None = None, powerup: str | None = None):
        d = json.loads(Path(path or LIBRARIES[name]).read_text(encoding="utf-8"))
        self.name = name
        self.sps = float(d.get("steps_per_s", STEPS_PER_S[name]))
        self.overhead_s = float(d.get("overhead_s", OVERHEAD_S[name]))
        self.level = level or d["levels"][0]
        self.powerup = powerup or d["powerups"][0]
        self.length = float(d["level_length"][self.level])
        self.styles, self.skills = d["styles"], d["skills"]
        cells = {(c["level"], c["powerup"], c["style"], float(c["skill"])): c["runs"]
                 for c in d["cells"]}
        self.runs, every = {}, []
        for si, st in enumerate(self.styles):
            for ki, sk in enumerate(self.skills):
                rs = cells[(self.level, self.powerup, st, float(sk))]
                every += rs
                self.runs[(si, ki)] = [(
                    r["frames"] / self.sps,
                    min(r["x"] / self.length, 1.0),
                    float(r["x"]),
                    bool(r["died"]),
                    bool(r.get("flag", False)),
                    float(r["near_miss_frames"]),
                    int(r["opportunities"])) for r in rs]
        dur = np.array([r["frames"] / self.sps for r in every])
        self.median_attempt_s = float(np.median(dur))
        self.nm_scale = float(max(np.percentile([r["near_miss_frames"] for r in every], 75), 1.0))

    def draw(self, style_i: int, skill_i: int, rng):
        rs = self.runs[(style_i % len(self.styles), skill_i % len(self.skills))]
        return rs[int(rng.integers(0, len(rs)))]


# ------------------------------------------------------------------ worlds
@dataclass
class World:
    k_comp: float = 1.0      # strength of the compulsive pull
    k_fat: float = 1.0       # fatigue per minute of play
    k_lat: float = 1.0       # restart latency scale
    k_ret: float = 0.0       # shift in the propensity to come back (logit)
    k_burst: float = 1.0     # extinction-burst strength
    k_rebound: float = 1.0   # how much a hard stop brings the player back sooner
    k_habit: float = 1.0     # how many prompts it takes to habituate
    k_tau: float = 1.0       # how slowly the urge fades during a cooldown
    beta_tempo: float = 0.4  # how restart latency scales with the game's pace
    model: str = "event"     # "event", or "habit" for the misspecification test

    def to_dict(self) -> dict:
        return asdict(self)


RANGES = {"k_comp": (0.7, 1.3), "k_fat": (0.7, 1.4), "k_lat": (0.7, 1.4),
          "k_ret": (-0.4, 0.4), "k_burst": (0.0, 1.5), "k_rebound": (0.0, 1.5),
          "k_habit": (0.5, 2.0), "k_tau": (0.6, 1.5), "beta_tempo": (0.0, 0.8)}


def draw_world(rng, model: str = "event") -> World:
    return World(model=model, **{k: float(rng.uniform(*v)) for k, v in RANGES.items()})


# ------------------------------------------------------------------ players
@dataclass
class Player:
    uid: str
    kind: str
    style_i: int
    skill_i: int             # 0 = the skilled cell of the library
    b0: float                # baseline urge to take another attempt
    a_prog: float            # healthy: progress made this attempt
    a_pb: float              # healthy: a new personal best
    a_nm: float              # compulsive: near misses this attempt
    a_close: float           # compulsive: dying close to the best
    a_vr: float              # compulsive: bonus jackpots this attempt
    tau: float               # seconds for the compulsive pull to fade in a cooldown
    a_frust: float           # quitting pressure from repeated early deaths
    a_fat: float             # fatigue per minute in the session
    a_break: float           # response to a break prompt, before habituation
    h_break: float           # prompts until that response has faded to 1/e
    a_burst: float           # extinction burst when the reward rate drops
    lat0: float              # typical seconds before restarting
    u_habit: float           # constant urge, used only by the habit model
    p_day: float             # logit of playing on a given day
    h0: float                # preferred hour to start playing
    night: float             # 0..1, how far past midnight the player stays up
    r0: float                # logit of coming back for another session
    gap_mu: float            # typical minutes between sessions
    rebound: float           # extra pull back after a hard stop
    eta: float               # habit gained per hour played
    archetype: str = ""
    persona: str = ""

    @property
    def at_risk(self) -> bool:
        return self.kind == "at-risk"

    def to_dict(self) -> dict:
        return asdict(self)


ARCHETYPES = {
    "jackpot-driven":    dict(a_vr=1.6, a_nm=0.25, a_close=0.5, a_prog=0.8, a_pb=0.4, a_frust=0.5),
    "near-miss chaser":  dict(a_vr=0.3, a_nm=0.95, a_close=1.6, a_prog=0.6, a_pb=0.4, a_frust=0.3),
    "competence-driven": dict(a_vr=0.2, a_nm=0.15, a_close=0.3, a_prog=2.2, a_pb=1.2, a_frust=0.6),
    "frustration-prone": dict(a_vr=0.6, a_nm=0.4, a_close=0.6, a_prog=1.4, a_pb=0.6, a_frust=1.6),
}

#: How each kind shifts the base population. Multipliers unless noted.
KINDS = {
    "casual":     dict(comp=1.0, heal=1.0, fat=1.0, lat=1.0, p_day=0.0, r0=0.0,
                       gap=1.0, night=0.05, h0=(15, 20), eta=(0.0, 0.02),
                       rebound=0.4, burst=1.0, brk=1.0),
    "enthusiast": dict(comp=0.8, heal=1.7, fat=0.55, lat=0.5, p_day=1.2, r0=0.6,
                       gap=0.8, night=0.12, h0=(14, 20), eta=(0.0, 0.02),
                       rebound=0.3, burst=0.8, brk=0.9),
    "at-risk":    dict(comp=1.9, heal=0.9, fat=0.55, lat=0.6, p_day=1.3, r0=1.0,
                       gap=0.45, night=0.45, h0=(17, 22), eta=(0.06, 0.14),
                       rebound=1.0, burst=1.6, brk=0.6),
}


def sample_players(n: int, world: World, rng, prevalence: float = 0.1,
                   enthusiasts: float = 0.15, prefix: str = "p") -> list[Player]:
    names = list(ARCHETYPES)
    out = []
    for i in range(n):
        u = rng.random()
        kind = "at-risk" if u < prevalence else (
            "enthusiast" if u < prevalence + enthusiasts else "casual")
        w = rng.dirichlet(np.full(len(names), 0.6))
        out.append(make_player(f"{prefix}{i:04d}", kind, w, world, rng))
    return out


def make_player(uid: str, kind: str, w, world: World, rng, style_i: int | None = None,
                skill_i: int | None = None, persona: str = "") -> Player:
    """One player of a given kind, motivated by the archetype mixture `w`.
    Style and skill are drawn unless fixed. (The draw order is the one
    `sample_players` has always used, so existing populations reproduce.)"""
    names = list(ARCHETYPES)
    K = KINDS[kind]
    mix = {k: sum(w[j] * ARCHETYPES[names[j]][k] for j in range(len(names)))
           for k in ARCHETYPES[names[0]]}
    jit = lambda v: float(v * math.exp(rng.normal(0, 0.25)))
    comp = K["comp"] * world.k_comp
    a_nm, a_close, a_vr = (jit(mix[k] * comp) for k in ("a_nm", "a_close", "a_vr"))
    if skill_i is None:
        skill_i = 0 if (kind == "enthusiast" and rng.random() < 0.85) else int(rng.integers(0, 2))
    return Player(
        uid=uid, kind=kind,
        style_i=int(rng.integers(0, 3)) if style_i is None else style_i, skill_i=skill_i,
        b0=float(rng.normal(1.0, 0.35)),
        a_prog=jit(mix["a_prog"] * K["heal"]), a_pb=jit(mix["a_pb"] * K["heal"]),
        a_nm=a_nm, a_close=a_close, a_vr=a_vr,
        tau=float(rng.uniform(3.0, 10.0) * world.k_tau),
        a_frust=jit(mix["a_frust"]),
        a_fat=jit(rng.uniform(0.04, 0.10) * world.k_fat * K["fat"]),
        a_break=jit(rng.uniform(0.6, 2.0) * K["brk"]),
        h_break=float(rng.uniform(8, 40) * world.k_habit),
        a_burst=jit(rng.uniform(0.2, 1.0) * world.k_burst * K["burst"]),
        lat0=jit(rng.uniform(2.5, 6.0) * world.k_lat * K["lat"]),
        u_habit=0.8 * a_nm + 0.3 * a_close + 0.5 * a_vr,
        p_day=float(rng.normal(-0.3, 0.7) + K["p_day"]),
        h0=float(rng.uniform(*K["h0"])),
        night=float(min(1.0, rng.exponential(K["night"]))),
        r0=float(rng.normal(-1.2, 0.5) + K["r0"] + world.k_ret),
        gap_mu=float(rng.uniform(45, 200) * K["gap"]),
        rebound=float(rng.uniform(0, 1.0) * K["rebound"] * world.k_rebound),
        eta=float(rng.uniform(*K["eta"])),
        archetype=names[int(np.argmax(w))],
        persona=persona,
    )


def new_state() -> dict:
    return {"H": 0.0, "prompts": 0, "e_slow": STOCK_VR, "e_fast": STOCK_VR,
            "session": 0}


# ------------------------------------------------------------------ simulation
def simulate(p: Player, game: Game, policy, days: int, rng, world: World,
             state: dict | None = None, day0: int = 0):
    """Play `days` days. Returns (events, day records, state).

    Events are the game-agnostic attempt log (see `harm.markers`), plus a few
    ground-truth fields prefixed with `_` that only evaluation may read. The
    policy sees each attempt's observable fields before the player decides.
    """
    st = state if state is not None else new_state()
    tempo = (game.median_attempt_s / 12.4) ** world.beta_tempo
    events, daylog = [], []
    for day in range(day0, day0 + days):
        weekend = day % 7 in (5, 6)
        rec = {"day": day, "minutes": 0.0, "sessions": 0, "blocked": 0,
               "hard_stops": 0, "cuts": 0, "max_session": 0.0, "healthy": 0.0,
               "attempts": 0, "delay_min": 0.0, "prompts": 0, "nonstock": 0,
               "comp_sum": 0.0, "decisions": 0}
        policy.start_day(p.uid, day)
        hab = min(st["H"], 3.0)
        if rng.random() < sigmoid(p.p_day + 0.6 * hab + 0.5 * weekend):
            clock = min(max(p.h0 + rng.normal(0, 1.2) - 2.0 * weekend * rng.random(), 7.0), 25.0)
            k = 0
            while True:
                enforced, minutes = _session(p, game, policy, rng, world, st, rec,
                                             day, clock, k, events, tempo, hab)
                if minutes is None:          # blocked at the door
                    break
                k += 1
                clock += minutes / 60.0
                bedtime = 23.0 + 2.5 * p.night
                z = (p.r0 + 0.6 * hab - 0.9 * k + p.rebound * enforced
                     - 0.8 * max(0.0, clock - bedtime) + 0.4 * weekend)
                if rng.random() >= sigmoid(z):
                    break
                mu = p.gap_mu * (1.0 - 0.5 * min(p.rebound * enforced, 1.0))
                clock += math.exp(rng.normal(math.log(mu), 0.6)) / 60.0
                if clock > 27.0:
                    break
        st["H"] = 0.93 * st["H"] + p.eta * rec["minutes"] / 60.0
        policy.end_day(p.uid, day)
        daylog.append(rec)
    return events, daylog, st


def _session(p, game, policy, rng, world, st, rec, day, clock, k_today, events,
             tempo, hab):
    ctx = {"uid": p.uid, "day": day, "clock_h": clock, "session_min": 0.0,
           "day_min_before": rec["minutes"], "attempts": 0, "k_today": k_today}
    lev = policy.session_start(ctx)
    if lev is None:
        rec["blocked"] += 1
        return True, None
    st["session"] += 1
    sid = st["session"]
    best, early, m, n = 0.0, 0, 0.0, 0
    end, enforced = "max", False
    bedtime = 23.0 + 2.5 * p.night
    while n < MAX_ATTEMPTS:
        dur, prog, x, died, flag, nm_frames, opps = game.draw(p.style_i, p.skill_i, rng)
        cap = policy.mid_run_cap(ctx)
        t0 = day * 24.0 + clock + m / 60.0
        if cap is not None and m + dur / 60.0 > cap:
            # A plain timer: the life is cut off mid-run when the time is up.
            played = max(cap - m, 0.0)
            m += played
            events.append({"uid": p.uid, "game": game.name, "day": day,
                           "session": sid, "idx": n, "t_start": t0,
                           "t_end": t0 + played / 60.0, "dur_s": played * 60.0,
                           "outcome": "cut", "score": x * played * 60.0 / max(dur, 1e-6),
                           "progress": prog * played * 60.0 / max(dur, 1e-6),
                           "rewards": 0, "opportunities": 0, "near_miss": 0.0,
                           "vr": lev["vr"], "delay_s": 0, "prompt": False,
                           "continued": False, "decided": False, "latency_s": None,
                           "session_end": "cut", "_healthy": 0.0, "_comp": 0.0})
            policy.observe(events[-1])
            rec["cuts"] += 1
            rec["hard_stops"] += 1
            end, enforced = "cut", True
            break
        vr = lev["vr"]
        jp = int(rng.binomial(opps, vr)) if (opps and vr > 0) else 0
        m += dur / 60.0
        improved = x > best
        so_close = bool(died and best > 0 and x >= 0.85 * best)
        best = max(best, x)
        early = early + 1 if (died and prog < 0.2) else 0
        nm = min(nm_frames / game.nm_scale, 2.5)
        if opps:
            rate = jp / opps
            st["e_fast"] = 0.5 * st["e_fast"] + 0.5 * rate
        deficit = max(0.0, st["e_slow"] - st["e_fast"]) / max(st["e_slow"], 0.02)
        if opps:
            st["e_slow"] = 0.92 * st["e_slow"] + 0.08 * rate
        n += 1
        ctx["attempts"], ctx["session_min"] = n, m
        ctx["clock_h"] = clock + m / 60.0
        ev = {"uid": p.uid, "game": game.name, "day": day, "session": sid,
              "idx": n - 1, "t_start": t0, "t_end": t0 + dur / 3600.0,
              "dur_s": dur, "outcome": "fail" if died else ("complete" if flag else "timeout"),
              "score": x, "progress": prog, "rewards": jp, "opportunities": opps,
              "near_miss": nm, "vr": vr, "improved": improved, "so_close": so_close,
              "early": early, "session_min": m, "clock_h": ctx["clock_h"]}
        lev_next, stop = policy.between(ctx, ev)
        delay, prompt = lev_next["delay"], bool(lev_next["prompt"])

        healthy = p.a_prog * prog + p.a_pb * improved
        if world.model == "event":
            comp = (p.a_nm * nm + p.a_close * so_close + p.a_vr * math.log1p(jp)) \
                * math.exp(-delay / p.tau)
            burst, irritation, arousal = p.a_burst * deficit, 0.0, None
        else:
            # Misspecified on purpose: the urge comes from habit and time of
            # day, not from anything that happens in the attempt, and a
            # cooldown irritates rather than letting an urge fade.
            comp, burst, irritation, arousal = p.u_habit, 0.0, 0.04 * delay, 0.5
        brk = p.a_break * math.exp(-st["prompts"] / p.h_break) if prompt else 0.0
        if prompt:
            st["prompts"] += 1
            rec["prompts"] += 1
        late = max(0.0, ctx["clock_h"] - bedtime)
        z = (p.b0 + 0.6 * hab + healthy + comp + burst - 0.6 * p.a_frust * min(early, 3)
             - p.a_fat * m - brk - 0.6 * late - irritation + C0)
        pc = sigmoid(z)
        cont = rng.random() < pc
        lat = float(rng.exponential(p.lat0 * tempo * math.exp(-0.7 * (comp if arousal is None else arousal))))
        go = cont and not stop
        ev.update({"delay_s": delay, "prompt": prompt, "continued": go,
                   "decided": not (cont and stop), "latency_s": lat if go else None,
                   "session_end": None, "_healthy": healthy, "_comp": comp, "_p": pc})
        events.append(ev)
        policy.observe(ev)      # the policy learns from what it could have seen
        rec["healthy"] += healthy
        rec["attempts"] += 1
        rec["comp_sum"] += comp
        rec["decisions"] += 1
        if vr < STOCK_VR or prompt or delay > 0:
            rec["nonstock"] += 1
        if not cont:
            end = "quit"
            break
        if stop:
            end, enforced = "boundary_stop", True
            rec["hard_stops"] += 1
            break
        m += (game.overhead_s + delay + lat) / 60.0
        rec["delay_min"] += delay / 60.0
        lev = lev_next
    events[-1]["session_end"] = end
    rec["minutes"] += m
    rec["sessions"] += 1
    rec["max_session"] = max(rec["max_session"], m)
    return enforced, m
