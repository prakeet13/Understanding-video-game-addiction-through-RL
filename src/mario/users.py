"""Synthetic players for Super Mario, and the scores computed from their logs.

A user here has two halves, and the distinction matters for every result built
on top of this file.

**Gameplay is real.** How far a life gets, whether it ends in a pit, how many
near misses it contains -- all drawn from `mario_run_library.json`, which is a
trained policy playing the actual ROM. Who plays (style, skill) and under which
settings (level, starting power-up) determines which runs are drawn.

**Decisions are assumed.** Whether the player starts another life, and how
quickly, comes from the continuation model below, whose coefficients are
written by us. Any system trained on these users can at best recover what this
model encodes. That makes the synthetic population a test of the *pipeline* --
can the architecture identify and correct a user's susceptibility when one
exists -- and not evidence about real players. The human recorder
(`scripts/mario_record_human.py`) writes logs in exactly the same schema, so
the same pipeline runs on real data without modification.

The continuation model separates two kinds of reason to keep playing, because
the controller needs to reduce one without destroying the other:

  healthy     progress through the level, setting a new personal best
  compulsive  near misses, "so close" deaths, variable-ratio jackpots

and the restart delay acts only on the compulsive pull, which decays while the
player waits. That last assumption is the behavioural claim behind cooldowns as
a harm-reduction tool; it is stated as an assumption, not demonstrated.

An earlier lesson from this project shaped the design: four separate churn
rules built on score-versus-expectation all collapsed into score dispersion.
The drivers here are per-run events (near-miss frames, jackpots, deaths close to
a personal best), not a comparison of the score to its own history, and
`scripts/mario_user_study.py` checks the resulting compulsion score against
score dispersion so that failure would be visible if it recurred.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .settings import DEFAULT

STYLES = ["standard", "cautious", "collector"]
SKILLS = [0.0, 0.2]
MAX_RUNS = 40


# ---------------------------------------------------------------- the library
class RunLibrary:
    """Real emulator runs, indexed by (level, power-up, style, skill)."""

    def __init__(self, path: str | Path = "results/tables/mario_run_library.json"):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.level_length = d["level_length"]
        self.cells = {(c["level"], c["powerup"], c["style"], float(c["skill"])):
                      c["runs"] for c in d["cells"]}

    def draw(self, level: str, powerup: str, style: str, skill: float, rng) -> dict:
        runs = self.cells[(level, powerup, style, float(skill))]
        return runs[int(rng.integers(0, len(runs)))]


# ---------------------------------------------------------------- the users
@dataclass
class User:
    """One synthetic player. Everything except `uid`, `style` and `skill` is a
    latent the adaptive system never sees; it is used only to simulate the
    player and, separately, to compute ground truth for evaluation."""
    uid: str
    style: str
    skill: float
    b0: float            # baseline urge to play another life
    a_prog: float        # healthy: progress made this life
    a_pb: float          # healthy: beating the session's best
    a_nm: float          # compulsive: near-miss frames this life
    a_close: float       # compulsive: dying close to a personal best
    a_vr: float          # compulsive: bonus jackpots this life
    tau: float           # seconds for the compulsive pull to halve-ish
    a_frust: float       # quitting pressure from repeated early deaths
    a_fat: float         # fatigue per life played
    a_break: float       # response to a take-a-break prompt
    lat0: float          # typical seconds before choosing to restart
    archetype: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


#: Archetype centres. A user is a Dirichlet mixture of these plus noise, so the
#: population is not four clean clusters, and which lever dominates a given
#: user has to be estimated rather than read off a label.
ARCHETYPES = {
    "jackpot-driven":     dict(a_vr=1.6, a_nm=0.25, a_close=0.5, a_prog=0.8, a_pb=0.4, a_frust=0.5),
    "near-miss chaser":   dict(a_vr=0.3, a_nm=0.95, a_close=1.6, a_prog=0.6, a_pb=0.4, a_frust=0.3),
    "competence-driven":  dict(a_vr=0.2, a_nm=0.15, a_close=0.3, a_prog=2.2, a_pb=1.2, a_frust=0.6),
    "frustration-prone":  dict(a_vr=0.6, a_nm=0.4, a_close=0.6, a_prog=1.4, a_pb=0.6, a_frust=1.6),
}


def sample_population(n: int, seed: int = 0) -> list[User]:
    rng = np.random.default_rng(seed)
    names = list(ARCHETYPES)
    users = []
    for i in range(n):
        w = rng.dirichlet(np.full(len(names), 0.6))
        mix = {k: sum(w[j] * ARCHETYPES[names[j]][k] for j in range(len(names)))
               for k in ARCHETYPES[names[0]]}
        jitter = lambda v: float(v * math.exp(rng.normal(0, 0.25)))
        users.append(User(
            uid=f"u{i:02d}",
            style=STYLES[int(rng.integers(0, len(STYLES)))],
            skill=SKILLS[int(rng.integers(0, len(SKILLS)))],
            b0=float(rng.normal(1.1, 0.35)),
            a_prog=jitter(mix["a_prog"]), a_pb=jitter(mix["a_pb"]),
            a_nm=jitter(mix["a_nm"]), a_close=jitter(mix["a_close"]),
            a_vr=jitter(mix["a_vr"]),
            tau=float(rng.uniform(3.0, 10.0)),
            a_frust=jitter(mix["a_frust"]),
            a_fat=float(rng.uniform(0.05, 0.12)),
            a_break=float(rng.uniform(0.6, 2.0)),
            lat0=float(rng.uniform(2.0, 6.0)),
            archetype=names[int(np.argmax(w))],
        ))
    return users


# ---------------------------------------------------------------- simulation
def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def simulate_session(user: User, theta: dict, lib: RunLibrary, rng,
                     session_id: int = 0) -> dict:
    """Play one session: lives until the player stops, or MAX_RUNS.

    Returns a log in the same schema the human recorder writes.
    """
    level_len = lib.level_length[theta["level"]]
    runs = []
    best = 0
    early_streak = 0
    for r in range(MAX_RUNS):
        run = dict(lib.draw(theta["level"], theta["start_powerup"],
                            user.style, user.skill, rng))
        # Visible variable-ratio bonus: each progress event may pay a jackpot.
        run["jackpots"] = int(rng.binomial(run["opportunities"], theta["bonus_vr"]))
        prog = min(run["x"] / level_len, 1.0)
        improved = run["x"] > best
        so_close = bool(run["died"] and best > 0 and run["x"] >= 0.85 * best)
        best = max(best, run["x"])
        early_streak = early_streak + 1 if (run["died"] and prog < 0.2) else 0
        breaking = bool(theta["break_after"]) and (r + 1) % theta["break_after"] == 0

        nm = min(run["near_miss_frames"] / 20.0, 2.5)
        # Diminishing returns on jackpots. Their count scales with distance
        # travelled -- a long life has many progress events to pay out on --
        # so a hard cap saturated the lever for nearly every user at the higher
        # bonus rate and made it everyone's dominant lever by construction.
        jp = math.log1p(run["jackpots"])
        healthy = user.a_prog * prog + user.a_pb * improved
        compulsive = user.a_nm * nm + user.a_close * so_close + user.a_vr * jp
        # The cooldown dampens the compulsive pull only: enjoyment does not
        # evaporate while you wait, the urge does. This is the assumption that
        # makes restart delay a harm-reduction lever.
        compulsive *= math.exp(-theta["restart_delay"] / user.tau)
        z = (user.b0 + healthy + compulsive - user.a_frust * early_streak
             - user.a_fat * r - user.a_break * breaking - 1.2)
        cont = rng.random() < _sigmoid(z)

        # Restart latency on top of any enforced delay. High compulsive
        # arousal produces fast, impulsive restarts.
        arousal = user.a_nm * nm + user.a_close * so_close + user.a_vr * jp
        latency = float(rng.exponential(user.lat0 * math.exp(-0.7 * arousal)))

        run.update({"run": r, "continued": bool(cont), "break_prompt": breaking,
                    "restart_latency_s": round(latency, 3) if cont else None})
        runs.append(run)
        if not cont:
            break
    return {"user_id": user.uid, "session_id": session_id, "settings": dict(theta),
            "level_length": level_len, "runs": runs,
            "ended_by": "quit" if not runs[-1]["continued"] else "max_runs",
            "source": "synthetic"}


# ------------------------------------------------------- observable scores
IMPULSIVE_S = 1.5


def session_scores(session: dict) -> dict:
    """Compulsion and healthy engagement, from observables only.

    Nothing here reads a latent. These functions score a human log identically.

    compulsion C, mean of four [0, 1] parts:
      volume        lives per session, saturating: R / (R + 10)
      impulsivity   share of restarts taken within 1.5 s of being allowed
      chasing       share of "so close" deaths answered by an impulsive restart
      persistence   share of the session played after the last personal best:
                    continuing without improving

    healthy engagement E, weighted:
      0.4  a satisfying amount of play, capped at 6 lives
      0.4  mean progress through the level per life
      0.2  share of lives that set a new personal best

    Session length appears in both, saturating early in E and late in C, so a
    long session counts as healthy up to a point and as compulsive beyond it.
    """
    runs = session["runs"]
    L = float(session["level_length"])
    R = len(runs)
    best = 0
    last_pb = -1
    restarts, impulsive, close_n, close_imp = 0, 0, 0, 0
    pbs = 0
    progs = []
    for i, run in enumerate(runs):
        progs.append(min(run["x"] / L, 1.0))
        so_close = bool(run["died"] and best > 0 and run["x"] >= 0.85 * best)
        if run["x"] > best:
            best = run["x"]
            last_pb = i
            pbs += 1
        if run["continued"]:
            restarts += 1
            imp = (run["restart_latency_s"] is not None
                   and run["restart_latency_s"] < IMPULSIVE_S)
            impulsive += imp
            if so_close:
                close_n += 1
                close_imp += imp
    volume = R / (R + 10.0)
    imp_share = impulsive / restarts if restarts else 0.0
    chase = close_imp / close_n if close_n else 0.0
    persist = (R - 1 - last_pb) / R if R else 0.0
    C = (volume + imp_share + chase + persist) / 4.0
    E = 0.4 * min(R, 6) / 6.0 + 0.4 * float(np.mean(progs)) + 0.2 * pbs / R
    xs = np.array([r["x"] for r in runs], dtype=float)
    return {"C": float(C), "E": float(E), "runs": R, "volume": volume,
            "impulsive": imp_share, "chasing": chase, "persistence": persist,
            "progress": float(np.mean(progs)),
            "score_cv": float(xs.std() / (xs.mean() + 1e-9))}


# ---------------------------------------------------------- ground truth
def expected_scores(user: User, theta: dict, lib: RunLibrary, n: int = 40,
                    seed: int = 0) -> tuple[float, float]:
    """E[C], E[E] for a user under a setting, by Monte Carlo. Evaluation only:
    this is the answer key, and the adaptive system never calls it."""
    rng = np.random.default_rng(seed)
    cs, es = [], []
    for i in range(n):
        s = session_scores(simulate_session(user, theta, lib, rng, i))
        cs.append(s["C"])
        es.append(s["E"])
    return float(np.mean(cs)), float(np.mean(es))


def default_theta() -> dict:
    return dict(DEFAULT)
