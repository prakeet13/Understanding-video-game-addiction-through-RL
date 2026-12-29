"""Named Super Mario player personas, for generating labelled synthetic data.

A persona fixes three layers that the general population mixes freely:

  how they play    a play style from the trained agents (standard, cautious,
                   collector), and skill (the agent as trained, or with 20% of
                   actions random). This layer is real gameplay: every life is
                   a run those agents played in the actual ROM.
  why they play    a mixture of the four motivational archetypes in
                   `harm.players.ARCHETYPES`, dominated by one
  how much         a kind (casual, enthusiast, at-risk), which sets fatigue,
                   return habits, late nights and habit growth

The personas follow the persona tradition in game AI (procedural personas,
Holmgard, Togelius and Yannakakis: agents that stand in for archetypal ways of
playing) but are defined here, for this project. Two of them are at-risk by
construction, two are deliberately the healthy look-alikes a detector confuses
them with (heavy, fast-restarting, but progress-driven), and two are light.

The "speedrunner" and "hunter" agent styles from earlier work are not separate
play styles here: behaviourally they collapsed onto the standard policy.
"""
from __future__ import annotations

import numpy as np

from .players import ARCHETYPES, Player, World, make_player

PERSONAS = {
    "speedrunner": dict(
        kind="enthusiast", style="standard", skill=0,
        weights={"competence-driven": 1.0},
        about="Plays a lot and restarts instantly, but to beat a personal best: "
              "progress-driven, healthy. The false positive any detector must avoid."),
    "completionist": dict(
        kind="enthusiast", style="collector", skill=0,
        weights={"competence-driven": 0.55, "jackpot-driven": 0.45},
        about="Collects everything; enjoys bonuses but plays for mastery. Heavy, healthy."),
    "cautious casual": dict(
        kind="casual", style="cautious", skill=None,
        weights={"competence-driven": 0.6, "frustration-prone": 0.4},
        about="Short sessions, careful play, stops on their own."),
    "frustrated novice": dict(
        kind="casual", style="standard", skill=1,
        weights={"frustration-prone": 1.0},
        about="Low skill, dies early, quits after a run of early deaths."),
    "near-miss chaser": dict(
        kind="at-risk", style="standard", skill=None,
        weights={"near-miss chaser": 1.0},
        about="Driven by almost-made-it deaths: restarts instantly after dying near "
              "their best, plays late, comes back quickly, habit escalates. At risk."),
    "jackpot chaser": dict(
        kind="at-risk", style="collector", skill=None,
        weights={"jackpot-driven": 1.0},
        about="Driven by the variable-ratio bonus; most exposed to an extinction "
              "burst when it is cut. At risk."),
}

STYLES = ["standard", "cautious", "collector"]


def persona_players(n_each: int, world: World, rng, individuality: float = 0.2) -> list[Player]:
    """`n_each` players per persona. Each player's motivation is the persona's
    mixture blended with a random one (weight `individuality`), so players of
    one persona resemble each other without being clones."""
    names = list(ARCHETYPES)
    out = []
    for pname, spec in PERSONAS.items():
        base = np.array([spec["weights"].get(a, 0.0) for a in names])
        base = base / base.sum()
        for i in range(n_each):
            w = (1 - individuality) * base + individuality * rng.dirichlet(np.full(len(names), 0.6))
            uid = "".join(s[0] for s in pname.split()) + f"{i:03d}"
            out.append(make_player(uid, spec["kind"], w, world, rng,
                                   style_i=STYLES.index(spec["style"]),
                                   skill_i=spec["skill"], persona=pname))
    return out
