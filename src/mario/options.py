"""Hierarchical RL: primitive options and a meta-controller that picks between them.

The options framework splits control in two. Low-level sub-policies each solve
one recurring sub-problem and say when they are finished; a high-level policy
chooses which to run. The appeal for Mario is that "clear the pit", "deal with
the enemy" and "keep moving right" are genuinely different skills with
different success conditions, and a flat policy has to learn them entangled.

Three options are defined here, each as a reward-weight vector plus a
termination rule:

  GAP_JUMP      paid for crossing ground that is missing beneath Mario.
                Terminates once he is over solid floor again, or on landing.
  ENEMY_STOMP   paid for estimated kills and for closing distance to an enemy.
                Terminates when no enemy is within reach.
  ADVANCE       paid for new ground only. Terminates on a fixed interval, or
                early if a hazard appears -- the default when nothing is
                happening.

The honest caveat, up front: options help when the sub-problems are separable
and are overhead when they are not. World 1-1 is a corridor where running right
and jumping solves most of it, so a flat policy is a strong baseline and this
architecture may simply lose to it. That comparison is the experiment, not a
formality -- `scripts/mario_options.py` runs the flat policy as a control and
reports both.
"""
from __future__ import annotations

import numpy as np

#: Each option is a reward vector over the components `MarioEnv` emits, plus
#: the maximum number of agent steps it may hold control for. Weights are in
#: the same units as `PERSONALITIES`, so an option is a personality that also
#: knows when to stop.
OPTIONS: dict[str, dict] = {
    "GAP_JUMP": {
        "weights": {"progress": 0.08, "death": -25.0, "airtime": 0.15,
                    "coin": 0.0, "kill": 0.0, "hazard": 0.0, "completion": 20.0},
        "max_steps": 24,
    },
    "ENEMY_STOMP": {
        "weights": {"progress": 0.01, "kill": 6.0, "death": -10.0,
                    "coin": 0.2, "hazard": 0.05, "airtime": 0.1,
                    "completion": 10.0},
        "max_steps": 24,
    },
    "ADVANCE": {
        "weights": {"progress": 0.05, "death": -8.0, "coin": 0.5, "kill": 0.0,
                    "hazard": 0.0, "airtime": 0.0, "completion": 20.0},
        "max_steps": 32,
    },
}
OPTION_NAMES = list(OPTIONS)


def option_terminates(name: str, info: dict, steps_held: int) -> bool:
    """Should this option hand control back?

    Termination is read from the same per-frame fields the metrics use --- the
    gap lookahead from the tile map, and the enemy margin from RAM --- so an
    option ends on an observable condition rather than on a timer alone. The
    timer is the backstop.
    """
    spec = OPTIONS[name]
    if steps_held >= spec["max_steps"]:
        return True
    if info.get("died"):
        return True
    if name == "GAP_JUMP":
        # Done once there is floor underfoot again and we are not mid-air.
        return (not info.get("over_gap", False)
                and int(info.get("gap_ahead_tiles", 99)) > 3
                and not info.get("airborne", False))
    if name == "ENEMY_STOMP":
        return float(info.get("margin", 999.0)) > 72.0
    if name == "ADVANCE":
        # Yield early when something worth handling appears.
        return (int(info.get("gap_ahead_tiles", 99)) <= 2
                or float(info.get("margin", 999.0)) <= 40.0)
    return False


def suggest_option(info: dict) -> str:
    """A hand-written controller over the options, as the control condition.

    The meta-controller has to beat *this* to have earned its training. A
    learned chooser that cannot outperform three if-statements is not doing
    hierarchical credit assignment, it is adding parameters.
    """
    if int(info.get("gap_ahead_tiles", 99)) <= 2 or info.get("over_gap", False):
        return "GAP_JUMP"
    if float(info.get("margin", 999.0)) <= 40.0:
        return "ENEMY_STOMP"
    return "ADVANCE"


class OptionRunner:
    """Runs a fixed set of option policies under a chooser.

    `chooser(obs, info) -> option name` is either `suggest_option`, a trained
    meta-policy, or a random baseline. Returns the same trajectory format as
    `mario.rollout.rollout` plus the option trace, so every metric in the
    project reads these episodes unchanged.
    """

    def __init__(self, env, policies: dict, chooser, rng=None):
        self.env = env
        self.policies = policies
        self.chooser = chooser
        self.rng = rng or np.random.default_rng(0)

    def run(self, episodes: int = 10, seed: int = 0):
        import torch
        out, stats = [], []
        for ep in range(episodes):
            o = self.env.reset(seed=seed + ep)
            info = dict(self.env.last_info)
            obs_seq, act_seq, infos, rewards, trace = [], [], [], [], []
            cur, held = None, 0
            while not self.env.done:
                if cur is None or option_terminates(cur, info, held):
                    cur, held = self.chooser(o, info), 0
                pol = self.policies[cur]
                with torch.no_grad():
                    a, _, _ = pol.act_sample(o)
                obs_seq.append(o)
                act_seq.append(int(a))
                trace.append(cur)
                o, r, done, info = self.env.step(int(a))
                infos.append(info)
                rewards.append(r)
                held += 1
            out.append({"obs": np.asarray(obs_seq, dtype=np.float32),
                        "actions": np.asarray(act_seq, dtype=np.int64),
                        "rewards": np.asarray(rewards, dtype=np.float32),
                        "infos": infos, "options": trace})
            stats.append({"x_pos": self.env.x_pos, "frames": self.env.t,
                          "died": bool(infos[-1]["died"]) if infos else False,
                          "score": self.env.score})
        return out, stats


def option_usage(episodes: list[dict]) -> dict:
    """Share of frames spent in each option, and how often control switched.

    Switch rate is the diagnostic that matters: an option layer that reselects
    every few frames is not decomposing the problem, it is adding a very
    expensive form of noise.
    """
    counts = {n: 0 for n in OPTION_NAMES}
    switches = total = 0
    for ep in episodes:
        tr = ep.get("options") or []
        prev = None
        for name in tr:
            counts[name] = counts.get(name, 0) + 1
            total += 1
            if prev is not None and name != prev:
                switches += 1
            prev = name
    return {"share": {k: round(v / max(total, 1), 4) for k, v in counts.items()},
            "switches_per_100f": round(100.0 * switches / max(total, 1), 2),
            "frames": total}
