"""The game settings the adaptive system is allowed to change.

Only levers a *player* would actually experience belong here. The economy layer
used for agent training -- variable-ratio payouts in the reward signal, death
penalties -- is invisible to a person, so it cannot be part of anything that
claims to act on a human's behaviour. Each setting below is something a player
sees or feels:

  level          which stage is played: 1-1, 2-1, 4-1, in rising difficulty
  start_powerup  begin each life as small or super Mario (one free hit)
  bonus_vr       probability that a progress event triggers a visible bonus
                 jackpot of coins -- a variable-ratio schedule, the loot-box
                 mechanic, and the best-evidenced compulsion lever there is
  restart_delay  seconds before the next life can start. Instant restart is
                 the "one more go" design; a cooldown lets the urge pass
  break_after    show a take-a-break prompt after this many lives (0 = off)

Some of these amplify compulsive play and some dampen it. The system's job is
to learn, per user, which is which for *that* user, and steer accordingly.
"""
from __future__ import annotations

import itertools

import numpy as np

LEVELS = ["1-1", "2-1", "4-1"]           # rising difficulty
POWERUPS = ["small", "super"]
BONUS_VR = [0.0, 0.15, 0.35]
RESTART_DELAY = [0, 3, 10]               # seconds
BREAK_AFTER = [0, 15, 8]                 # 0 = no prompt; smaller = sooner

SETTING_NAMES = ["level", "start_powerup", "bonus_vr", "restart_delay",
                 "break_after"]

#: The stock game: harder levels unlocked by progress, no bonus schedule,
#: instant restart, no prompts. Every comparison is made against this.
DEFAULT = {"level": "1-1", "start_powerup": "small", "bonus_vr": 0.0,
           "restart_delay": 0, "break_after": 0}


def grid() -> list[dict]:
    """Every combination: 3 x 2 x 3 x 3 x 3 = 162 settings."""
    out = []
    for lv, pu, vr, dl, br in itertools.product(LEVELS, POWERUPS, BONUS_VR,
                                                RESTART_DELAY, BREAK_AFTER):
        out.append({"level": lv, "start_powerup": pu, "bonus_vr": vr,
                    "restart_delay": dl, "break_after": br})
    return out


def encode(theta: dict) -> np.ndarray:
    """Map a setting to [0, 1]^5 so a kernel can compare them.

    Each axis is ordered so that its encoding means something: level by
    difficulty, the bonus by probability, the delay by seconds, and the break
    prompt by how soon it fires (off = 0, after 15 = 0.5, after 8 = 1).
    """
    br = theta["break_after"]
    return np.array([
        LEVELS.index(theta["level"]) / (len(LEVELS) - 1),
        float(theta["start_powerup"] == "super"),
        theta["bonus_vr"] / max(BONUS_VR),
        theta["restart_delay"] / max(RESTART_DELAY),
        0.0 if br == 0 else (1.0 if br == min(b for b in BREAK_AFTER if b) else 0.5),
    ], dtype=float)


def key(theta: dict) -> tuple:
    return tuple(theta[k] for k in SETTING_NAMES)


def distance(a: dict, b: dict) -> int:
    """How many settings differ. The controller limits this per session so a
    player never sees the game change wholesale between sittings."""
    return sum(a[k] != b[k] for k in SETTING_NAMES)


def describe(theta: dict) -> str:
    br = "off" if theta["break_after"] == 0 else f"after {theta['break_after']}"
    return (f"{theta['level']} {theta['start_powerup']:<5} "
            f"bonus {theta['bonus_vr']:.2f}  delay {theta['restart_delay']:>2}s  "
            f"break {br}")
