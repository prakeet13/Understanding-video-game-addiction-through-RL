"""Game configuration.

Everything the designer can tune lives here. The fields under "DESIGN LEVERS"
are the ones the addictive-feature probe sweeps; the fields under "PHYSICS" are
held fixed so that a sweep changes one thing at a time.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field, replace
from typing import Literal

RewardSchedule = Literal["fixed", "variable_ratio", "escalating"]


@dataclass
class GameConfig:
    # ---------------- PHYSICS (fixed across sweeps) ----------------
    width: float = 288.0
    height: float = 512.0
    gravity: float = 1.0
    flap_impulse: float = -9.0
    max_fall_speed: float = 10.0
    bird_x: float = 60.0
    bird_radius: float = 12.0
    pipe_width: float = 52.0
    pipe_spacing: float = 144.0          # horizontal distance between pipes
    ground_y: float = 448.0
    max_steps: int = 10_000

    # ---------------- DESIGN LEVERS (swept by the probe) ----------------
    pipe_gap: float = 100.0              # L1  difficulty: vertical opening
    gap_shrink_per_score: float = 0.0    # L2  difficulty ramp per point
    min_pipe_gap: float = 65.0           #     floor for the ramp
    pipe_speed: float = 4.0              # L3  pace / time pressure
    gap_jitter: float = 40.0             # L4  unpredictability of gap placement
    reward_schedule: RewardSchedule = "fixed"   # L5  reinforcement schedule
    vr_probability: float = 0.5          #     p of a payout under variable_ratio
    vr_multiplier: float = 2.0           #     size of the payout when it lands
    combo_bonus: float = 0.0             # L6  streak bonus per consecutive pipe
    combo_cap: float = 5.0
    # A measurement threshold, not a design lever, and deliberately absent
    # from the sweep grid: changing it changes the counting rule rather
    # than the game. Expressed as a fraction of the *fatal* margin, so it
    # means the same thing whatever the gap size. 0.85 = the bird came
    # within 15% of clipping a pipe.
    near_miss_band: float = 0.85
    death_penalty: float = -1.0          # L8  loss salience
    step_reward: float = 0.01            # L9  survival drip
    score_reward: float = 1.0            #     base payout per pipe cleared

    # ---------------- RISK BUFFER (L10) ----------------
    # The Super Mario power-up analogue: a consumable that absorbs one fatal
    # collision. Mario's small/super/fire states are a health buffer, and the
    # standing hypothesis in the player-experience literature is that a
    # buffered player takes more risk because the cost of an error drops from
    # "run over" to "lose the buffer". That hypothesis is not established --
    # the nearest real evidence is Kelly & Nacke's Zelda-style wagering study
    # showing loss aversion does transfer to virtual stakes -- so the lever
    # exists here in order to test it rather than to assume it.
    shield_every: int = 0                # spawn a shield every N pipes; 0 = off
    shield_capacity: int = 1             # how many can be held at once
    shield_grace: int = 12               # frames of invulnerability after a hit

    seed: int | None = None

    # ---------------- helpers ----------------
    def gap_at(self, score: int) -> float:
        """Current vertical opening after the difficulty ramp has been applied."""
        return max(self.min_pipe_gap, self.pipe_gap - self.gap_shrink_per_score * score)

    def to_dict(self) -> dict:
        return asdict(self)

    def variant(self, **kwargs) -> "GameConfig":
        """A copy with some levers changed -- used by the sweep."""
        return replace(self, **kwargs)


# Named presets used by the probe as reference points.
PRESETS: dict[str, GameConfig] = {
    # The stock game, as close to DotGears' original as the sim gets.
    "vanilla": GameConfig(),
    # Every lever pushed toward "compulsive": tight gaps that tighten, fast pace,
    # unpredictable payouts, streak bonuses, a heavy loss sting.
    "maxed": GameConfig(
        pipe_gap=105.0, gap_shrink_per_score=1.5, pipe_speed=4.5, gap_jitter=55.0,
        reward_schedule="variable_ratio", vr_probability=0.4, vr_multiplier=3.0,
        combo_bonus=0.25, death_penalty=-2.0,
    ),
    # A deliberately flat, low-arousal build: wide gaps, no ramp, no surprises.
    "flat": GameConfig(
        pipe_gap=150.0, gap_shrink_per_score=0.0, pipe_speed=3.0, gap_jitter=10.0,
        reward_schedule="fixed", combo_bonus=0.0, death_penalty=-1.0,
    ),
}


@dataclass
class PlayStyle:
    """One of the three play styles the paper records demonstrations for
    (Sec. 5.3: low lane, mid lane, high lane).

    `flap_lane` is where in the gap the player lets the bird sink to before
    tapping, in units of the half-gap, measured downward from the gap centre.
    Because a flap always carries the bird about 45 px upward before gravity
    wins, the average height sits roughly 22 px above the flap point.

    Worth knowing before reading the similarity results: the stock game only
    leaves a viable band of flap lanes between about 0.0 and 0.35. Outside it
    the arc clips a pipe within a few seconds whatever the player does. So the
    three "styles" differ by only ~14 px of mean height in a 100 px gap -- the
    original game is tuned so that there is essentially one survivable line, and
    that is itself a finding the addictiveness probe picks up.
    """
    name: str
    flap_lane: float               # 0 = flap at the gap centre, +1 = at the bottom edge
    reaction_noise: float = 0.02   # probability of missing a tap that was needed
    spurious_ratio: float = 0.08   # spurious taps, as a fraction of `reaction_noise`
    deadband: float = 4.0          # pixels of slack before the player reacts


PLAY_STYLES: dict[str, PlayStyle] = {
    "low":  PlayStyle("low",  flap_lane=+0.30, reaction_noise=0.020),
    "mid":  PlayStyle("mid",  flap_lane=+0.17, reaction_noise=0.018),
    "high": PlayStyle("high", flap_lane=+0.04, reaction_noise=0.022),
}

#: The paper's two reference demonstrations: a strong run and a weak one.
DEMO_SKILL: dict[str, float] = {"demo_1": 0.04, "demo_2": 0.22}
