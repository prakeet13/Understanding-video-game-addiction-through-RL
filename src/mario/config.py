"""Super Mario Bros configuration.

Mario differs from the other two games here in a way that shapes everything
downstream: the levels are fixed in a ROM. There is no `pipe_gap` to sweep, no
terrain difficulty parameter. So the design levers split three ways:

  SELECTION   which level is played. World 1-1 and 4-1 are different designs,
              and choosing between them is the closest thing to a difficulty
              lever the ROM offers.
  INTERVENTION what we write into the emulator's RAM. Mario's power-up state
              lives at 0x0756, so the health buffer that the player-experience
              literature treats as the driver of risk-taking can be *set*
              rather than waited for. This is the lever the risk experiment
              needs, and unlike the shield added to Flappy Bird it is the
              game's own mechanic rather than one we invented.
  ECONOMY     the reward stream we assemble on top: payout schedule, coin
              value, death penalty, progress drip. Ours, not the ROM's, and
              flagged as such wherever it is reported.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Literal

PayoutSchedule = Literal["fixed", "variable_ratio"]
#: 0 = small, 1 = super (one hit of buffer), 2 = fire (one hit, plus a weapon).
PowerUp = Literal[0, 1, 2]


@dataclass
class MarioConfig:
    # ---------------- SELECTION ----------------
    world: int = 1
    stage: int = 1
    action_set: str = "simple"        # "right_only" | "simple" | "complex"
    frame_skip: int = 4               # NES frames per agent step
    max_steps: int = 1500             # agent steps before truncation

    # ---------------- INTERVENTION ----------------
    #: None leaves Mario's power-up state alone, so it evolves as the player
    #: earns and loses it. An integer pins it every frame, which is what makes
    #: the buffer a controlled variable instead of a consequence of skill.
    forced_powerup: int | None = None
    #: Re-assert the pinned state every N agent steps. Writing every step is
    #: wasteful and can fight the game's own transition animations.
    powerup_refresh: int = 4
    #: Apply the pinned state once, at the start of each life, and then let
    #: the game take it away normally. The risk experiment pins the buffer
    #: permanently because it needs the buffer as a controlled treatment; a
    #: player-facing setting is "start each life as super Mario", which is
    #: one free hit per life, and that is this flag.
    powerup_once: bool = False

    # ---------------- ECONOMY (ours) ----------------
    payout_schedule: PayoutSchedule = "fixed"
    vr_probability: float = 0.35
    vr_multiplier: float = 3.0
    coin_payout: float = 1.0
    progress_per_payout: float = 64.0   # pixels of new ground per "score event"
    progress_reward: float = 0.02       # per pixel of new ground
    step_reward: float = 0.0
    death_penalty: float = -5.0
    completion_bonus: float = 20.0

    # ---------------- MEASUREMENT THRESHOLDS ----------------
    #: Not design levers. How close to an enemy counts as a near miss, and how
    #: far below the floor line counts as falling into a pit. Expressed in NES
    #: pixels. Deliberately excluded from any sweep: moving them changes the
    #: counting rule rather than the game, which is the mistake the Flappy Bird
    #: near-miss band made before it was repaired.
    near_enemy_px: float = 24.0
    pit_y: float = 200.0

    # ---------------- REWARD VECTOR (goal conditioning) ----------------
    #: The reward is a weighted sum of named components, R = w . r. Swapping
    #: the weight vector is how distinct play personalities are produced
    #: without touching the environment: the same physics, a different thing
    #: worth doing. `DRIVING_STYLES` did this for Hill Climb Racing with
    #: scripted controllers; here the styles are learned.
    reward_weights: dict | None = None

    seed: int | None = None

    def env_id(self) -> str:
        return f"SuperMarioBros-{self.world}-{self.stage}-v0"

    def to_dict(self) -> dict:
        return asdict(self)

    def variant(self, **kwargs) -> "MarioConfig":
        return replace(self, **kwargs)


#: Reference builds. `flat` and `maxed` keep the naming used by the other two
#: games so the same reporting code reads all three, but note what they can and
#: cannot change: the level geometry is fixed, so these differ in the economy
#: layer and in which stage is played, not in the hazards themselves.
PRESETS: dict[str, MarioConfig] = {
    "vanilla": MarioConfig(),
    # An easier, flatter stage with a plain payout stream.
    "flat": MarioConfig(world=1, stage=1, payout_schedule="fixed",
                        death_penalty=-2.0, progress_reward=0.02),
    # A harder stage with an unpredictable payout and a heavy loss sting.
    "maxed": MarioConfig(world=4, stage=1, payout_schedule="variable_ratio",
                         vr_probability=0.3, vr_multiplier=4.0,
                         death_penalty=-10.0, progress_reward=0.02),
}

#: The power-up states, for the risk experiment. "small" is the zero-buffer
#: condition: one hit ends the run. "super" and "fire" both absorb one hit.
POWERUPS: dict[str, int] = {"small": 0, "super": 1, "fire": 2}


#: Reward-weight vectors, one per personality. Components are
#: `progress` (new ground, per pixel), `coin`, `kill` (estimated stomps and
#: shots), `hazard` (frames spent inside the 24px near-enemy buffer),
#: `death`, `airtime` and `completion`.
#:
#: These are hypotheses about what each weighting will produce, and the point
#: of training them is to find out whether the behaviours actually separate ---
#: a reward vector is an intention, not a result.
PERSONALITIES: dict[str, dict] = {
    "speedrunner": {"progress": 0.05, "coin": 0.0, "kill": -0.5,
                    "hazard": 0.0, "death": -5.0, "airtime": 0.0,
                    "completion": 40.0},
    "hunter":      {"progress": 0.01, "coin": 0.2, "kill": 4.0,
                    "hazard": 0.0, "death": -5.0, "airtime": 0.0,
                    "completion": 10.0},
    "collector":   {"progress": 0.01, "coin": 4.0, "kill": 0.5,
                    "hazard": 0.0, "death": -5.0, "airtime": 0.3,
                    "completion": 10.0},
    "cautious":    {"progress": 0.02, "coin": 0.2, "kill": 0.0,
                    "hazard": -0.25, "death": -20.0, "airtime": 0.0,
                    "completion": 20.0},
    # The control: the weighting used for every Mario result so far.
    "baseline":    {"progress": 0.02, "coin": 1.0, "kill": 0.0,
                    "hazard": 0.0, "death": -5.0, "airtime": 0.0,
                    "completion": 20.0},
}
