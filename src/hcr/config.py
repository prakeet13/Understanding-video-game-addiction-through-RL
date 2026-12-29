"""Design levers for Hill Climb Racing.

Split deliberately into two groups, because the distinction matters when
reading any sweep built on them.

`PHYSICS` levers exist in the upstream environment
(``alexzh3/hillclimbracing``) and are applied by reaching into the live Box2D
world after a reset. They change how the vehicle and the terrain behave.

`ECONOMY` levers do **not** exist upstream -- that environment has no fuel, no
coins and no configurable crash penalty, despite all three being central to the
real game. They are implemented here as a reward and termination layer on top
of the base environment. That is honest as far as it goes, but it means the
economy levers modify a reward stream we authored rather than one the game
shipped, and a sweep over them measures our design, not DotGears'.

The original plan listed nine levers of which four (`fuel_depletion_rate`,
`coin_payout_multiplier`, `vr_payout_probability`, `flip_death_penalty`) had no
counterpart in either candidate environment. This file is where that gap is
either closed or declared.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Literal

PayoutSchedule = Literal["fixed", "variable_ratio"]


@dataclass
class HCRConfig:
    # ------------------------------------------------ PHYSICS (upstream)
    gravity: float = 10.0            # hill_racing.GRAVITY; world gravity, +y down
    terrain_difficulty: float = -150.0   # -230 nearly flat .. +30 brutal
    motor_torque_rear: float = 500.0     # b2RevoluteJoint.maxMotorTorque, rear
    motor_torque_front: float = 250.0    # ... and front
    suspension_frequency: float = 5.0    # b2DistanceJoint.frequency, chassis/torso
    suspension_damping: float = 0.1
    wheel_friction: float = 0.5
    max_steps: int = 1200            # steps without progress before truncation

    # ------------------------------------------------ ECONOMY (ours)
    fuel_capacity: float = 1.0       # 1.0 = a full tank at spawn
    fuel_burn_rate: float = 0.0      # per step while the motor is on; 0 = no fuel
    fuel_pickup_every: float = 120.0 # metres between refuels
    fuel_pickup_amount: float = 0.35

    coin_spacing: float = 25.0       # metres between coins
    coin_payout: float = 1.0         # base reward per coin
    payout_schedule: PayoutSchedule = "fixed"
    vr_probability: float = 0.35     # chance of the big payout
    vr_multiplier: float = 3.0

    flip_penalty: float = -5.0       # on the driver's head touching ground
    # A measurement threshold, not a design lever -- it is deliberately kept
    # out of any sweep grid, because sweeping it changes the counting rule
    # rather than the game. 60 degrees was never reached: the drivers level
    # the chassis in the air and rarely exceed 25, so the near-miss channel
    # read exactly zero for every build. Calibrated to what the drivers do.
    near_flip_angle: float = 25.0    # degrees of pitch that counts as a near miss

    seed: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def variant(self, **kwargs) -> "HCRConfig":
        return replace(self, **kwargs)


#: Which group each lever belongs to. Anything in ECONOMY is measuring a reward
#: stream we wrote, and a report has to say so.
PHYSICS_LEVERS = {
    "gravity", "terrain_difficulty", "motor_torque_rear", "motor_torque_front",
    "suspension_frequency", "suspension_damping", "wheel_friction", "max_steps",
}
ECONOMY_LEVERS = {
    "fuel_burn_rate", "coin_payout", "vr_probability", "vr_multiplier",
    "flip_penalty", "coin_spacing", "fuel_pickup_amount",
}

PRESETS: dict[str, HCRConfig] = {
    "vanilla": HCRConfig(),
    # Everything pushed toward a compulsive build: harsher terrain, weaker
    # suspension, fuel pressure, unpredictable coin payouts, a heavy crash sting.
    "maxed": HCRConfig(
        terrain_difficulty=-90.0, suspension_frequency=3.0, suspension_damping=0.05,
        fuel_burn_rate=0.0018, payout_schedule="variable_ratio",
        vr_probability=0.3, vr_multiplier=4.0, flip_penalty=-12.0,
    ),
    # A low-arousal build: gentle terrain, strong suspension, no scarcity.
    "flat": HCRConfig(
        terrain_difficulty=-210.0, suspension_frequency=8.0, suspension_damping=0.3,
        fuel_burn_rate=0.0, payout_schedule="fixed", flip_penalty=-2.0,
    ),
}


@dataclass
class DrivingStyle:
    """One way of driving the same car.

    Flappy Bird turned out to admit only a single viable line -- a corridor about
    14 px wide in a 100 px gap -- which is why no similarity measure could
    separate its three "play styles". The whole reason to move to this game is
    that throttle modulation, pitch control and airtime give genuinely different
    ways to get down the hill. These three styles are the test of that claim.
    """
    name: str
    gas_bias: float          # appetite for throttle, 0 timid .. 1 pinned
    airtime_appetite: float  # willingness to launch off crests
    brake_on_descent: float  # tendency to reverse-brake when nose-down and fast
    pitch_correction: float  # effort spent levelling the chassis in the air
    reaction_noise: float = 0.02


DRIVING_STYLES: dict[str, DrivingStyle] = {
    "cautious": DrivingStyle("cautious", gas_bias=0.40, airtime_appetite=0.05,
                             brake_on_descent=0.85, pitch_correction=0.9,
                             reaction_noise=0.02),
    "balanced": DrivingStyle("balanced", gas_bias=0.68, airtime_appetite=0.35,
                             brake_on_descent=0.40, pitch_correction=0.6,
                             reaction_noise=0.02),
    "reckless": DrivingStyle("reckless", gas_bias=0.95, airtime_appetite=0.90,
                             brake_on_descent=0.05, pitch_correction=0.2,
                             reaction_noise=0.03),
}

#: The strong / weak split, as in the Flappy Bird demos.
DEMO_SKILL: dict[str, float] = {"demo_1": 0.02, "demo_2": 0.14}
