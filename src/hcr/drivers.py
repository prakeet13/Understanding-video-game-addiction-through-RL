"""Scripted drivers, one per driving style.

The control law was found empirically: naive full throttle wheelies the car and
flips it inside 100 steps (16 m), while a driver that levels the chassis in the
air and lifts off the throttle when the nose starts rising reaches 500 m. That
gap is the point of moving to this game. Flappy Bird had a single viable line,
so its three "play styles" were nearly the same behaviour; here the styles are
different control policies that all work.

Each style varies four things:

* how much nose-up it tolerates before lifting off  (`airtime_appetite`)
* how hard it works to level the chassis in the air (`pitch_correction`)
* what fraction of cruise steps get throttle         (`gas_bias`)
* whether it brakes on a steep descent               (`brake_on_descent`)
"""
from __future__ import annotations

import numpy as np

from .config import DRIVING_STYLES, DrivingStyle
from .env import GAS, IDLE, REVERSE

# Observation indices, from HillClimbEnv._obs
I_SIN, I_COS, I_ANGVEL = 0, 1, 2
I_VX, I_VY = 3, 4
I_REAR_ON, I_FRONT_ON = 7, 8
I_GRADIENT, I_AIR = 9, 10


def style_policy(style: DrivingStyle, rng: np.random.Generator,
                 noise_override: float | None = None):
    """A driver for one style. Returns a callable obs -> action."""
    noise = style.reaction_noise if noise_override is None else noise_override

    # A style that tolerates more nose-up launches off crests instead of
    # feathering over them; 8 degrees is timid, 22 is airborne most of the time.
    up_limit = 6.0 + 18.0 * style.airtime_appetite
    air_gain = 1.0 + 4.0 * style.pitch_correction
    duty = max(1, int(round(10 * style.gas_bias)))
    step = {"n": 0}

    def policy(obs: np.ndarray) -> int:
        step["n"] += 1
        # sin/cos back to degrees, and the finite-difference rate alongside it
        angle = np.degrees(np.arctan2(obs[I_SIN], obs[I_COS]))
        rate = obs[I_ANGVEL] * 15.0
        airborne = obs[I_REAR_ON] < 0.5 and obs[I_FRONT_ON] < 0.5

        if airborne:
            # Rotate toward level. Throttle spins the wheels forward, which
            # pitches the nose up; reverse brings it back down.
            predicted = angle + air_gain * rate
            action = REVERSE if predicted > 0 else GAS
        elif angle + 2.0 * rate > up_limit:
            action = IDLE                     # nose lifting, back off
        elif obs[I_VX] > 0.35 and obs[I_GRADIENT] < -0.35 \
                and rng.random() < style.brake_on_descent:
            action = REVERSE                  # fast and nose-down: scrub speed
        else:
            action = GAS if (step["n"] % 10) < duty else IDLE

        if rng.random() < noise:
            action = int(rng.integers(0, 3))  # a mistimed input
        return int(action)

    return policy


def scripted_run(env, style_name: str, rng: np.random.Generator,
                 noise: float | None = None, max_steps: int = 4000):
    """Drive one episode and return the trajectory plus per-step info."""
    style = DRIVING_STYLES[style_name]
    policy = style_policy(style, rng, noise)
    obs = env.reset()
    obs_seq, act_seq, infos, rewards = [], [], [], []
    while not env.done and len(obs_seq) < max_steps:
        a = policy(obs)
        obs_seq.append(obs)
        act_seq.append(a)
        obs, r, _, info = env.step(a)
        infos.append(info)
        rewards.append(r)
    # The reward stream is kept for the payout-volatility metric, which is
    # defined over it; deriving it afterwards would mean re-deriving the
    # payout schedule that the metric exists to measure.
    return {"obs": np.asarray(obs_seq, dtype=np.float32),
            "actions": np.asarray(act_seq, dtype=np.int64),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "infos": infos}


def random_driver(rng: np.random.Generator, p_gas: float = 0.5):
    """The floor arm for the null band."""
    def policy(obs: np.ndarray) -> int:
        r = rng.random()
        return GAS if r < p_gas else (IDLE if r < p_gas + (1 - p_gas) / 2 else REVERSE)
    return policy
