"""A flat-observation, lever-configurable wrapper around HillRacing-v0.

Upstream gives a ``Dict`` observation of seven scalars -- chassis position,
chassis angle, two wheel speeds, two ground-contact flags -- and no fuel, no
coins and no configurable crash penalty. Three things are added here:

1. **A flat vector observation** (13 values) with the derived features the
   original plan assumed were already present: angular velocity, chassis
   velocity, and the gradient of the terrain ahead of the car. None of those
   exist upstream; the first two are finite differences, the third is read off
   the generated ground polyline.

2. **Physics levers**, applied by reaching into the live Box2D world after each
   reset. Gravity and terrain difficulty are module-level constants upstream and
   have to be patched before the world is built; joint torques, suspension and
   wheel friction are set on the objects afterwards.

3. **An economy layer** -- fuel, coins, a payout schedule and a crash penalty --
   which upstream does not have at all. See `config.py`: a sweep over these
   measures a reward stream we wrote, not one the game shipped.
"""
from __future__ import annotations

import math

import numpy as np

try:
    import gymnasium as gym
    import hill_racing_env  # noqa: F401  (registers the environment)
    from hill_racing_env.envs import hill_racing as hr_consts
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The Hill Climb Racing environment is required:\n"
        "    pip install swig && pip install box2d\n"
        "    pip install --no-deps hill-climb-racing-env\n"
        "(--no-deps because it pins box2d-py, which needs SWIG at build time; "
        "the `box2d` wheel provides the same Box2D module.)"
    ) from exc

from .config import HCRConfig

OBS_DIM = 13
N_ACTIONS = 3            # 0 idle, 1 gas, 2 reverse
GAS, REVERSE, IDLE = 1, 2, 0


def signed_angle(deg: float) -> float:
    """Upstream reports chassis angle in [0, 360). Nose-up vs nose-down is the
    thing every driving-style metric cares about, so fold it to [-180, 180)."""
    return (float(deg) + 180.0) % 360.0 - 180.0


class HillClimbEnv:
    """Gymnasium-style, but plain — matching the Flappy Bird side of the project."""

    def __init__(self, config: HCRConfig | None = None, seed: int | None = None,
                 render_mode: str | None = None):
        self.cfg = config or HCRConfig()
        self.rng = np.random.default_rng(seed if seed is not None else self.cfg.seed)
        self.render_mode = render_mode
        self._env = None
        self._seed = seed
        self.reset(seed=seed)

    # ------------------------------------------------------------------ setup
    def _build(self, seed: int | None):
        # GRAVITY and DIFFICULTY are read when the world and ground are built,
        # so they have to be patched on the module before gym.make/reset.
        hr_consts.GRAVITY = float(self.cfg.gravity)
        hr_consts.DIFFICULTY = float(self.cfg.terrain_difficulty)
        if self._env is None:
            self._env = gym.make("hill_racing_env/HillRacing-v0",
                                 render_mode=self.render_mode,
                                 max_steps=int(self.cfg.max_steps))
        obs, info = self._env.reset(seed=seed)
        u = self._env.unwrapped
        u.difficulty = float(self.cfg.terrain_difficulty)
        self._apply_physics(u)
        return obs, info

    def _hook_torque(self, car) -> None:
        """Make the motor-torque lever actually reach the simulation.

        Three traps, stacked, all of which showed up as this lever producing
        byte-identical numbers for every setting:

        1. `maxMotorTorque` is write-only on pybox2d's b2RevoluteJoint --
           reading it raises -- so guarding the write with `hasattr` skipped it.
           Read it back with `GetMaxMotorTorque()` instead.
        2. `Car.motor_on` and `Car.set_motor_wheel_speed` both end by writing a
           hard-coded 500 / 250, so a value set at reset does not survive.
        3. Writing it *after* `env.step()` is still too late: the game calls
           motor_on, then steps the world, so the next motor_on overwrites our
           value before any physics runs with it. It never takes effect.

        The fix is to wrap those two methods so our value is written last, while
        the wrapper still sits before `world.Step()`.
        """
        if getattr(car, "_hcr_torque_hooked", False):
            return

        def wrap(fn):
            def wrapped(*a, **kw):
                out = fn(*a, **kw)
                try:
                    car.wheels[0].joint.maxMotorTorque = float(self.cfg.motor_torque_rear)
                    car.wheels[1].joint.maxMotorTorque = float(self.cfg.motor_torque_front)
                except (AttributeError, TypeError, IndexError):
                    pass
                return out
            return wrapped

        for name in ("motor_on", "set_motor_wheel_speed"):
            if hasattr(car, name):
                setattr(car, name, wrap(getattr(car, name)))
        car._hcr_torque_hooked = True

    def _apply_torque(self) -> None:
        car = self._env.unwrapped.agent.car
        for i, wheel in enumerate(car.wheels):
            joint = getattr(wheel, "joint", None)
            if joint is None:
                continue
            try:
                joint.maxMotorTorque = float(self.cfg.motor_torque_rear if i == 0
                                             else self.cfg.motor_torque_front)
            except (AttributeError, TypeError):
                pass

    def _apply_physics(self, u) -> None:
        """Levers that live on Box2D objects rather than on module constants."""
        u.world.gravity = (0.0, float(self.cfg.gravity))
        for wheel in u.agent.car.wheels:
            body = getattr(wheel, "body", None) or getattr(wheel, "wheel_body", None)
            if body is not None:
                for fx in body.fixtures:
                    fx.friction = float(self.cfg.wheel_friction)
        for joint in u.world.joints:
            if hasattr(joint, "frequency") and joint.frequency > 0:
                joint.frequency = float(self.cfg.suspension_frequency)
                joint.dampingRatio = float(self.cfg.suspension_damping)
        self._hook_torque(u.agent.car)
        self._apply_torque()

    def reset(self, seed: int | None = None):
        if seed is None:
            seed = self._seed
        obs, info = self._build(seed)

        self.t = 0
        self.done = False
        self.total_reward = 0.0
        self.fuel = float(self.cfg.fuel_capacity)
        self.coins = 0
        self.out_of_fuel = False
        self._next_coin_x = float(self.cfg.coin_spacing)
        self._next_fuel_x = float(self.cfg.fuel_pickup_every)
        self._prev_angle = signed_angle(obs["chassis_angle"][0])
        self._prev_pos = np.asarray(obs["chassis_position"], dtype=np.float64)
        self._air_steps = 0
        self._steps_since_coin = 0
        self.last_info = {}
        return self._obs(obs)

    # ------------------------------------------------------------------- obs
    def _gradient_ahead(self, x: float, lookahead: float = 6.0) -> float:
        """Slope of the terrain a few metres in front of the car.

        Upstream never exposes this, but every driving-style heuristic needs it,
        so it is read straight off the generated ground polyline.
        """
        g = self._env.unwrapped.ground
        vecs = getattr(g, "ground_vectors", None)
        if not vecs:
            return 0.0
        # ground_vectors are evenly spaced in x, so the index is a lookup
        step = max((vecs[1].x - vecs[0].x), 1e-6)
        i0 = int(np.clip(x / step, 0, len(vecs) - 2))
        i1 = int(np.clip((x + lookahead) / step, 0, len(vecs) - 1))
        if i1 <= i0:
            return 0.0
        dy = vecs[i1].y - vecs[i0].y
        dx = max(vecs[i1].x - vecs[i0].x, 1e-6)
        # screen y grows downward, so negate to make "uphill ahead" positive
        return float(np.clip(-dy / dx, -3.0, 3.0))

    def _obs(self, raw) -> np.ndarray:
        angle = signed_angle(raw["chassis_angle"][0])
        pos = np.asarray(raw["chassis_position"], dtype=np.float64)
        ang_vel = signed_angle(angle - self._prev_angle)
        vel = pos - self._prev_pos
        self._prev_angle, self._prev_pos = angle, pos

        rear_on, front_on = float(raw["on_ground"][0]), float(raw["on_ground"][1])
        self._air_steps = 0 if (rear_on or front_on) else self._air_steps + 1

        wheels = np.asarray(raw["wheels_speed"], dtype=np.float64) / 41.0
        return np.array([
            math.sin(math.radians(angle)),
            math.cos(math.radians(angle)),
            np.clip(ang_vel / 15.0, -1, 1),
            np.clip(vel[0] / 2.0, -1, 1),
            np.clip(vel[1] / 2.0, -1, 1),
            np.clip(wheels[0], -1, 1),
            np.clip(wheels[1], -1, 1),
            rear_on,
            front_on,
            np.clip(self._gradient_ahead(float(pos[0])), -1, 1),
            np.clip(self._air_steps / 60.0, 0, 1),
            self.fuel,
            math.log1p(max(float(pos[0]), 0.0)) / 7.0,
        ], dtype=np.float32)

    # ------------------------------------------------------------------ step
    def step(self, action: int):
        if self.done:
            raise RuntimeError("step() on a finished episode; call reset()")
        c = self.cfg

        # Running out of fuel cuts the motor rather than ending the run, which
        # is what the real game does.
        if self.out_of_fuel and action == GAS:
            action = IDLE

        raw, base_reward, terminated, truncated, info = self._env.step(int(action))
        self._apply_torque()      # motor_on() resets it every throttle step
        self.t += 1
        reward = float(base_reward)

        if c.fuel_burn_rate > 0 and action != IDLE:
            self.fuel = max(0.0, self.fuel - c.fuel_burn_rate)
            self.out_of_fuel = self.fuel <= 0.0

        x = float(raw["chassis_position"][0])
        scored = False
        payout = 0.0
        while x >= self._next_coin_x:
            payout += self._coin_payout()
            self.coins += 1
            scored = True
            self._next_coin_x += c.coin_spacing
        while c.fuel_burn_rate > 0 and x >= self._next_fuel_x:
            self.fuel = min(c.fuel_capacity, self.fuel + c.fuel_pickup_amount)
            self.out_of_fuel = False
            self._next_fuel_x += c.fuel_pickup_every
        reward += payout

        angle = signed_angle(raw["chassis_angle"][0])
        crashed = bool(info.get("dead", False)) or terminated
        if crashed:
            reward += c.flip_penalty

        self.done = bool(terminated or truncated)
        self.total_reward += reward

        # `clearance` and `frames_since_score` exist so that the engagement
        # metrics written for Flappy Bird read this game unchanged. Clearance
        # there was how near the bird passed a pipe edge; here it is how near
        # the chassis came to flipping, on the same 0 = safe, 1 = on the edge
        # scale. One module then scores both games.
        self._steps_since_coin = 0 if scored else self._steps_since_coin + 1
        clearance = min(abs(angle) / max(c.near_flip_angle, 1e-6), 1.5)

        self.last_info = {
            "scored": scored, "payout": payout, "coins": self.coins,
            "near_miss": abs(angle) >= c.near_flip_angle,
            "clearance": float(clearance),
            # The per-frame headroom, for the clutch-density metric. Flappy
            # Bird measures pixels to the nearest lethal edge; here the edge
            # is the flip angle, so the margin is degrees of pitch still in
            # hand. `margin_frac` is the same on a 0-1 scale, which is what
            # makes the metric comparable between two games whose lethal
            # boundaries are not in the same units.
            "margin": float(max(c.near_flip_angle - abs(angle), 0.0)),
            "margin_frac": float(max(1.0 - clearance, 0.0)),
            "frames_since_score": int(self._steps_since_coin),
            "pitch": angle, "airborne": self._air_steps > 0,
            "air_steps": self._air_steps, "fuel": self.fuel,
            "out_of_fuel": self.out_of_fuel, "died": crashed,
            "distance": x, "score": info.get("score", 0),
            "action": int(action),
        }
        return self._obs(raw), reward, self.done, self.last_info

    def _coin_payout(self) -> float:
        c = self.cfg
        if c.payout_schedule == "variable_ratio":
            # Expected value matched to the fixed schedule, so any behavioural
            # difference is attributable to the variance rather than the mean.
            if self.rng.random() < c.vr_probability:
                return c.coin_payout * c.vr_multiplier
            return c.coin_payout * (1 - c.vr_probability * c.vr_multiplier) / (1 - c.vr_probability)
        return c.coin_payout

    @property
    def distance(self) -> float:
        return float(self.last_info.get("distance", 0.0))

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
