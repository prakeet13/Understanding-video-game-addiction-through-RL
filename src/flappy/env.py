"""Headless Flappy Bird with a vector observation.

The paper trains in Unity ML-Agents; we keep the same interface shape -- an
8-dimensional vector observation and a single discrete action -- so the state
and action vectors that Sec. 5.3 compares are directly reproducible here.

Observation (all roughly in [-1, 1]):
    0  bird y, normalised to the playfield
    1  bird vertical velocity, normalised
    2  horizontal distance to the next pipe
    3  vertical offset from the next gap's centre
    4  half-height of the next gap
    5  horizontal distance to the pipe after that
    6  vertical offset from that gap's centre
    7  score, normalised (log-compressed so it stays bounded)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import GameConfig

OBS_DIM = 8
#: With the risk buffer switched on the agent gets a ninth input: how many
#: shields it is holding. This is not optional decoration -- an agent that
#: cannot observe its own buffer cannot condition its risk-taking on it, and
#: the whole point of the lever is to ask whether it does. The width stays 8
#: when the lever is off so that brains trained before it existed still load.
SHIELD_OBS_DIM = 9


def obs_dim_for(cfg) -> int:
    return SHIELD_OBS_DIM if getattr(cfg, "shield_every", 0) > 0 else OBS_DIM
N_ACTIONS = 2  # 0 = do nothing, 1 = flap


@dataclass
class StepInfo:
    """Per-step bookkeeping that the engagement metrics read back out."""
    scored: bool = False
    payout: float = 0.0
    near_miss: bool = False
    clearance: float = 1.0       # |offset| / half_gap at the moment of passing
    died: bool = False
    frames_since_score: int = 0
    gap: float = 0.0
    margin: float = 1.0          # px to the nearest lethal edge, this frame
    margin_frac: float = 1.0     # the same, as a fraction of the half-gap
    in_gap: bool = False         # bird is inside a pipe's horizontal span
    shields: int = 0             # buffers held on this frame
    shield_gained: bool = False  # picked one up on this frame
    shield_used: bool = False    # absorbed a fatal collision on this frame


class FlappyBirdEnv:
    """Gymnasium-style env, but dependency-free on purpose."""

    def __init__(self, config: GameConfig | None = None, seed: int | None = None):
        self.cfg = config or GameConfig()
        self.rng = np.random.default_rng(seed if seed is not None else self.cfg.seed)
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.bird_y = c.height / 2.0
        self.bird_vy = 0.0
        self.score = 0
        self.combo = 0
        self.t = 0
        self.done = False
        self.total_reward = 0.0
        self._frames_since_score = 0
        self.shields = int(bool(self.cfg.shield_every))   # start with one if on
        self._grace = 0
        self.pipes = []
        x = c.width + 40.0
        while x < c.width + 40.0 + 3 * c.pipe_spacing:
            self.pipes.append(self._make_pipe(x))
            x += c.pipe_spacing
        self.last_info = StepInfo(gap=c.gap_at(0))
        return self._obs()

    def _make_pipe(self, x: float) -> dict:
        c = self.cfg
        gap = c.gap_at(self.score)
        centre = c.ground_y / 2.0 + self.rng.uniform(-c.gap_jitter, c.gap_jitter)
        centre = float(np.clip(centre, gap / 2 + 30, c.ground_y - gap / 2 - 30))
        return {"x": x, "centre": centre, "gap": gap, "passed": False}

    # ------------------------------------------------------------------ obs
    def _next_pipes(self):
        c = self.cfg
        ahead = [p for p in self.pipes if p["x"] + c.pipe_width >= c.bird_x]
        while len(ahead) < 2:
            ahead.append(ahead[-1] if ahead else self._make_pipe(c.width))
        return ahead[:2]

    def _obs(self) -> np.ndarray:
        c = self.cfg
        p1, p2 = self._next_pipes()
        base = [
            (self.bird_y / c.ground_y) * 2 - 1,
            np.clip(self.bird_vy / c.max_fall_speed, -1, 1),
            np.clip((p1["x"] - c.bird_x) / c.width, -1, 1),
            np.clip((p1["centre"] - self.bird_y) / (c.ground_y / 2), -1, 1),
            p1["gap"] / c.height,
            np.clip((p2["x"] - c.bird_x) / c.width, -1, 1),
            np.clip((p2["centre"] - self.bird_y) / (c.ground_y / 2), -1, 1),
            math.log1p(self.score) / 5.0,
        ]
        if c.shield_every > 0:
            base.append(self.shields / max(c.shield_capacity, 1))
        return np.array(base, dtype=np.float32)

    # ------------------------------------------------------------------ step
    def step(self, action: int):
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        c = self.cfg
        info = StepInfo(gap=c.gap_at(self.score))

        if action == 1:
            self.bird_vy = c.flap_impulse
        self.bird_vy = min(self.bird_vy + c.gravity, c.max_fall_speed)
        self.bird_y += self.bird_vy
        self.t += 1
        self._frames_since_score += 1

        for p in self.pipes:
            p["x"] -= c.pipe_speed
        if self.pipes and self.pipes[-1]["x"] < c.width:
            self.pipes.append(self._make_pipe(self.pipes[-1]["x"] + c.pipe_spacing))
        self.pipes = [p for p in self.pipes if p["x"] + c.pipe_width > -10]

        reward = c.step_reward

        # --- how close did this pass actually come? ----------------------
        # Clearance used to be sampled at the instant the pipe's trailing edge
        # crossed the bird -- the moment of *leaving* the gap, which is rarely
        # the tightest point of the pass. A competent agent exits near the
        # centre no matter how close it came on the way through, so the
        # near-miss rate read 0.001 even for a trained agent and the channel
        # carried no signal. Tracking the minimum across the whole traversal
        # measures the risk the player actually took.
        for p in self.pipes:
            if p["x"] - c.bird_radius < c.bird_x < p["x"] + c.pipe_width + c.bird_radius:
                near = abs(self.bird_y - p["centre"]) / (p["gap"] / 2.0)
                p["min_clear"] = max(p.get("min_clear", 0.0), near)

        # --- how close to dying is the bird *right now*? ------------------
        # `clearance` above is one number per pipe, recorded at the moment of
        # passing. A frame-density metric needs the margin on every frame,
        # including the frames between pipes where the floor and ceiling are
        # what kill you. Distance to the nearest lethal edge, in pixels:
        # inside a pipe's horizontal span that is the gap edge, otherwise it
        # is the ground or the top of the screen.
        margin = min(self.bird_y - c.bird_radius,
                     c.ground_y - (self.bird_y + c.bird_radius))
        half_gap = c.gap_at(self.score) / 2.0
        for p in self.pipes:
            if p["x"] - c.bird_radius < c.bird_x < p["x"] + c.pipe_width + c.bird_radius:
                half_gap = p["gap"] / 2.0
                margin = min(margin, half_gap - abs(self.bird_y - p["centre"])
                             - c.bird_radius)
        info.margin = float(margin)
        info.margin_frac = float(margin / max(half_gap, 1e-6))
        # Between pipes the nearest lethal edge is the floor or the ceiling,
        # which is usually far away, so `margin_frac` there routinely exceeds
        # 1 and carries no information about risk appetite. Only the frames
        # inside a pipe's span are decisions about how close to fly.
        info.in_gap = self._pipe_at_bird() is not None

        # --- scoring -----------------------------------------------------
        for p in self.pipes:
            if not p["passed"] and p["x"] + c.pipe_width < c.bird_x:
                p["passed"] = True
                self.score += 1
                # tightest point of the traversal, falling back to the exit
                # offset if the bird somehow never entered the danger zone
                clearance = p.get("min_clear",
                                  abs(self.bird_y - p["centre"]) / (p["gap"] / 2.0))
                payout = self._payout()
                reward += payout
                self.combo = min(self.combo + 1, int(c.combo_cap))
                info.scored = True
                info.payout = payout
                info.clearance = float(clearance)
                # Death happens at clearance 1 - radius/half_gap, which
                # depends on the gap size -- so a fixed clearance cut-off
                # is not comparable between builds. Measure the margin as
                # a fraction of the fatal one instead.
                fatal = max(1.0 - c.bird_radius / (p["gap"] / 2.0), 1e-6)
                info.near_miss = clearance >= c.near_miss_band * fatal
                info.frames_since_score = self._frames_since_score
                self._frames_since_score = 0
                if (c.shield_every > 0 and self.score % c.shield_every == 0
                        and self.shields < c.shield_capacity):
                    self.shields += 1
                    info.shield_gained = True

        # --- collision ---------------------------------------------------
        # A held buffer absorbs the collision. The grace window exists because
        # without it the bird is still inside the pipe on the next frame and
        # would spend every shield it owns in consecutive frames.
        if self._grace > 0:
            self._grace -= 1
        elif self._collided():
            if self.shields > 0:
                self.shields -= 1
                self._grace = c.shield_grace
                info.shield_used = True
                # Nudge back toward the gap centre so the save is survivable
                # rather than cosmetic.
                nearest = self._pipe_at_bird()
                if nearest is not None:
                    self.bird_y = nearest["centre"]
                else:
                    self.bird_y = min(max(self.bird_y, c.bird_radius + 1),
                                      c.ground_y - c.bird_radius - 1)
                self.bird_vy = 0.0
            else:
                reward += c.death_penalty
                self.done = True
                info.died = True
                info.frames_since_score = self._frames_since_score
        elif self.t >= c.max_steps:
            self.done = True

        info.shields = int(self.shields)
        self.total_reward += reward
        self.last_info = info
        return self._obs(), float(reward), self.done, info

    def _payout(self) -> float:
        """The reinforcement schedule -- lever L5."""
        c = self.cfg
        base = c.score_reward + c.combo_bonus * self.combo
        if c.reward_schedule == "variable_ratio":
            # Same expected value as 'fixed', but delivered unpredictably: the
            # slot-machine schedule. Matching the EV is what lets the probe
            # attribute an engagement change to the variance, not the payout.
            if self.rng.random() < c.vr_probability:
                return base * c.vr_multiplier
            return base * (1 - c.vr_probability * c.vr_multiplier) / (1 - c.vr_probability)
        if c.reward_schedule == "escalating":
            return base * (1.0 + 0.05 * self.score)
        return base

    def _pipe_at_bird(self):
        """The pipe the bird is horizontally inside, if any."""
        c = self.cfg
        for p in self.pipes:
            if p["x"] - c.bird_radius < c.bird_x < p["x"] + c.pipe_width + c.bird_radius:
                return p
        return None

    def _collided(self) -> bool:
        c = self.cfg
        if self.bird_y - c.bird_radius <= 0 or self.bird_y + c.bird_radius >= c.ground_y:
            return True
        for p in self.pipes:
            if p["x"] - c.bird_radius < c.bird_x < p["x"] + c.pipe_width + c.bird_radius:
                half = p["gap"] / 2.0
                if abs(self.bird_y - p["centre"]) + c.bird_radius > half:
                    return True
        return False

    # ------------------------------------------------------------------ misc
    @property
    def state_vector(self) -> np.ndarray:
        """Alias used by the similarity comparison (Table 14 of the paper)."""
        return self._obs()

    def render_state(self) -> dict:
        return {"bird_y": self.bird_y, "bird_vy": self.bird_vy, "score": self.score,
                "pipes": [dict(p) for p in self.pipes], "t": self.t}
