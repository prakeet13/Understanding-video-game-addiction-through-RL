"""An adversarial director: an agent that chooses the conditions, not the moves.

The original proposal was an RL-controlled Bowser that learns to intercept
Mario. That is not buildable on this stack and it is worth saying exactly why
rather than approximating it quietly: Bowser appears only in castle stages, his
behaviour is ROM code rather than anything the environment exposes, and enemy
spawn logic is not addressable. Driving him would mean writing enemy state into
RAM every frame in competition with the game's own routines -- ROM hacking, not
wrapping, and the result would be an opponent we wrote rather than one the game
has.

What *is* controllable is everything this project already manipulates: which
level is played, the power-up state, and the economy weights. A director over
those is the same idea one level up -- an adversary that adapts to the player
-- and it is the setup the experience-driven PCG literature actually uses for
dynamic difficulty.

Two objectives, because they are different questions:

  adversarial  minimise the player's progress. The pure opponent.
  flow         hold progress inside a target band. The dynamic-difficulty
               controller: too easy is as much a failure as too hard, which is
               what "flow channel" means and what a pure adversary ignores.

The condition space here is small -- a few levels times a few power-up states
-- so this is a bandit over arms rather than a deep policy, and saying so is
more honest than wrapping a two-layer network around eighteen choices.
"""
from __future__ import annotations

import numpy as np


class Director:
    """UCB1 bandit over (level, power-up) conditions.

    `reward_for` turns an episode outcome into the director's reward, which is
    where the two objectives differ. Progress is normalised by `scale` so the
    reward is roughly in [0, 1] and the exploration constant means the same
    thing across levels.
    """

    def __init__(self, arms: list, objective: str = "adversarial",
                 target: tuple = (0.3, 0.6), scale: float = 3200.0,
                 c: float = 1.4, rng=None):
        if objective not in ("adversarial", "flow"):
            raise ValueError("objective must be 'adversarial' or 'flow'")
        self.arms = list(arms)
        self.objective = objective
        self.target = target
        self.scale = float(scale)
        self.c = float(c)
        self.rng = rng or np.random.default_rng(0)
        self.counts = np.zeros(len(self.arms), dtype=float)
        self.values = np.zeros(len(self.arms), dtype=float)
        self.history = []

    def reward_for(self, progress: float) -> float:
        """Director reward from one episode of player progress."""
        frac = float(np.clip(progress / self.scale, 0.0, 1.0))
        if self.objective == "adversarial":
            # The player getting nowhere is a win for the director.
            return 1.0 - frac
        lo, hi = self.target
        if lo <= frac <= hi:
            return 1.0
        # Linear falloff outside the band, so "far too easy" and "far too hard"
        # are both penalised and the controller is pushed back into the band
        # from whichever side it left.
        d = (lo - frac) if frac < lo else (frac - hi)
        return float(max(0.0, 1.0 - d / max(lo, 1e-6)))

    def select(self) -> int:
        """UCB1: untried arms first, then optimism in the face of uncertainty."""
        untried = np.flatnonzero(self.counts == 0)
        if len(untried):
            return int(self.rng.choice(untried))
        total = self.counts.sum()
        ucb = self.values + self.c * np.sqrt(np.log(total) / self.counts)
        return int(np.argmax(ucb))

    def update(self, arm: int, progress: float) -> float:
        r = self.reward_for(progress)
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (r - self.values[arm]) / n
        self.history.append({"arm": arm, "condition": self.arms[arm],
                             "progress": float(progress), "reward": round(r, 4)})
        return r

    def table(self) -> list[dict]:
        order = np.argsort(-self.values)
        return [{"condition": self.arms[i], "pulls": int(self.counts[i]),
                 "mean_reward": round(float(self.values[i]), 4)}
                for i in order if self.counts[i] > 0]

    def best(self) -> dict:
        t = self.table()
        return t[0] if t else {}

    def regret_vs_uniform(self) -> float:
        """How much better the director did than picking conditions at random.

        Without this the director's mean reward is unreadable: a high number
        might mean it learned something or might mean every arm is good. This
        is the comparison that distinguishes the two.
        """
        if not self.history:
            return 0.0
        got = float(np.mean([h["reward"] for h in self.history]))
        uniform = float(np.mean(self.values[self.counts > 0])) if any(self.counts > 0) else 0.0
        return round(got - uniform, 4)
