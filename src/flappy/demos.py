"""Human demonstrations.

The paper records two demonstrations from a human (Demo_1, the strong run, and
Demo_2, the weak one) and then three *play styles* -- hugging the bottom of the
gap, the middle, and the top (Sec. 5.3). Both are supported here:

  * `record_human()` opens a pygame window and logs real keypresses;
  * `scripted_demo()` synthesises a demonstration from a `PlayStyle`, so the
    whole replication runs end to end without a human in the loop.

A demonstration is stored as a .npz with `obs` (T, 8), `actions` (T,),
`rewards` (T,), and `episode_ends` (indices), which is the same content an
ML-Agents .demo file carries.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import GameConfig, PlayStyle, PLAY_STYLES, DEMO_SKILL
from .env import FlappyBirdEnv


class Demonstration:
    def __init__(self, obs, actions, rewards, episode_ends, meta=None):
        self.obs = np.asarray(obs, dtype=np.float32)
        self.actions = np.asarray(actions, dtype=np.int64)
        self.rewards = np.asarray(rewards, dtype=np.float32)
        self.episode_ends = np.asarray(episode_ends, dtype=np.int64)
        self.meta = meta or {}

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, obs=self.obs, actions=self.actions, rewards=self.rewards,
            episode_ends=self.episode_ends, meta=json.dumps(self.meta),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Demonstration":
        d = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(d["meta"])) if "meta" in d else {}
        return cls(d["obs"], d["actions"], d["rewards"], d["episode_ends"], meta)

    # ------------------------------------------------------------- accessors
    @property
    def n_episodes(self) -> int:
        return len(self.episode_ends)

    def episodes(self):
        """Yield (obs, actions) per episode -- the unit the metrics compare."""
        start = 0
        for end in self.episode_ends:
            yield self.obs[start:end], self.actions[start:end]
            start = int(end)

    def episode_returns(self) -> np.ndarray:
        out, start = [], 0
        for end in self.episode_ends:
            out.append(float(self.rewards[start:end].sum()))
            start = int(end)
        return np.asarray(out)

    def summary(self) -> dict:
        rets = self.episode_returns()
        return {
            "frames": int(len(self.obs)),
            "episodes": self.n_episodes,
            "mean_return": round(float(rets.mean()), 3) if len(rets) else 0.0,
            "max_return": round(float(rets.max()), 3) if len(rets) else 0.0,
            "flap_rate": round(float(self.actions.mean()), 4),
            **self.meta,
        }


# --------------------------------------------------------------------- scripted
def style_policy(style: PlayStyle, rng: np.random.Generator,
                 config: GameConfig | None = None,
                 noise_override: float | None = None):
    """A hand-written controller that plays in one of the paper's three lanes.

    A flap snaps the vertical velocity to -9 against a gravity of +1, so every
    tap buys the same 45 px arc. That makes the sensible control law bang-bang:
    let the bird sink to a chosen point in the gap, tap, repeat. Adding velocity
    damping to it actively hurts -- the bird starts climbing for pipes that are
    still off-screen and pins itself to the ceiling.

    `reaction_noise` is what keeps the trajectories human-shaped rather than
    optimal, and is the single knob separating the paper's strong Demo_1 from
    its weak Demo_2. It is applied asymmetrically, because the two ways a player
    goes wrong are not equally likely or equally costly: a *missed* tap is the
    common human error and is usually recoverable, whereas a *spurious* tap
    fires the bird at the ceiling and is far rarer. Flipping every frame
    symmetrically instead would inject a stray flap every ~50 frames and cap
    even a perfect player at three or four pipes.
    """
    cfg = config or GameConfig()
    miss_p = style.reaction_noise if noise_override is None else noise_override
    spurious_p = miss_p * style.spurious_ratio

    def policy(obs: np.ndarray) -> int:
        half_gap = obs[4] * cfg.height / 2.0             # px
        centre_minus_bird = obs[3] * (cfg.ground_y / 2)  # px; +ve => gap below bird

        # error = bird_y - (gap centre + flap_lane * half_gap)
        error = -centre_minus_bird - style.flap_lane * half_gap
        want = error > style.deadband
        if want:
            if rng.random() < miss_p:        # hesitated, tapped a frame late
                return 0
            return 1
        if rng.random() < spurious_p:        # twitchy extra tap
            return 1
        return 0
    return policy


def scripted_demo(style_name: str = "mid", episodes: int = 20,
                  config: GameConfig | None = None, seed: int = 0,
                  noise: float | None = None) -> Demonstration:
    """Synthesise a demonstration in one of the three lanes.

    `noise` overrides the style's own mistiming rate, which is how the paper's
    two reference demos are produced: `DEMO_SKILL["demo_1"]` for the strong run
    and `DEMO_SKILL["demo_2"]` for the weak one.
    """
    style = PLAY_STYLES[style_name]
    rng = np.random.default_rng(seed)
    env = FlappyBirdEnv(config or GameConfig(), seed=seed)
    policy = style_policy(style, rng, env.cfg, noise_override=noise)
    obs_buf, act_buf, rew_buf, ends = [], [], [], []
    for ep in range(episodes):
        o = env.reset(seed=seed + ep)
        while not env.done:
            a = policy(o)
            obs_buf.append(o)
            act_buf.append(a)
            o, r, done, _ = env.step(a)
            rew_buf.append(r)
        ends.append(len(obs_buf))
    return Demonstration(obs_buf, act_buf, rew_buf, ends,
                         meta={"source": "scripted", "style": style_name, "seed": seed,
                               "noise": noise if noise is not None else style.reaction_noise})


# ------------------------------------------------------------------ human input
def record_human(episodes: int = 3, config: GameConfig | None = None,
                 fps: int = 60, label: str = "human") -> Demonstration:
    """Play the game yourself; SPACE or UP flaps, ESC quits early.

    Needs pygame. This is the function that produces the paper's Demo_1 and
    Demo_2 -- record one run where you play well and one where you do not.
    """
    import pygame  # imported lazily so headless training needs no display

    cfg = config or GameConfig()
    env = FlappyBirdEnv(cfg)
    pygame.init()
    screen = pygame.display.set_mode((int(cfg.width), int(cfg.height)))
    pygame.display.set_caption(f"Flappy Bird -- recording '{label}'")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 22)   # bundled with pygame, so identical everywhere

    obs_buf, act_buf, rew_buf, ends = [], [], [], []
    for ep in range(episodes):
        o = env.reset()
        quit_now = False
        while not env.done:
            flap = 0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    quit_now = True
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_SPACE, pygame.K_UP):
                        flap = 1
                    elif event.key == pygame.K_ESCAPE:
                        quit_now = True
            if quit_now:
                break
            obs_buf.append(o)
            act_buf.append(flap)
            o, r, done, _ = env.step(flap)
            rew_buf.append(r)
            _draw(pygame, screen, font, env, cfg, ep, episodes)
            clock.tick(fps)
        ends.append(len(obs_buf))
        if quit_now:
            break
    pygame.quit()
    return Demonstration(obs_buf, act_buf, rew_buf, ends,
                         meta={"source": "human", "label": label})


def _draw(pygame, screen, font, env, cfg, ep, episodes):
    screen.fill((112, 197, 206))
    for p in env.pipes:
        half = p["gap"] / 2
        pygame.draw.rect(screen, (86, 160, 60),
                         (p["x"], 0, cfg.pipe_width, p["centre"] - half))
        pygame.draw.rect(screen, (86, 160, 60),
                         (p["x"], p["centre"] + half, cfg.pipe_width,
                          cfg.ground_y - (p["centre"] + half)))
    pygame.draw.rect(screen, (222, 216, 149),
                     (0, cfg.ground_y, cfg.width, cfg.height - cfg.ground_y))
    pygame.draw.circle(screen, (241, 200, 50), (int(cfg.bird_x), int(env.bird_y)),
                       int(cfg.bird_radius))
    screen.blit(font.render(f"score {env.score}   ep {ep + 1}/{episodes}",
                            True, (20, 20, 20)), (8, 8))
    pygame.display.flip()


def load_or_make(path: str | Path, style: str, episodes: int = 20,
                 config: GameConfig | None = None, seed: int = 0) -> Demonstration:
    """Load a recorded demo if it exists, otherwise synthesise a scripted one."""
    path = Path(path)
    if path.exists():
        return Demonstration.load(path)
    demo = scripted_demo(style, episodes=episodes, config=config, seed=seed)
    demo.save(path)
    return demo
