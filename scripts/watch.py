"""Watch a trained brain play, or replay a recorded demonstration.

    python scripts/watch.py --run results/runs/ppo-brain_4
    python scripts/watch.py --run results/runs/ppo-brain_4 --game maxed --greedy

Useful for the obvious reason -- a similarity score of 92 means nothing until
you have seen whether the two players actually look alike.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flappy.config import PRESETS
from flappy.demos import _draw
from flappy.env import FlappyBirdEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a run directory containing policy.pt")
    ap.add_argument("--game", default="vanilla", choices=sorted(PRESETS))
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    args = ap.parse_args()

    import pygame
    from evaluate import load_brain  # same directory

    policy, norm = load_brain(Path(args.run))
    cfg = PRESETS[args.game]
    env = FlappyBirdEnv(cfg)

    pygame.init()
    screen = pygame.display.set_mode((int(cfg.width), int(cfg.height)))
    pygame.display.set_caption(f"{Path(args.run).name} on '{args.game}'")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 22)   # bundled with pygame, so identical everywhere

    for ep in range(args.episodes):
        o = env.reset()
        stop = False
        while not env.done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    stop = True
            if stop:
                break
            x = norm(o[None])[0] if norm is not None else o
            a = policy.act_greedy(x) if args.greedy else policy.act_sample(x)[0]
            o, _, _, _ = env.step(a)
            _draw(pygame, screen, font, env, cfg, ep, args.episodes)
            clock.tick(args.fps)
        print(f"episode {ep + 1}: score {env.score}, {env.t} frames")
        if stop:
            break
    pygame.quit()


if __name__ == "__main__":
    main()
