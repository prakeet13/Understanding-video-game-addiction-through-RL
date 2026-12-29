"""Record real Super Mario sessions, under settings the controller chooses.

    # one session with the stock settings
    python scripts/mario_record_human.py --user P07 --settings default

    # let the harm-minimising controller pick this session's settings
    python scripts/mario_record_human.py --user P07 --settings controller

    # check the logging pipeline without a window or a player
    python scripts/mario_record_human.py --user TEST --settings default --dry-run

Arrow keys move, A/S are the NES B and A buttons as nes-py maps them. Between
lives the game waits: SPACE plays the next life, ESC ends the session. Any
enforced restart delay is shown as a grey border and keys are ignored until it
clears; a green border means the next life is ready.

Every session is written to results/human_sessions/<user>/ in exactly the
schema `mario.users.simulate_session` produces, so `session_scores`, the
profiler and the controller run on these logs unchanged. That is the point of
the synthetic study: it proves the pipeline before any person plays.

Data handling. Users are identified only by the pseudonym you pass; nothing
else about the player is recorded. Logs stay on this machine. The data
describes how compulsively someone plays a game, which is sensitive even under
a pseudonym, so collect it with informed consent and keep it out of shared
folders. The script asks for consent before the first session of each user.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mario.adaptive import HarmMinimisingController, UserModel, fit_population
from mario.config import PRESETS
from mario.env import MarioEnv
from mario.settings import DEFAULT, describe
from mario.users import session_scores

ROOT = Path("results/human_sessions")
A_STATUS, A_SIZE, A_COINS = 0x0756, 0x0754, 0x075E
LEVEL_LENGTH_FALLBACK = 3200.0


# ------------------------------------------------------------ settings
def user_dir(user: str) -> Path:
    d = ROOT / user
    d.mkdir(parents=True, exist_ok=True)
    return d


def history(user: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(user_dir(user).glob("session_*.json"))]


def population_prior():
    """Pool every other participant's sessions into the population model.
    With no other humans yet, fall back to the synthetic study's logs, so the
    first real participant still starts from a sensible prior."""
    pooled = []
    for d in ROOT.glob("*"):
        for p in d.glob("session_*.json"):
            s = json.loads(p.read_text(encoding="utf-8"))
            if s.get("source") != "human":
                continue          # dry runs must never become someone's prior
            sc = session_scores(s)
            pooled.append((s["settings"], sc["C"], sc["E"]))
    if len(pooled) >= 10:
        return fit_population(pooled), "human"
    study = Path("results/tables/mario_user_study_sessions.json")
    if study.exists():
        rows = json.loads(study.read_text(encoding="utf-8"))
        return fit_population([(r["settings"], r["C"], r["E"]) for r in rows]), "synthetic"
    return None, "none"


def choose_settings(user: str, mode: str) -> tuple[dict, str]:
    if mode == "default":
        return dict(DEFAULT), "stock game"
    if mode != "controller":
        return json.loads(mode), "given on the command line"
    past = history(user)
    if not past:
        return dict(DEFAULT), "first session: stock game, to measure a baseline"
    pop, src = population_prior()
    m = UserModel(pop)
    for s in past:
        sc = session_scores(s)
        m.add(s["settings"], sc["C"], sc["E"])
    m.fit()
    theta, why = HarmMinimisingController().choose(m, past[-1]["settings"])
    return theta, f"controller (prior: {src}): {why['reason']}"


# ------------------------------------------------------------ input
class Keyboard:
    """nes-py's own viewer, which already tracks held keys."""

    def __init__(self, env: MarioEnv):
        from nes_py._image_viewer import ImageViewer
        self.k2a = env._env.get_keys_to_action()
        keys = {k for combo in self.k2a for k in combo} | {32, 65307}
        self.viewer = ImageViewer("Super Mario - research session", 240, 256,
                                  monitor_keyboard=True, relevant_keys=keys)

    def action(self) -> int:
        return self.k2a.get(tuple(sorted(self.viewer.pressed_keys)), 0)

    def pressed(self, code: int) -> bool:
        return code in self.viewer.pressed_keys

    def show(self, frame):
        self.viewer.show(frame)

    def close(self):
        self.viewer.close()


class ScriptedInput:
    """Stands in for a player in --dry-run: presses right and jump at random,
    and decides to continue or stop with a fixed probability. Exercises every
    code path except the window."""

    def __init__(self, rng, n_actions: int, p_continue: float = 0.7):
        self.rng, self.n, self.p = rng, n_actions, p_continue

    def action(self) -> int:
        return int(self.rng.choice([1, 2, 1, 4, 0]))

    def decide(self) -> tuple[bool, float]:
        return bool(self.rng.random() < self.p), float(self.rng.exponential(2.5))


def border(frame, rgb):
    f = frame.copy()
    f[:6, :], f[-6:, :], f[:, :6], f[:, -6:] = rgb, rgb, rgb, rgb
    return f


# ------------------------------------------------------------ one life
def play_life(env: MarioEnv, theta: dict, inp, rng, dry: bool) -> dict:
    env.reset()
    if theta["start_powerup"] == "super":
        # Status alone grants the protection; size makes it visible on screen.
        env.ram[A_STATUS] = 1
        env.ram[A_SIZE] = 0
    near, min_margin, opps, jackpots, flash = 0, 999.0, 0, 0, 0
    coins0 = None
    info = env.last_info
    t_frame = 1.0 / 60.0
    while not env.done:
        t0 = time.perf_counter()
        o, _, _, info = env.step(inp.action())
        if coins0 is None:
            coins0 = int(info.get("coins", 0))
        m = float(info.get("margin", 999.0))
        if m < 999.0:
            min_margin = min(min_margin, m)
            near += m <= env.cfg.near_enemy_px
        if info.get("scored"):
            opps += 1
            if rng.random() < theta["bonus_vr"]:
                jackpots += 1
                flash = 30
                try:
                    env.ram[A_COINS] = min(int(env.ram[A_COINS]) + 5, 99)
                except (IndexError, ValueError):
                    pass
        if not dry:
            frame = env._raw
            if flash:
                frame = border(frame, (255, 215, 0))
                flash -= 1
            inp.show(frame)
            time.sleep(max(0.0, t_frame - (time.perf_counter() - t0)))
    return {"x": int(env.x_pos), "died": bool(info.get("died")),
            "gap_death": bool(info.get("gap_death")),
            "flag": bool(info.get("flag_get")), "frames": int(env.t),
            "near_miss_frames": int(near), "min_margin": round(float(min_margin), 2),
            "coins": int(info.get("coins", 0)) - int(coins0 or 0),
            "opportunities": int(opps), "jackpots": int(jackpots)}


def between_lives(env, theta, inp, dry, life_no) -> tuple[bool, float | None, bool]:
    """Enforce the delay, show any break prompt, wait for SPACE or ESC.
    Returns (continued, excess latency in seconds, break prompt shown)."""
    breaking = bool(theta["break_after"]) and (life_no + 1) % theta["break_after"] == 0
    if dry:
        cont, lat = inp.decide()
        return cont, (lat if cont else None), breaking
    if breaking:
        print("\n  You have played", life_no + 1, "lives. This is a good moment for "
              "a break. SPACE to keep playing, ESC to stop.")
    t_dead = time.perf_counter()
    frame = env._raw
    while time.perf_counter() - t_dead < theta["restart_delay"]:
        inp.show(border(frame, (128, 128, 128)))
        time.sleep(1 / 30)
    t_ready = time.perf_counter()
    while True:
        inp.show(border(frame, (0, 200, 0)))
        if inp.pressed(32):
            return True, round(time.perf_counter() - t_ready, 3), breaking
        if inp.pressed(65307):
            return False, None, breaking
        time.sleep(1 / 60)


# ------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="a pseudonym, never a name")
    ap.add_argument("--settings", default="controller",
                    help="'default', 'controller', or a JSON settings object")
    ap.add_argument("--max-lives", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    udir = user_dir(args.user)
    if not args.dry_run and not (udir / "consent.txt").exists():
        print("This session records how you play Super Mario: where you die, how "
              "close you come\nto enemies, and how quickly you choose to play "
              "again. It is stored on this\nmachine under the pseudonym "
              f"'{args.user}' and nothing else about you. You can stop\nat any "
              "time with ESC, and ask for your logs to be deleted.")
        if input("Type 'yes' to consent: ").strip().lower() != "yes":
            print("No consent given; nothing recorded.")
            return
        (udir / "consent.txt").write_text(time.strftime("%Y-%m-%d %H:%M"),
                                         encoding="utf-8")

    theta, why = choose_settings(args.user, args.settings)
    print(f"settings: {describe(theta)}\n  ({why})")
    w, st = (int(v) for v in theta["level"].split("-"))
    env = MarioEnv(PRESETS["vanilla"].variant(world=w, stage=st, frame_skip=1,
                                              max_steps=20000), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    inp = ScriptedInput(rng, env.n_actions) if args.dry_run else Keyboard(env)

    runs = []
    try:
        for life in range(args.max_lives):
            run = play_life(env, theta, inp, rng, args.dry_run)
            cont, lat, brk = between_lives(env, theta, inp, args.dry_run, life)
            run.update({"run": life, "continued": cont, "break_prompt": brk,
                        "restart_latency_s": lat})
            runs.append(run)
            print(f"  life {life + 1}: x {run['x']:>5}  "
                  f"{'died' if run['died'] else 'time/flag'}  "
                  f"near-miss frames {run['near_miss_frames']}"
                  f"{'  bonus x' + str(run['jackpots']) if run['jackpots'] else ''}")
            if not cont:
                break
    finally:
        env.close()
        if not args.dry_run:
            inp.close()

    if not runs:
        return
    n = len(list(udir.glob("session_*.json")))
    session = {"user_id": args.user, "session_id": n, "settings": theta,
               "level_length": LEVEL_LENGTH_FALLBACK, "runs": runs,
               "ended_by": "quit" if not runs[-1]["continued"] else "max_runs",
               "source": "dry-run" if args.dry_run else "human",
               "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    lib = Path("results/tables/mario_run_library.json")
    if lib.exists():
        session["level_length"] = json.loads(lib.read_text(encoding="utf-8"))[
            "level_length"].get(theta["level"], LEVEL_LENGTH_FALLBACK)
    out = udir / f"session_{n:03d}.json"
    out.write_text(json.dumps(session, indent=1), encoding="utf-8")
    sc = session_scores(session)
    print(f"\nwrote {out}\n  lives {sc['runs']}   compulsion {sc['C']:.3f}   "
          f"healthy engagement {sc['E']:.3f}")


if __name__ == "__main__":
    main()
